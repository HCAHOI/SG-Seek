/* The device view of a coarse alignment batch while ScoreOnDevice runs * (shared by the scoring and the start
 * alignment on the device). * */
#ifndef __cuscore_dev_cuh__
#define __cuscore_dev_cuh__

#include <algorithm>
#include <mutex>
#include <string>
#include <vector>
#include <cuda_runtime.h>

#include "cuscore.cuh"

// The scoring batch with device addresses (ScoreBatch's; the tracks path's fields as it describes them).
struct ScoreBatchDev {
    const int* qlen; const long long* qprofoff;
    const short* prof_aa; const short* prof_3di; const short* rprof_aa; const short* rprof_3di;
    const int* pair_query; const long long* tseqoff; const int* tlen;
    const unsigned char* tseq_aa; const unsigned char* tseq_3di;
    int gap_open, gap_extend;
    int* score_fwd; int* score_rev;
    int rows = CUSCORE_ALPHABET;
    int ntracks = 2;
    bool single = false;
    const unsigned char* tseq_x[CUSCORE_MAX_TRACKS - 2] = {};
    const short* tmat[CUSCORE_MAX_TRACKS] = {};
    int tsize[CUSCORE_MAX_TRACKS] = {};
};

// A pair's profile pointers and target tracks off the tracks path, NT of them: the amino acids' and 3Di's.
template<int NT>
struct Tracks {
    const short* p[NT];
    const unsigned char* t[NT];
};
template<int NT>
__device__ __forceinline__ Tracks<NT> TracksOf(const short* paa, const short* p3d, const ScoreBatchDev& b,
                                                        long long tseqoff)
{
    Tracks<NT> r;
    r.p[0] = paa; r.t[0] = b.tseq_aa + tseqoff;
    r.p[1] = p3d; r.t[1] = b.tseq_3di + tseqoff;
    #pragma unroll
    for(int k = 2; k < NT; ++k) { r.p[k] = paa; r.t[k] = b.tseq_x[k - 2] + tseqoff; }
    return r;
}

// The tracks path's view of a pair (ScoreBatch's): the query profile's bias row and each track's query letters, the
// target's letters, each track's matrix and size.
template<int NT>
struct TracksCT {
    const short* bias;
    const short* q[NT];
    const unsigned char* t[NT];
    const short* m[NT];
    int k[NT];
};
template<int NT>
__device__ __forceinline__ TracksCT<NT> TracksCTOf(const short* prof, const ScoreBatchDev& b, long long tseqoff, int Lq)
{
    TracksCT<NT> r;
    r.bias = prof;
    #pragma unroll
    for(int k = 0; k < NT; ++k) {
        r.q[k] = prof + (long long)(1 + k) * Lq;
        r.t[k] = (k == 0? b.tseq_aa: k == 1? b.tseq_3di: b.tseq_x[k < 2? 0: k - 2]) + tseqoff;
        r.m[k] = b.tmat[k];
        r.k[k] = b.tsize[k];
    }
    return r;
}

// The warps a block of the tracks path's start kernels runs, a pair each, sharing the staged matrices.
constexpr int CUSCORE_CT_WARPS = 4;

// The tracks' matrices copied into the block's shared memory at sm, the block synchronised; ms[t] is track t's copy.
// Returns the bytes they take (ScoreMatrixBytes).
template<int NT>
__device__ __forceinline__ int StageMatrices(const ScoreBatchDev& b, short* sm, const short* (&ms)[NT])
{
    int off = 0;
    #pragma unroll
    for(int t = 0; t < NT; ++t) {
        const int n = b.tsize[t] * b.tsize[t];
        for(int i = threadIdx.x; i < n; i += blockDim.x) sm[off + i] = b.tmat[t][i];
        ms[t] = sm + off;
        off += n;
    }
    __syncthreads();
    return (2 * off + 15) & ~15;
}

// The scoring call in progress on the calling thread: its device arrays and stream, valid inside ScoreOnDevice's
// onqueries callback (null outside it).
struct ScoreActive {
    ScoreBatchDev d;
    cudaStream_t stream;
    int maxqlen;
    // host copies of the per-pair and per-query arrays the coarse alignment needs on the host side
    const int* h_pair_query; const int* h_qlen; const int* h_tlen;
};
const ScoreActive* ScoreActiveView();

// Raises a kernel's dynamic shared memory limit to bytes, never lowers it.
template<typename K>
inline cudaError_t RaiseSharedLimit(K* kernel, size_t bytes)
{
    static std::mutex m;
    std::lock_guard<std::mutex> lock(m);
    cudaFuncAttributes fa{};
    cudaError_t e = cudaFuncGetAttributes(&fa, kernel);
    if(e == cudaSuccess && (size_t)fa.maxDynamicSharedSizeBytes < bytes)
        e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes);
    return e;
}
// the device's free memory, the default pool's reserved and used bytes, the scoring calls in progress and their uploads
std::string DeviceMemoryState();

// A launch of a kernel that runs a warp a pair with rowbytes of shared memory a row (the scoring and the end cells
struct RowBin { int begin, end, rows; };

// The launches for pairs whose rows are rows(k), k < n: order is filled with 0..n-1 sorted by rows descending (stable),
// then cut into bins, each launched with its first (longest) pair's shared memory, rowbytes * rows.
template<typename K, typename R>
std::vector<RowBin> RowBins(K kernel, int n, R rows, std::vector<int>& order, size_t rowbytes = 2 * sizeof(int),
                            int warps = 1, size_t fixed = 0)
{
    order.resize(n);
    for(int k = 0; k < n; k++) order[k] = k;
    std::stable_sort(order.begin(), order.end(), [&rows](int a, int b) { return rows(a) > rows(b); });
    int dev = 0, sms = 1;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    auto resident = [&kernel, rowbytes, warps, fixed](int r) {
        int blocks = 1;
        if(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, 32 * warps,
                                                         fixed + warps * rowbytes * (size_t)std::max(r, 0)) != cudaSuccess) {
            cudaGetLastError();
            blocks = 1;
        }
        return std::max(blocks, 1) * warps;
    };
    std::vector<RowBin> bins;
    int last = -1, lastblocks = 0;
    for(int k = 0; k < n; k++) {
        const int r = rows(order[k]);
        if(r == last && !bins.empty()) continue;
        last = r;
        const int blocks = resident(r);
        if(bins.empty() || (blocks > lastblocks && k - bins.back().begin >= sms * lastblocks)) {
            if(!bins.empty()) bins.back().end = k;
            bins.push_back({k, n, r});
            lastblocks = blocks;
        }
    }
    return bins;
}

#endif// __cuscore_dev_cuh__
