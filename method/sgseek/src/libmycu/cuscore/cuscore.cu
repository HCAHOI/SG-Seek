/* The coarse alignment's scoring on the device (see cuscore.cuh). * */
#include "cuscore.cuh"
#include "cuscore_dev.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <atomic>
#include <cstdlib>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

namespace {

constexpr int W = 32;        // lanes a warp
constexpr int NW = 8;        // warps a block: a block scores up to NW pairs of one query and direction at a time
constexpr int C = 4;         // consecutive target columns a lane
constexpr int A = CUSCORE_ALPHABET;
// the longest query whose profiles a block stages in its shared memory (int8, 2 A rows of StageStride entries
constexpr int kStageRows = 2048;

thread_local const ScoreActive* g_active = nullptr;
// the scoring calls in progress in the process and the bytes they uploaded: read when an allocation fails
std::atomic<long long> g_calls{0}, g_bytes{0};

__host__ __device__ inline int StageStride(int rows) { return (rows + 127) & ~127; }

// A launch's shared memory for its longest query's rows: the block's item and, up to limit, the staged profiles of
// staged rows (2 A by default).
inline size_t StageBytes(int rows, int limit = kStageRows, int staged = 2 * A)
{
    return 16 + (rows <= limit? (size_t)staged * StageStride(rows): 0);
}

// The profile rows a block stages and the longest query staged
inline int StagedRows(const ScoreBatch& b) { return b.single? b.rows: 2 * A; }
int StageLimit(const ScoreBatch& b)
{
    if(!b.single) return kStageRows;
    int dev = 0, bytes = 48 * 1024;
    if(cudaGetDevice(&dev) != cudaSuccess ||
       cudaDeviceGetAttribute(&bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
        cudaGetLastError();
        bytes = 48 * 1024;
    }
    const long long rows = ((long long)(bytes - 16) / std::max(1, b.rows)) & ~127LL;
    return (int)std::max(0LL, std::min((long long)kStageRows, rows));
}

// Query row i's byte in a staged profile row (StageStride a multiple of 128): rows 32m..32m+31 on 32 distinct banks.
__device__ __forceinline__ int Swizzle(int i) { return (i & ~127) | ((i & 31) << 2) | ((i >> 5) & 3); }

// One warp scores a pair and direction: the best cell of the local alignment of the query's profiles paa, p3d (letter
// a's row at a * stride, row i at Swizzle(i) when staged) and the target.
template<bool kStaged, int NT, typename T>
__device__ __forceinline__ int ScorePair(const T* const (&p)[NT], int stride, int Lq, int Lr,
    const unsigned char* const (&tq)[NT], int go, int ge, int* Hcarry, int* Ecarry, int lane)
{
    int best = 0;
    for(int j0 = 0; j0 < Lr; j0 += W * C) {
        int Hup[C] = {}, Fup[C] = {}, c[NT][C];
        #pragma unroll
        for(int k = 0; k < C; ++k) {
            const int j = j0 + lane * C + k;
            #pragma unroll
            for(int t = 0; t < NT; ++t) c[t][k] = (j < Lr? tq[t][j]: 0) * stride;
        }
        const bool carried = j0 > 0, last = j0 + W * C >= Lr;

        int Hnow = 0, Enow = 0, Hnext = 0, Enext = 0;
        if(carried) {
            if(lane < Lq) { Hnow = Hcarry[lane]; Enow = Ecarry[lane]; }
            if(W + lane < Lq) { Hnext = Hcarry[W + lane]; Enext = Ecarry[W + lane]; }
        }
        int Hend = 0, Eend = 0, prevLeft = 0;
        for(int step = 0; step < Lq + W - 1; ++step) {
            const int i = step - lane;
            int Hl = __shfl_up_sync(0xffffffffu, Hend, 1);
            int E = __shfl_up_sync(0xffffffffu, Eend, 1);
            int Hc = 0, Ec = 0;
            if(carried) {
                if(step && (step & (W - 1)) == 0) {
                    const int r = step + W + lane;
                    Hnow = Hnext; Enow = Enext;
                    Hnext = r < Lq? Hcarry[r]: 0; Enext = r < Lq? Ecarry[r]: 0;
                }
                Hc = __shfl_sync(0xffffffffu, Hnow, step & (W - 1));
                Ec = __shfl_sync(0xffffffffu, Enow, step & (W - 1));
            }
            Hend = Eend = 0;
            if(i >= 0 && i < Lq && j0 + lane * C < Lr) {
                if(lane == 0) { Hl = Hc; E = Ec; }
                const int si = kStaged? Swizzle(i): i;
                int Hd = prevLeft;
                prevLeft = Hl;
                #pragma unroll
                for(int k = 0; k < C; ++k) {
                    const int j = j0 + lane * C + k;
                    if(j < Lr) {
                        E = max(0, max(E - ge, Hl - go));
                        const int F = max(0, max(Fup[k] - ge, Hup[k] - go));
                        int s = (int)p[0][c[0][k] + si];
                        #pragma unroll
                        for(int t = 1; t < NT; ++t) s += (int)p[t][c[t][k] + si];
                        int H = max(0, Hd + s);
                        H = max(H, max(E, F));
                        Hd = Hup[k]; Hup[k] = H; Fup[k] = F; Hl = H;
                        best = max(best, H);
                        // the last lane trails the first: this row's carried value has already been read
                        if(!last && j == j0 + W * C - 1) { Hcarry[i] = H; Ecarry[i] = E; }
                    }
                }
                Hend = Hl; Eend = E;
            }
        }
        __syncwarp();
    }
    for(int off = 16; off > 0; off >>= 1)
        best = max(best, __shfl_down_sync(0xffffffffu, best, off));
    return best;
}

// ScorePair on the tracks path from the batch's arrays (a query staging does not hold, or whose staged rows overflow
// int8): a cell scores the query position's bias and each track's matrix entry (TracksCT).
template<int NT>
__device__ __forceinline__ int ScorePairCT(const TracksCT<NT>& tk, int Lq, int Lr, int go, int ge, int* Hcarry,
                                           int* Ecarry, int lane)
{
    int best = 0;
    for(int j0 = 0; j0 < Lr; j0 += W * C) {
        int Hup[C] = {}, Fup[C] = {}, c[NT][C];
        #pragma unroll
        for(int k = 0; k < C; ++k) {
            const int j = j0 + lane * C + k;
            #pragma unroll
            for(int t = 0; t < NT; ++t) c[t][k] = (j < Lr? tk.t[t][j]: 0) * tk.k[t];
        }
        const bool carried = j0 > 0, last = j0 + W * C >= Lr;
        int Hnow = 0, Enow = 0, Hnext = 0, Enext = 0;
        if(carried) {
            if(lane < Lq) { Hnow = Hcarry[lane]; Enow = Ecarry[lane]; }
            if(W + lane < Lq) { Hnext = Hcarry[W + lane]; Enext = Ecarry[W + lane]; }
        }
        int Hend = 0, Eend = 0, prevLeft = 0;
        for(int step = 0; step < Lq + W - 1; ++step) {
            const int i = step - lane;
            int Hl = __shfl_up_sync(0xffffffffu, Hend, 1);
            int E = __shfl_up_sync(0xffffffffu, Eend, 1);
            int Hc = 0, Ec = 0;
            if(carried) {
                if(step && (step & (W - 1)) == 0) {
                    const int r = step + W + lane;
                    Hnow = Hnext; Enow = Enext;
                    Hnext = r < Lq? Hcarry[r]: 0; Enext = r < Lq? Ecarry[r]: 0;
                }
                Hc = __shfl_sync(0xffffffffu, Hnow, step & (W - 1));
                Ec = __shfl_sync(0xffffffffu, Enow, step & (W - 1));
            }
            Hend = Eend = 0;
            if(i >= 0 && i < Lq && j0 + lane * C < Lr) {
                if(lane == 0) { Hl = Hc; E = Ec; }
                int Hd = prevLeft;
                prevLeft = Hl;
                const int bias = tk.bias[i];
                int ql[NT];
                #pragma unroll
                for(int t = 0; t < NT; ++t) ql[t] = tk.q[t][i];
                #pragma unroll
                for(int k = 0; k < C; ++k) {
                    const int j = j0 + lane * C + k;
                    if(j < Lr) {
                        E = max(0, max(E - ge, Hl - go));
                        const int F = max(0, max(Fup[k] - ge, Hup[k] - go));
                        int s = bias;
                        #pragma unroll
                        for(int t = 0; t < NT; ++t) s += (int)__ldg(tk.m[t] + c[t][k] + ql[t]);
                        int H = max(0, Hd + s);
                        H = max(H, max(E, F));
                        Hd = Hup[k]; Hup[k] = H; Fup[k] = F; Hl = H;
                        best = max(best, H);
                        if(!last && j == j0 + W * C - 1) { Hcarry[i] = H; Ecarry[i] = E; }
                    }
                }
                Hend = Hl; Eend = E;
            }
        }
        __syncwarp();
    }
    for(int off = 16; off > 0; off >>= 1)
        best = max(best, __shfl_down_sync(0xffffffffu, best, off));
    return best;
}

// A launch's blocks stay on the device and take items until none is left (next counts them): item t is the pairs
// order[items[t / 2].x ..][0 ..
template<int NT, bool CT>
__global__ void __launch_bounds__(W * NW, CT? 3: 4) ScoreKernel(ScoreBatchDev b, const long long* order, const int2* items,
    int nitems, int* next, int* carry, int rows, int stagerows)
{
    extern __shared__ int smem[];
    signed char* staged = (signed char*)(smem + 4);
    const int warp = threadIdx.x / W, lane = threadIdx.x % W;
    int* Hcarry = carry + ((long long)blockIdx.x * NW + warp) * 2 * rows;
    int* Ecarry = Hcarry + rows;
    for(;;) {
        __syncthreads();  // the last item's number and profiles are no longer read
        if(threadIdx.x == 0) smem[0] = atomicAdd(next, 1);
        __syncthreads();
        const int t = smem[0];
        if(t >= 2 * nitems) return;
        const int2 item = items[t >> 1];
        const bool rev = t & 1;
        const int q = b.pair_query[order[item.x]], Lq = b.qlen[q], S = StageStride(Lq);
        const short* paa = (rev? b.rprof_aa: b.prof_aa) + b.qprofoff[q];
        const short* p3d = (rev? b.rprof_3di: b.prof_3di) + b.qprofoff[q];
        int fits = rows <= stagerows;
        if constexpr(CT) {
            if(fits) {
                int row = 0;
                #pragma unroll
                for(int f = 0; f < NT; ++f) {
                    const int K = b.tsize[f];
                    const short* M = b.tmat[f];
                    const short* ql = paa + (long long)(1 + f) * Lq;
                    for(int i = threadIdx.x; i < Lq; i += W * NW) {
                        const int l = ql[i], bias = f == 0? paa[i]: 0, si = Swizzle(i);
                        for(int a = 0; a < K; a++) {
                            const int v = __ldg(M + a * K + l) + bias;
                            fits &= v == (signed char)v;
                            staged[(row + a) * S + si] = (signed char)v;
                        }
                    }
                    row += K;
                }
            }
            fits = __syncthreads_and(fits);
            if(warp >= item.y) continue;
            const long long p = order[item.x + warp];
            const int Lr = b.tlen[p];
            const TracksCT<NT> tk = TracksCTOf<NT>(paa, b, b.tseqoff[p], Lq);
            int best;
            if(fits) {
                // track t's rows after the tracks' before it
                const signed char* sp[NT];
                sp[0] = staged;
                #pragma unroll
                for(int k = 1; k < NT; ++k) sp[k] = sp[k - 1] + b.tsize[k - 1] * S;
                best = ScorePair<true, NT>(sp, S, Lq, Lr, tk.t, b.gap_open, b.gap_extend, Hcarry, Ecarry, lane);
            } else
                best = ScorePairCT<NT>(tk, Lq, Lr, b.gap_open, b.gap_extend, Hcarry, Ecarry, lane);
            if(lane == 0) (rev? b.score_rev: b.score_fwd)[p] = best;
            continue;
        }
        if(fits)
            for(int a = 0; a < A; a++)
                for(int i = threadIdx.x; i < Lq; i += W * NW) {
                    const short va = paa[a * Lq + i], vs = p3d[a * Lq + i];
                    fits &= va == (signed char)va && vs == (signed char)vs;
                    staged[a * S + Swizzle(i)] = (signed char)va;
                    staged[(A + a) * S + Swizzle(i)] = (signed char)vs;
                }
        fits = __syncthreads_and(fits);
        if(warp >= item.y) continue;
        const long long p = order[item.x + warp];
        const int Lr = b.tlen[p];
        const Tracks<NT> tr = TracksOf<NT>(paa, p3d, b, b.tseqoff[p]);
        int best;
        if(fits) {
            const signed char* sp[NT];
            sp[0] = staged; sp[1] = staged + A * S;
            best = ScorePair<true, NT>(sp, S, Lq, Lr, tr.t, b.gap_open, b.gap_extend, Hcarry, Ecarry, lane);
        } else
            best = ScorePair<false, NT>(tr.p, Lq, Lq, Lr, tr.t, b.gap_open, b.gap_extend, Hcarry, Ecarry, lane);
        if(lane == 0) (rev? b.score_rev: b.score_fwd)[p] = best;
    }
}

template<typename T>
bool Upload(const T* host, size_t count, T** dev, std::string* reason, cudaStream_t stream)
{
    if(cudaMallocAsync((void**)dev, count * sizeof(T), stream) != cudaSuccess) { *reason = "cudaMalloc failed in the coarse alignment"; return false; }
    if(cudaMemcpyAsync(*dev, host, count * sizeof(T), cudaMemcpyHostToDevice, stream) != cudaSuccess) { *reason = "cudaMemcpy failed in the coarse alignment"; return false; }
    return true;
}

}// namespace

const ScoreActive* ScoreActiveView() { return g_active; }

std::string DeviceMemoryState()
{
    size_t freemem = 0, total = 0;
    unsigned long long reserved = 0, used = 0;
    cudaMemPool_t pool; int dev = 0;
    cudaMemGetInfo(&freemem, &total);
    if(cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetDefaultMemPool(&pool, dev) == cudaSuccess) {
        cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &reserved);
        cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &used);
    }
    cudaGetLastError();
    return " [device free " + std::to_string(freemem >> 20) + " MB, pool reserved " + std::to_string(reserved >> 20) +
           " MB used " + std::to_string(used >> 20) + " MB; scoring calls in progress " + std::to_string(g_calls.load()) +
           ", their uploads " + std::to_string(g_bytes.load() >> 20) + " MB]";
}

// A scoring call's device side (ScoreOnDevice): its stream, its arrays and the bytes it uploaded, counted among the
// calls in progress while it lives.
struct ScoreCall {
    ScoreBatchDev d{};
    int *dqlen = nullptr, *dpq = nullptr, *dtlen = nullptr, *dfwd = nullptr, *drev = nullptr;
    long long *dqoff = nullptr, *dtoff = nullptr, *dorder = nullptr;
    short *dpaa = nullptr, *dp3d = nullptr, *drpaa = nullptr, *drp3d = nullptr;
    unsigned char *dtaa = nullptr, *dt3d = nullptr;
    unsigned char* dtx[CUSCORE_MAX_TRACKS - 2] = {};
    short* dtm[CUSCORE_MAX_TRACKS] = {};
    int stagerows = 0;             // the longest query staged (StageLimit)
    cudaStream_t stream = nullptr;
    long long uploaded = 0;
    bool counted = false;
    std::vector<long long> order;  // the last launch's order, uploaded from here
    std::vector<int2> items;       // and its blocks' items
    std::string why;
    ~ScoreCall() { if(counted) { g_calls--; g_bytes -= uploaded; } }
};

namespace {

// The call's stream, uploads and score arrays; false with c.why on failure. The scoring kernel's instantiation for a
// batch's tracks: their number, and the tracks path (CT) or not.
template<typename F> auto ByTracks(const ScoreBatch& batch, F f)
{
    using Y = std::true_type;
    switch(batch.ntracks) {
        case 3: return f(std::integral_constant<int, 3>(), Y());
        case 4: return f(std::integral_constant<int, 4>(), Y());
        default: return batch.single? f(std::integral_constant<int, 2>(), Y()):
                                      f(std::integral_constant<int, 2>(), std::false_type());
    }
}

// The tracks' matrices' entries a call uploads (none off the tracks path).
long long MatrixEntries(const ScoreBatch& batch)
{
    long long n = 0;
    for(int t = 0; batch.single && t < batch.ntracks; t++) n += (long long)batch.tsize[t] * batch.tsize[t];
    return n;
}

bool Open(const ScoreBatch& batch, ScoreCall& c)
{
    if(batch.npairs < 1 || batch.nqueries < 1) { c.why = "the coarse alignment has no pairs"; return false; }
    if(batch.maxqlen > CUSCORE_MAX_QUERY_LENGTH) { c.why = "a query is longer than the scoring kernel carries"; return false; }
    if(batch.ntracks < 2 || batch.ntracks > CUSCORE_MAX_TRACKS || (!batch.single && batch.ntracks != 2)) {
        c.why = "the scoring takes 2 to " + std::to_string(CUSCORE_MAX_TRACKS) + " tracks (more than 2 on the tracks path)";
        return false;
    }
    c.uploaded = ScoreUploadBytes(batch.nqueries, batch.profentries, batch.tseqbytes, batch.npairs,
                                  batch.single? 2: 4, batch.ntracks, MatrixEntries(batch));
    g_calls++; g_bytes += c.uploaded; c.counted = true;
    std::string& why = c.why;
    cudaStream_t& stream = c.stream;
    bool ok = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess &&
        Upload(batch.qlen, batch.nqueries, &c.dqlen, &why, stream) &&
        Upload(batch.qprofoff, batch.nqueries, &c.dqoff, &why, stream) &&
        Upload(batch.prof_aa, batch.profentries, &c.dpaa, &why, stream) &&
        (batch.single || Upload(batch.prof_3di, batch.profentries, &c.dp3d, &why, stream)) &&
        Upload(batch.rprof_aa, batch.profentries, &c.drpaa, &why, stream) &&
        (batch.single || Upload(batch.rprof_3di, batch.profentries, &c.drp3d, &why, stream)) &&
        Upload(batch.pair_query, batch.npairs, &c.dpq, &why, stream) &&
        Upload(batch.tseqoff, batch.npairs, &c.dtoff, &why, stream) &&
        Upload(batch.tlen, batch.npairs, &c.dtlen, &why, stream) &&
        Upload(batch.tseq_aa, batch.tseqbytes, &c.dtaa, &why, stream) &&
        Upload(batch.tseq_3di, batch.tseqbytes, &c.dt3d, &why, stream) &&
        cudaMallocAsync((void**)&c.dfwd, batch.npairs * sizeof(int), stream) == cudaSuccess &&
        cudaMallocAsync((void**)&c.drev, batch.npairs * sizeof(int), stream) == cudaSuccess &&
        cudaMallocAsync((void**)&c.dorder, batch.npairs * sizeof(long long), stream) == cudaSuccess;
    for(int k = 2; ok && k < batch.ntracks; k++) ok = Upload(batch.tseq_x[k - 2], batch.tseqbytes, &c.dtx[k - 2], &why, stream);
    for(int t = 0; ok && batch.single && t < batch.ntracks; t++)
        ok = Upload(batch.tmat[t], (size_t)batch.tsize[t] * batch.tsize[t], &c.dtm[t], &why, stream);
    if(!ok) return false;
    ScoreBatchDev& d = c.d;
    d.qlen = c.dqlen; d.qprofoff = c.dqoff;
    d.prof_aa = c.dpaa; d.prof_3di = batch.single? c.dpaa: c.dp3d;
    d.rprof_aa = c.drpaa; d.rprof_3di = batch.single? c.drpaa: c.drp3d;
    d.pair_query = c.dpq; d.tseqoff = c.dtoff; d.tlen = c.dtlen; d.tseq_aa = c.dtaa; d.tseq_3di = c.dt3d;
    d.gap_open = batch.gap_open; d.gap_extend = batch.gap_extend;
    d.score_fwd = c.dfwd; d.score_rev = c.drev;
    d.rows = batch.rows; d.ntracks = batch.ntracks; d.single = batch.single;
    for(int k = 2; k < batch.ntracks; k++) d.tseq_x[k - 2] = c.dtx[k - 2];
    for(int t = 0; batch.single && t < batch.ntracks; t++) { d.tmat[t] = c.dtm[t]; d.tsize[t] = batch.tsize[t]; }
    c.stagerows = StageLimit(batch);
    const size_t shared = StageBytes(std::min(batch.maxqlen, c.stagerows), c.stagerows, StagedRows(batch));
    if(shared > 48 * 1024)
        ByTracks(batch, [shared](auto nt, auto ct) {
            return RaiseSharedLimit(ScoreKernel<decltype(nt)::value, decltype(ct)::value>, shared);
        });
    return true;
}

// A launch's items [begin, end) (Launch), its longest query's rows and the blocks it keeps on the device.
struct ScoreBin { int begin, end, rows, blocks; };

// The pairs [first, end) launched and their scores' copies queued, no wait; devmem: the device's free memory around the
// launch on the log (two waits).
template<int NT, bool CT>
bool LaunchT(const ScoreBatch& batch, ScoreCall& c, long long first, long long end, bool devmem)
{
    const int stagerows = c.stagerows, staged = StagedRows(batch);
    const int n = (int)(end - first);
    auto rows = [&batch, first](long long k) { return batch.qlen[batch.pair_query[first + k]]; };
    std::vector<int> byrows(n);
    for(int k = 0; k < n; k++) byrows[k] = k;
    std::stable_sort(byrows.begin(), byrows.end(), [&rows](int a, int b) { return rows(a) > rows(b); });
    c.order.resize(n);
    c.items.clear();
    for(int k = 0; k < n; k++) {
        c.order[k] = first + byrows[k];
        if(c.items.empty() || c.items.back().y == NW || batch.pair_query[c.order[k]] != batch.pair_query[c.order[k - 1]])
            c.items.push_back(int2{(int)(first + k), 0});
        c.items.back().y++;
    }
    int dev = 0, sms = 1;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    auto resident = [stagerows, staged](int r) {
        int blocks = 1;
        if(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, ScoreKernel<NT, CT>, W * NW, StageBytes(r, stagerows, staged))
           != cudaSuccess) {
            cudaGetLastError();
            blocks = 1;
        }
        return std::max(blocks, 1);
    };
    const int nitems = (int)c.items.size();
    std::vector<ScoreBin> bins;
    for(int t = 0, last = -1; t < nitems; t++) {
        const int r = batch.qlen[batch.pair_query[c.order[c.items[t].x - first]]];
        if(r == last) continue;
        last = r;
        const int blocks = resident(r);
        if(bins.empty() || (r <= stagerows) != (bins.back().rows <= stagerows) ||
           (blocks > bins.back().blocks && t - bins.back().begin >= sms * bins.back().blocks)) {
            if(!bins.empty()) bins.back().end = t;
            bins.push_back({t, nitems, r, blocks});
        }
    }
    // each launch's grid within the carried columns' memory
    long long carry = 0;
    std::vector<int> grids;
    for(const ScoreBin& bin: bins) {
        const long long perblock = (long long)NW * 2 * bin.rows * sizeof(int);
        const long long grid = std::max(1LL, std::min({2LL * (bin.end - bin.begin), (long long)sms * bin.blocks,
                                                       CUSCORE_CARRY_BYTES / perblock}));
        grids.push_back((int)grid);
        carry = std::max(carry, grid * perblock);
    }
    int2* ditems = nullptr; int* dnext = nullptr; int* dcarry = nullptr;
    bool ok = cudaMemcpyAsync(c.dorder + first, c.order.data(), c.order.size() * sizeof(long long), cudaMemcpyHostToDevice,
                              c.stream) == cudaSuccess &&
        cudaMallocAsync((void**)&ditems, (size_t)nitems * sizeof(int2), c.stream) == cudaSuccess &&
        cudaMallocAsync((void**)&dnext, bins.size() * sizeof(int), c.stream) == cudaSuccess &&
        cudaMallocAsync((void**)&dcarry, (size_t)carry, c.stream) == cudaSuccess &&
        cudaMemcpyAsync(ditems, c.items.data(), (size_t)nitems * sizeof(int2), cudaMemcpyHostToDevice, c.stream) == cudaSuccess &&
        cudaMemsetAsync(dnext, 0, bins.size() * sizeof(int), c.stream) == cudaSuccess;
    if(!ok && c.why.empty()) c.why = "cudaMalloc or cudaMemcpy failed in the coarse alignment's scoring launch";
    size_t freebefore = 0, freeafter = 0, total = 0;
    if(ok && devmem) { cudaStreamSynchronize(c.stream); cudaMemGetInfo(&freebefore, &total); }
    for(size_t k = 0; ok && k < bins.size(); k++)
        ScoreKernel<NT, CT><<<grids[k], W * NW, StageBytes(bins[k].rows, stagerows, staged), c.stream>>>(
            c.d, c.dorder, ditems + bins[k].begin, bins[k].end - bins[k].begin, dnext + k, dcarry, bins[k].rows, stagerows);
    if(ok && devmem) {  // what the first launch takes beside its arrays
        cudaStreamSynchronize(c.stream); cudaMemGetInfo(&freeafter, &total);
        fprintf(stderr, "DEVMEM scoring kernel: free %zu MB before its first launch, %zu MB after\n",
            freebefore >> 20, freeafter >> 20);
    }
    for(void* ptr: {(void*)ditems, (void*)dnext, (void*)dcarry})
        if(ptr) cudaFreeAsync(ptr, c.stream);
    const size_t bytes = (end - first) * sizeof(int);
    const cudaError_t launched = cudaGetLastError();
    if(ok && launched != cudaSuccess && c.why.empty())
        c.why = std::string("the scoring kernel's launch: ") + cudaGetErrorString(launched);
    return ok && launched == cudaSuccess &&
        cudaMemcpyAsync(batch.score_fwd + first, c.dfwd + first, bytes, cudaMemcpyDeviceToHost, c.stream) == cudaSuccess &&
        cudaMemcpyAsync(batch.score_rev + first, c.drev + first, bytes, cudaMemcpyDeviceToHost, c.stream) == cudaSuccess;
}

bool Launch(const ScoreBatch& batch, ScoreCall& c, long long first, long long end, bool devmem)
{
    return ByTracks(batch, [&](auto nt, auto ct) {
        return LaunchT<decltype(nt)::value, decltype(ct)::value>(batch, c, first, end, devmem);
    });
}

// The call's arrays freed and its stream drained and destroyed; false if the stream failed.
bool Close(ScoreCall& c)
{
    for(unsigned char* ptr: c.dtx)
        if(ptr) cudaFreeAsync(ptr, c.stream);
    for(short* ptr: c.dtm)
        if(ptr) cudaFreeAsync(ptr, c.stream);
    for(void* ptr: {(void*)c.dqlen, (void*)c.dqoff, (void*)c.dpaa, (void*)c.dp3d, (void*)c.drpaa, (void*)c.drp3d,
                    (void*)c.dpq, (void*)c.dtoff, (void*)c.dtlen, (void*)c.dtaa, (void*)c.dt3d, (void*)c.dfwd,
                    (void*)c.drev, (void*)c.dorder})
        if(ptr) cudaFreeAsync(ptr, c.stream);
    bool ok = true;
    if(c.stream) {
        if(cudaStreamSynchronize(c.stream) != cudaSuccess) ok = false;
        cudaStreamDestroy(c.stream);
        c.stream = nullptr;
    }
    return ok;
}

std::string Failed(const ScoreCall& c)
{
    return c.why + " (this call's uploads " + std::to_string(c.uploaded >> 20) + " MB)" + DeviceMemoryState();
}

}// namespace

bool ScoreOnDevice(const ScoreBatch& batch, std::string* reason, const std::function<void(int, int)>& onqueries)
{
    if(batch.npairs < 1 || batch.nqueries < 1) { if(reason) *reason = "the coarse alignment has no pairs"; return false; }
    if(batch.maxqlen > CUSCORE_MAX_QUERY_LENGTH) { if(reason) *reason = "a query is longer than the scoring kernel carries"; return false; }
    ScoreCall c;
    bool ok = Open(batch, c);
    if(ok) {
        int nextquery = 0;
        // the device arrays stay valid through every callback: the start alignment reads them
        ScoreActive active{c.d, c.stream, batch.maxqlen, batch.pair_query, batch.qlen, batch.tlen};
        g_active = &active;
        for(long long first = 0; ok && first < batch.npairs;) {
            long long end = onqueries? std::min(first + 65536, batch.npairs): batch.npairs;
            // Pairs are grouped by query; never publish half a query's scores.
            while(end < batch.npairs && batch.pair_query[end] == batch.pair_query[end - 1]) ++end;
            ok = Launch(batch, c, first, end, first == 0) && cudaStreamSynchronize(c.stream) == cudaSuccess;
            const int completed = end == batch.npairs? batch.nqueries: batch.pair_query[end];
            if(ok && onqueries && nextquery < completed) { onqueries(nextquery, completed); nextquery = completed; }
            first = end;
        }
        g_active = nullptr;
        if(!ok && c.why.empty()) c.why = std::string("the scoring kernel failed: ") + cudaGetErrorString(cudaGetLastError());
    }
    if(!Close(c)) ok = false;
    if(!ok && reason) *reason = Failed(c);
    return ok;
}

void* ScoreHostMemory::Get(size_t bytes)
{
    if(data_ && bytes <= bytes_) return data_;
    Release();
    if(cudaHostAlloc(&data_, bytes, cudaHostAllocPortable) == cudaSuccess) pinned_ = true;
    else { cudaGetLastError(); data_ = malloc(bytes); pinned_ = false; }
    bytes_ = data_? bytes: 0;
    return data_;
}

void ScoreHostMemory::Release()
{
    if(data_) { if(pinned_) cudaFreeHost(data_); else free(data_); }
    data_ = nullptr; bytes_ = 0; pinned_ = false;
}
