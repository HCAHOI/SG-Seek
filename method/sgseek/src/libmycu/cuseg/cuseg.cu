/* The segment search on the device (cuseg.cuh) */
#include "cuseg.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <thread>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

#define CUSEG_TRY(call, what) do { const cudaError_t e_ = (call); if(e_ != cudaSuccess) { \
    *reason = std::string("the segment search: ") + (what) + ": " + cudaGetErrorString(e_); return false; } } while(0)
#define CUSEG_LAUNCHED(what) CUSEG_TRY(cudaGetLastError(), what)

constexpr float PROGRES_CONTACT = 10.0f;  // Å, progres.contact_dist; a contact at distance <= it, itself included

// torch's silu: x * sigmoid(x)
__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }

// a linear layer, tiled C[m][n] = act(sum_k A[m][k] W[n][k] + bias[n]) (+ R[m][n]); A rows lda apart, W rows ldw apart
// (torch's Linear weight [out][in]), C and R rows ldc apart.
enum { ACT_NONE = 0, ACT_SILU = 1 };
constexpr int GT = 64, GK = 16;

__global__ void linear_kernel(const float* __restrict__ A, int lda, const float* __restrict__ W, int ldw,
                              const float* __restrict__ bias, const float* __restrict__ R, float* __restrict__ C,
                              int ldc, int M, int N, int K, int act)
{
    __shared__ float As[GK][GT + 1], Ws[GK][GT + 1];
    const int tx = threadIdx.x % 16, ty = threadIdx.x / 16;
    const int m0 = blockIdx.y * GT, n0 = blockIdx.x * GT;
    float acc[4][4] = {};
    for(int k0 = 0; k0 < K; k0 += GK) {
        for(int t = threadIdx.x; t < GT * GK; t += 256) {
            const int r = t / GK, k = t % GK;
            As[k][r] = (m0 + r < M && k0 + k < K)? A[(size_t)(m0 + r) * lda + k0 + k]: 0.0f;
            Ws[k][r] = (n0 + r < N && k0 + k < K)? W[(size_t)(n0 + r) * ldw + k0 + k]: 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for(int k = 0; k < GK; k++) {
            float a[4], w[4];
            #pragma unroll
            for(int i = 0; i < 4; i++) { a[i] = As[k][ty * 4 + i]; w[i] = Ws[k][tx * 4 + i]; }
            #pragma unroll
            for(int i = 0; i < 4; i++)
                #pragma unroll
                for(int j = 0; j < 4; j++) acc[i][j] = fmaf(a[i], w[j], acc[i][j]);
        }
        __syncthreads();
    }
    #pragma unroll
    for(int i = 0; i < 4; i++) {
        const int m = m0 + ty * 4 + i;
        if(m >= M) continue;
        #pragma unroll
        for(int j = 0; j < 4; j++) {
            const int n = n0 + tx * 4 + j;
            if(n >= N) continue;
            float v = acc[i][j];
            if(bias) v += bias[n];
            if(act == ACT_SILU) v = silu(v);
            if(R) v += R[(size_t)m * ldc + n];
            C[(size_t)m * ldc + n] = v;
        }
    }
}

bool Linear(const float* A, int lda, const float* W, int ldw, const float* bias, const float* R, float* C, int ldc,
            int M, int N, int K, int act, std::string* reason)
{
    if(M <= 0) return true;
    const dim3 grid((N + GT - 1) / GT, (M + GT - 1) / GT);
    linear_kernel<<<grid, 256>>>(A, lda, W, ldw, bias, R, C, ldc, M, N, K, act);
    CUSEG_LAUNCHED("a linear layer");
    return true;
}

// the graph and the node features node i of query q (local index li, query start q0, length L): its contacts within the
// query, itself included
__global__ void degree_kernel(const float* __restrict__ ca, const int* __restrict__ start, const int* __restrict__ len,
                              int nodes, int* __restrict__ deg)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i >= nodes) return;
    const int q0 = start[i], L = len[i];
    const float x = ca[3 * i], y = ca[3 * i + 1], z = ca[3 * i + 2];
    int n = 0;
    for(int j = q0; j < q0 + L; j++) {
        const float dx = x - ca[3 * j], dy = y - ca[3 * j + 1], dz = z - ca[3 * j + 2];
        n += sqrtf((dx * dx + dy * dy) + dz * dz) <= PROGRES_CONTACT;
    }
    deg[i] = n;
}

// the contacts in CSR order (each node's in ascending partner order, as adj.nonzero lists them) with their squared
// distances
__global__ void contacts_kernel(const float* __restrict__ ca, const int* __restrict__ start, const int* __restrict__ len,
                                const long long* __restrict__ ptr, int nodes, int* __restrict__ col, float* __restrict__ d2)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i >= nodes) return;
    const int q0 = start[i], L = len[i];
    const float x = ca[3 * i], y = ca[3 * i + 1], z = ca[3 * i + 2];
    long long e = ptr[i];
    for(int j = q0; j < q0 + L; j++) {
        const float dx = x - ca[3 * j], dy = y - ca[3 * j + 1], dz = z - ca[3 * j + 2];
        const float d = (dx * dx + dy * dy) + dz * dz;
        if(sqrtf(d) <= PROGRES_CONTACT) { col[e] = j; d2[e] = d; e++; }
    }
}

// progres.coords_to_graph's 68 features: normalized degree, first / last residue, the CA dihedral / pi on positions 1
// .. L-3, the residue index's 32 sines and 32 cosines
__global__ void features_kernel(const float* __restrict__ ca, const int* __restrict__ start, const int* __restrict__ len,
                                const float* __restrict__ normdeg, const float* __restrict__ invfreq, int nodes,
                                float* __restrict__ x)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i >= nodes) return;
    const int q0 = start[i], L = len[i], p = i - q0;
    float* f = x + (size_t)i * CUSEG_FEATURES;
    f[0] = normdeg[i];
    f[1] = p == 0? 1.0f: 0.0f;
    f[2] = p == L - 1? 1.0f: 0.0f;
    float tau = 0.0f;
    if(1 <= p && p <= L - 3) {
        const float* a = ca + 3 * (i - 1);
        const float ab[3] = {a[3] - a[0], a[4] - a[1], a[5] - a[2]};
        const float bc[3] = {a[6] - a[3], a[7] - a[4], a[8] - a[5]};
        const float cd[3] = {a[9] - a[6], a[10] - a[7], a[11] - a[8]};
        const float x1[3] = {ab[1] * bc[2] - ab[2] * bc[1], ab[2] * bc[0] - ab[0] * bc[2], ab[0] * bc[1] - ab[1] * bc[0]};
        const float x2[3] = {bc[1] * cd[2] - bc[2] * cd[1], bc[2] * cd[0] - bc[0] * cd[2], bc[0] * cd[1] - bc[1] * cd[0]};
        const float cx[3] = {x1[1] * x2[2] - x1[2] * x2[1], x1[2] * x2[0] - x1[0] * x2[2], x1[0] * x2[1] - x1[1] * x2[0]};
        const float nb = fmaxf(sqrtf((bc[0] * bc[0] + bc[1] * bc[1]) + bc[2] * bc[2]), 1e-12f);
        const float num = (cx[0] * (bc[0] / nb) + cx[1] * (bc[1] / nb)) + cx[2] * (bc[2] / nb);
        const float den = (x1[0] * x2[0] + x1[1] * x2[1]) + x1[2] * x2[2];
        tau = atan2f(num, den) / 3.14159265358979323846f;
    }
    f[3] = tau;
    const float r = (float)(p + 1);
    for(int k = 0; k < CUSEG_POS / 2; k++) {
        const float s = r * invfreq[k];
        f[4 + k] = sinf(s);
        f[4 + CUSEG_POS / 2 + k] = cosf(s);
    }
}

// one layer's messages se[e][h] = silu((a[i][h] + b[j][h]) + d2[e] w[h] + bias[h]) for the edges e of nodes [n0, n1)
// (a, b the node products with W1's two node blocks, w its distance column)
__global__ void edge_pre_kernel(const float* __restrict__ a, const float* __restrict__ b, const long long* __restrict__ ptr,
                                const int* __restrict__ col, const float* __restrict__ d2, const float* __restrict__ w,
                                const float* __restrict__ bias, int n0, int n1, long long e0, float* __restrict__ se)
{
    const int i = n0 + blockIdx.x;
    if(i >= n1) return;
    for(long long e = ptr[i]; e < ptr[i + 1]; e++) {
        const int j = col[e];
        const float d = d2[e];
        for(int h = threadIdx.x; h < CUSEG_HIDDEN; h += blockDim.x) {
            const float v = (a[(size_t)i * CUSEG_HIDDEN + h] + b[(size_t)j * CUSEG_HIDDEN + h]) + d * w[h] + bias[h];
            se[(size_t)(e - e0) * CUSEG_HIDDEN + h] = silu(v);
        }
    }
}

// mi[i][c] = sum over i's edges, in CSR order, of silu(y[e][c] + bias[c]); written into cat[i][128 + c]
__global__ void edge_post_kernel(const float* __restrict__ y, const float* __restrict__ bias,
                                 const long long* __restrict__ ptr, int n0, int n1, long long e0, float* __restrict__ cat)
{
    const int i = n0 + blockIdx.x, c = threadIdx.x;
    if(i >= n1 || c >= CUSEG_MESSAGE) return;
    float s = 0.0f;
    for(long long e = ptr[i]; e < ptr[i + 1]; e++) s += silu(y[(size_t)(e - e0) * CUSEG_MESSAGE + c] + bias[c]);
    cat[(size_t)i * (CUSEG_DIM + CUSEG_MESSAGE) + CUSEG_DIM + c] = s;
}

__global__ void copy_h_kernel(const float* __restrict__ h, int nodes, float* __restrict__ cat)
{
    const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if(t >= (size_t)nodes * CUSEG_DIM) return;
    const size_t i = t / CUSEG_DIM, c = t % CUSEG_DIM;
    cat[i * (CUSEG_DIM + CUSEG_MESSAGE) + c] = h[t];
}

// each query's node sum, in node order
__global__ void pool_kernel(const float* __restrict__ h, const long long* __restrict__ offsets, float* __restrict__ out)
{
    const int q = blockIdx.x, c = threadIdx.x;
    float s = 0.0f;
    for(long long i = offsets[q]; i < offsets[q + 1]; i++) s += h[(size_t)i * CUSEG_DIM + c];
    out[(size_t)q * CUSEG_DIM + c] = s;
}

// the search order-preserving 16-bit key of a half: larger key, larger value
__device__ __forceinline__ unsigned int halfkey(unsigned short h) { return (h & 0x8000u)? (~h & 0xFFFFu): (h | 0x8000u); }

constexpr int SQ = 32;  // queries a pass

// a segment's vector as floats, two dimensions at a time: float16, or int8 times its scale (applied to the sum)
__device__ __forceinline__ float2 pair_of(const __half* E, long long s, int d)
{
    return __half22float2(reinterpret_cast<const __half2*>(E + (size_t)s * CUSEG_DIM)[d]);
}
__device__ __forceinline__ float2 pair_of(const int8_t* E, long long s, int d)
{
    const int8_t* e = E + (size_t)s * CUSEG_DIM + 2 * d;
    return make_float2((float)e[0], (float)e[1]);
}

// best[q][r] = the half bits of max over r's segments of half(scale[s] sum_d E[s][d] Q[q][d]), Q the queries rounded to
// half; no scale for float16 rows
template<class T>
__global__ void best_kernel(const T* __restrict__ E, const float* __restrict__ scale, const long long* __restrict__ repoff,
                            int reps, const float* __restrict__ Q, int nq, unsigned short* __restrict__ best)
{
    __shared__ float Qs[SQ][CUSEG_DIM];
    for(int t = threadIdx.x; t < SQ * CUSEG_DIM; t += blockDim.x) {
        const int q = t / CUSEG_DIM, d = t % CUSEG_DIM;
        Qs[q][d] = q < nq? __half2float(__float2half_rn(Q[(size_t)q * CUSEG_DIM + d])): 0.0f;
    }
    __syncthreads();
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if(r >= reps) return;
    float top[SQ];
    #pragma unroll
    for(int q = 0; q < SQ; q++) top[q] = -INFINITY;
    for(long long s = repoff[r]; s < repoff[r + 1]; s++) {
        float acc[SQ] = {};
        for(int d = 0; d < CUSEG_DIM / 2; d++) {
            const float2 e = pair_of(E, s, d);
            #pragma unroll
            for(int q = 0; q < SQ; q++) acc[q] = fmaf(e.y, Qs[q][2 * d + 1], fmaf(e.x, Qs[q][2 * d], acc[q]));
        }
        const float f = scale? scale[s]: 1.0f;
        #pragma unroll
        for(int q = 0; q < SQ; q++) top[q] = fmaxf(top[q], __half2float(__float2half_rn(f * acc[q])));
    }
    for(int q = 0; q < nq && q < SQ; q++) best[(size_t)q * reps + r] = __half_as_ushort(__float2half_rn(top[q]));
}

// Query-specific ADC tables.
__global__ void pq_lut_kernel(const __half* books, const float* Q, int nq, int M, float* lut)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i >= SQ * M * 256) return;
    // All queries for one (subspace, codeword) are contiguous, matching one segment thread's consumption.
    const int q = i % SQ, m = i / (SQ * 256), c = (i / SQ) % 256, D = CUSEG_DIM / M;
    float acc = 0.0f;
    if(q < nq) for(int d = 0; d < D; ++d)
        acc = fmaf(__half2float(books[(m * 256 + c) * D + d]),
                   __half2float(__float2half_rn(Q[q * CUSEG_DIM + m * D + d])), acc);
    lut[i] = acc;
}

__global__ void best_pq_kernel(const uint8_t* codes, const long long* repoff, int reps,
                              const float* lut, int nq, int M, unsigned short* best)
{
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if(r >= reps) return;
    float top[SQ];
    #pragma unroll
    for(int q = 0; q < SQ; ++q) top[q] = -INFINITY;
    for(long long s = repoff[r]; s < repoff[r + 1]; ++s) {
        float acc[SQ] = {};
        for(int m = 0; m < M; ++m) {
            const int c = codes[(size_t)s * M + m];
            const float4* values = reinterpret_cast<const float4*>(lut + (m * 256 + c) * SQ);
            #pragma unroll
            for(int q = 0; q < SQ / 4; ++q) {
                const float4 v = values[q];
                acc[4 * q] += v.x; acc[4 * q + 1] += v.y;
                acc[4 * q + 2] += v.z; acc[4 * q + 3] += v.w;
            }
        }
        #pragma unroll
        for(int q = 0; q < SQ; ++q) top[q] = fmaxf(top[q], __half2float(__float2half_rn(acc[q])));
    }
    for(int q = 0; q < nq; ++q) best[(size_t)q * reps + r] = __half_as_ushort(__float2half_rn(top[q]));
}

// The binary codes' estimate (RaBitQ's, without a rotation)
__global__ void best_bits_kernel(const uint32_t* __restrict__ B, const float* __restrict__ invf,
                                 const long long* __restrict__ repoff, int reps, const float* __restrict__ Q, int nq,
                                 unsigned short* __restrict__ best)
{
    __shared__ float Qs[SQ][CUSEG_DIM];
    __shared__ float Qsum[SQ];
    for(int t = threadIdx.x; t < SQ * CUSEG_DIM; t += blockDim.x) {
        const int q = t / CUSEG_DIM, d = t % CUSEG_DIM;
        Qs[q][d] = q < nq? __half2float(__float2half_rn(Q[(size_t)q * CUSEG_DIM + d])): 0.0f;
    }
    __syncthreads();
    for(int q = threadIdx.x; q < SQ; q += blockDim.x) {
        float v = 0.0f;
        for(int d = 0; d < CUSEG_DIM; d++) v += Qs[q][d];
        Qsum[q] = v;
    }
    __syncthreads();
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if(r >= reps) return;
    float top[SQ];
    #pragma unroll
    for(int q = 0; q < SQ; q++) top[q] = -INFINITY;
    for(long long s = repoff[r]; s < repoff[r + 1]; s++) {
        float acc[SQ] = {};
        for(int w = 0; w < CUSEG_DIM / 32; w++) {
            unsigned bits = B[(size_t)s * (CUSEG_DIM / 32) + w];
            while(bits) {
                const int d = 32 * w + __ffs(bits) - 1;
                bits &= bits - 1;
                #pragma unroll
                for(int q = 0; q < SQ; q++) acc[q] += Qs[q][d];
            }
        }
        const float f = invf[s];
        #pragma unroll
        for(int q = 0; q < SQ; q++) top[q] = fmaxf(top[q], __half2float(__float2half_rn((2.0f * acc[q] - Qsum[q]) * f)));
    }
    for(int q = 0; q < nq && q < SQ; q++) best[(size_t)q * reps + r] = __half_as_ushort(__float2half_rn(top[q]));
}

// per query (blockIdx.y) the histogram of a key byte among the keys whose high byte is hi (any when hi < 0)
__global__ void hist_kernel(const unsigned short* __restrict__ best, int reps, const int* __restrict__ hi, int shift,
                            unsigned int* __restrict__ hist)
{
    __shared__ unsigned int h[256];
    for(int t = threadIdx.x; t < 256; t += blockDim.x) h[t] = 0;
    __syncthreads();
    const int q = blockIdx.y;
    const unsigned short* row = best + (size_t)q * reps;
    const int want = hi? hi[q]: -1;
    for(int r = blockIdx.x * blockDim.x + threadIdx.x; r < reps; r += gridDim.x * blockDim.x) {
        const unsigned int k = halfkey(row[r]);
        if(want < 0 || (int)(k >> 8) == want) atomicAdd(&h[(k >> shift) & 0xFFu], 1u);
    }
    __syncthreads();
    for(int t = threadIdx.x; t < 256; t += blockDim.x) if(h[t]) atomicAdd(&hist[(size_t)q * 256 + t], h[t]);
}

// per query the representatives whose key is at least its threshold, with their keys, into its slots
__global__ void select_kernel(const unsigned short* __restrict__ best, int reps, const unsigned int* __restrict__ thr,
                              int cap, unsigned int* __restrict__ count, int* __restrict__ out,
                              unsigned short* __restrict__ outkey)
{
    const int q = blockIdx.y;
    const unsigned short* row = best + (size_t)q * reps;
    for(int r = blockIdx.x * blockDim.x + threadIdx.x; r < reps; r += gridDim.x * blockDim.x) {
        const unsigned int key = halfkey(row[r]);
        if(key >= thr[q]) {
            const unsigned int at = atomicAdd(&count[q], 1u);
            if(at < (unsigned int)cap) { out[(size_t)q * cap + at] = r; outkey[(size_t)q * cap + at] = (unsigned short)key; }
        }
    }
}

template<class T>
bool Alloc(T** p, size_t count, std::string* reason, const char* what)
{
    CUSEG_TRY(cudaMalloc((void**)p, std::max<size_t>(1, count) * sizeof(T)), what);
    return true;
}

template<class T>
bool Put(T** p, const T* host, size_t count, std::string* reason, const char* what)
{
    if(!Alloc(p, count, reason, what)) return false;
    if(count) CUSEG_TRY(cudaMemcpy(*p, host, count * sizeof(T), cudaMemcpyHostToDevice), what);
    return true;
}

}// namespace

// the engine
struct SegmentEngine::Impl {
    struct Lin { float* w = nullptr; float* b = nullptr; };
    Lin nodeenc, nodedec0, nodedec3, graphdec0, graphdec4;
    struct Layer { Lin edge0, edge3, node0, node3; float* dist = nullptr; } layers[CUSEG_LAYERS];
    float* invfreq = nullptr;
    __half* emb = nullptr;
    int8_t* emb8 = nullptr;  // the int8 index, with its scales
    int pqm = 0;
    __half* pqbooks = nullptr;
    float* scale = nullptr;
    long long* repoff = nullptr;
    int reps = 0;
    // Sharded (the vectors above the device's budget): consecutive representatives, one range resident at a time and
    // uploaded from the caller's arrays, which then outlive the search
    struct Shard { int r0, r1; };
    std::vector<Shard> shards;
    int current = -1;
    const void* hostemb = nullptr;
    const float* hostscale = nullptr;
    std::vector<long long> hostrepoff;
    size_t rowbytes = 0;
    // binary codes (LoadBinary): the device rows are the signs, the scales 1 / sum |x|; each query's top pool x top by
    // their estimate reranked here by the stored int8 vectors as best_kernel scores them
    bool binary = false;
    int pool = 1;
    std::vector<float> invf;
    const int8_t* rerank = nullptr;
    const float* rerankscale = nullptr;
    bool Load(const void* emb, const float* scale, size_t segments, const std::vector<long long>& repoff, size_t rowbytes,
              std::string* reason);
    bool LoadShard(int s, std::string* reason);
    std::vector<void*> owned;
    ~Impl() { for(void* p: owned) cudaFree(p); }
    template<class T> T* Keep(T* p) { owned.push_back(p); return p; }
};

SegmentEngine::SegmentEngine(): impl_(new Impl) {}
SegmentEngine::~SegmentEngine() { delete impl_; }

bool SegmentEngine::LoadWeights(const SegWeights& w, std::string* reason)
{
    Impl& d = *impl_;
    auto lin = [&](const SegWeights::Linear& l, size_t out, size_t in, Impl::Lin& to, const char* what) {
        if(l.w.size() != out * in || l.b.size() != out) { *reason = std::string("the segment encoder's ") + what + " has the wrong shape"; return false; }
        if(!Put(&to.w, l.w.data(), l.w.size(), reason, what) || !Put(&to.b, l.b.data(), l.b.size(), reason, what)) return false;
        d.Keep(to.w); d.Keep(to.b);
        return true;
    };
    if(!lin(w.nodeenc, CUSEG_DIM, CUSEG_FEATURES, d.nodeenc, "node_enc")) return false;
    for(int k = 0; k < CUSEG_LAYERS; k++) {
        const SegWeights::Layer& l = w.layers[k];
        Impl::Layer& to = d.layers[k];
        if(!lin(l.edge0, CUSEG_HIDDEN, 2 * CUSEG_DIM + 1, to.edge0, "edge_mlp.0") ||
           !lin(l.edge3, CUSEG_MESSAGE, CUSEG_HIDDEN, to.edge3, "edge_mlp.3") ||
           !lin(l.node0, CUSEG_HIDDEN, CUSEG_DIM + CUSEG_MESSAGE, to.node0, "node_mlp.0") ||
           !lin(l.node3, CUSEG_DIM, CUSEG_HIDDEN, to.node3, "node_mlp.3")) return false;
        // edge_mlp.0's distance column, contiguous
        std::vector<float> col(CUSEG_HIDDEN);
        for(int h = 0; h < CUSEG_HIDDEN; h++) col[h] = l.edge0.w[(size_t)h * (2 * CUSEG_DIM + 1) + 2 * CUSEG_DIM];
        if(!Put(&to.dist, col.data(), col.size(), reason, "edge_mlp.0's distance column")) return false;
        d.Keep(to.dist);
    }
    if(!lin(w.nodedec0, CUSEG_DIM, CUSEG_DIM, d.nodedec0, "node_dec.0") || !lin(w.nodedec3, CUSEG_DIM, CUSEG_DIM, d.nodedec3, "node_dec.3") ||
       !lin(w.graphdec0, CUSEG_DIM, CUSEG_DIM, d.graphdec0, "graph_dec.0") || !lin(w.graphdec4, CUSEG_DIM, CUSEG_DIM, d.graphdec4, "graph_dec.4"))
        return false;
    if(w.invfreq.size() != CUSEG_POS / 2) { *reason = "the segment encoder's inv_freq has the wrong size"; return false; }
    if(!Put(&d.invfreq, w.invfreq.data(), w.invfreq.size(), reason, "inv_freq")) return false;
    d.Keep(d.invfreq);
    return true;
}

namespace {
// bytes from the host to the device through two pinned buffers, a part copied into one while the other's transfer runs
bool Upload(void* to, const void* from, size_t bytes, std::string* reason)
{
    const size_t part = std::min<size_t>(bytes, (size_t)1 << 28);
    char* pinned[2] = {};
    cudaEvent_t done[2] = {};
    bool ok = true;
    for(int k = 0; k < 2 && ok; k++) {
        ok = cudaMallocHost((void**)&pinned[k], std::max<size_t>(1, part)) == cudaSuccess && cudaEventCreate(&done[k]) == cudaSuccess;
    }
    bool used[2] = {};
    for(size_t at = 0, n = 0; ok && at < bytes; at += part, n++) {
        const int b = (int)(n % 2);
        const size_t k = std::min(part, bytes - at);
        if(used[b]) ok = cudaEventSynchronize(done[b]) == cudaSuccess;
        if(!ok) break;
        memcpy(pinned[b], reinterpret_cast<const char*>(from) + at, k);
        ok = cudaMemcpyAsync(reinterpret_cast<char*>(to) + at, pinned[b], k, cudaMemcpyHostToDevice, 0) == cudaSuccess &&
             cudaEventRecord(done[b], 0) == cudaSuccess;
        used[b] = true;
    }
    ok = ok && cudaDeviceSynchronize() == cudaSuccess;
    for(int k = 0; k < 2; k++) { if(pinned[k]) cudaFreeHost(pinned[k]); if(done[k]) cudaEventDestroy(done[k]); }
    if(!ok) { *reason = std::string("the segment search: the index upload failed: ") + cudaGetErrorString(cudaGetLastError()); return false; }
    return true;
}
}// namespace

// The shard budget: SGSEEK_SCAN_SHARD_MB when set (the scans' knob), else the device's free memory less 4 GB (the
// search's selections and the scans beside it), halved when the vectors do not fit it.
static size_t SegShardBudget(size_t bytes)
{
    if(const char* mb = getenv("SGSEEK_SCAN_SHARD_MB")) return (size_t)std::max(1LL, atoll(mb)) << 20;
    size_t free = 0, total = 0;
    if(cudaMemGetInfo(&free, &total) != cudaSuccess) return SIZE_MAX;
    const size_t reserve = (size_t)4 << 30;
    return bytes + reserve <= free ? SIZE_MAX : (free > reserve ? (free - reserve) / 2 : free / 4);
}

bool SegmentEngine::Impl::Load(const void* emb, const float* scale, size_t segments, const std::vector<long long>& repoff,
                               size_t rowbytes, std::string* reason)
{
    Impl& d = *this;
    if(repoff.size() < 2 || repoff.front() != 0 || (size_t)repoff.back() != segments) { *reason = "the segment index's ranges do not cover its segments"; return false; }
    size_t free_before = 0, total_bytes = 0;
    CUSEG_TRY(cudaMemGetInfo(&free_before, &total_bytes), "memory before loading segment vectors");
    d.reps = (int)repoff.size() - 1;
    d.rowbytes = rowbytes;
    const size_t per = rowbytes + (scale ? sizeof(float) : 0);
    const size_t budget = SegShardBudget(segments * per);
    d.shards.clear();
    for(int r0 = 0; r0 < d.reps; ) {
        int r1 = r0 + 1;
        while(r1 < d.reps && (size_t)(repoff[r1 + 1] - repoff[r0]) * per <= budget) ++r1;
        d.shards.push_back({r0, r1});
        r0 = r1;
    }
    if(segments * per <= budget) d.shards.assign(1, {0, d.reps});
    size_t most = 0, mostreps = 0;
    for(const auto& h: d.shards) { most = std::max(most, (size_t)(repoff[h.r1] - repoff[h.r0])); mostreps = std::max(mostreps, (size_t)(h.r1 - h.r0)); }
    d.hostemb = emb; d.hostscale = scale; d.hostrepoff = repoff;
    if(!Alloc(&d.repoff, mostreps + 1, reason, "the representatives' ranges")) return false;
    d.Keep(d.repoff);
    if(scale) {
        if(!Alloc(&d.scale, most, reason, "the segment embeddings' scales")) return false;
        d.Keep(d.scale);
    }
    if(rowbytes != CUSEG_DIM * sizeof(__half)) {
        if(!Alloc(&d.emb8, most * rowbytes, reason, "the segment embeddings")) return false;
        d.Keep(d.emb8);
    } else {
        if(!Alloc(&d.emb, most * CUSEG_DIM, reason, "the segment embeddings")) return false;
        d.Keep(d.emb);
    }
    d.current = -1;
    if(!d.LoadShard(0, reason)) return false;
    size_t free_after = 0;
    CUSEG_TRY(cudaMemGetInfo(&free_after, &total_bytes), "memory after loading segment vectors");
    fprintf(stderr, "SEGMENT_STORAGE row_bytes=%zu resident_segments=%zu vector_bytes=%zu range_bytes=%zu device_free_delta_bytes=%lld\n",
            rowbytes, most, most * per, (mostreps + 1) * sizeof(long long),
            (long long)free_before - (long long)free_after);
    fflush(stderr);
    // one shard: the caller's arrays are not read again
    if(d.shards.size() == 1) { d.hostemb = nullptr; d.hostscale = nullptr; }
    else { fprintf(stderr, "SEGMENT_SHARDS %zu (%zu representatives)\n", d.shards.size(), d.hostrepoff.size() - 1); fflush(stderr); }
    return true;
}

bool SegmentEngine::Impl::LoadShard(int s, std::string* reason)
{
    if(current == s) return true;
    const Shard& h = shards[s];
    const long long s0 = hostrepoff[h.r0], s1 = hostrepoff[h.r1];
    std::vector<long long> off(hostrepoff.begin() + h.r0, hostrepoff.begin() + h.r1 + 1);
    for(long long& o: off) o -= s0;
    CUSEG_TRY(cudaMemcpy(repoff, off.data(), off.size() * sizeof(long long), cudaMemcpyHostToDevice), "the representatives' ranges");
    void* to = emb8 ? (void*)emb8 : (void*)emb;
    if(!Upload(to, (const char*)hostemb + (size_t)s0 * rowbytes, (size_t)(s1 - s0) * rowbytes, reason)) return false;
    if(scale) CUSEG_TRY(cudaMemcpy(scale, hostscale + s0, (size_t)(s1 - s0) * sizeof(float), cudaMemcpyHostToDevice),
                        "the segment embeddings' scales");
    reps = h.r1 - h.r0;
    current = s;
    return true;
}

bool SegmentEngine::LoadIndex(const uint16_t* emb, size_t segments, const std::vector<long long>& repoff, std::string* reason)
{
    return impl_->Load(emb, nullptr, segments, repoff, CUSEG_DIM * sizeof(__half), reason);
}

bool SegmentEngine::LoadIndex(const int8_t* emb, const float* scale, size_t segments, const std::vector<long long>& repoff,
                              std::string* reason)
{
    return impl_->Load(emb, scale, segments, repoff, CUSEG_DIM, reason);
}

bool SegmentEngine::LoadBinary(const uint32_t* bits, const float* invf, const int8_t* emb, const float* scale,
                               size_t segments, const std::vector<long long>& repoff, int pool, std::string* reason)
{
    Impl& d = *impl_;
    d.binary = true; d.pool = std::max(1, pool);
    d.invf.assign(invf, invf + segments);
    d.rerank = emb; d.rerankscale = scale;
    return d.Load(bits, d.invf.data(), segments, repoff, CUSEG_DIM / 8, reason);
}

bool SegmentEngine::LoadPQ(const uint8_t* codes, const float* books, int M, size_t segments,
                           const std::vector<long long>& repoff, std::string* reason)
{
    if(M < 1 || M > CUSEG_DIM || CUSEG_DIM % M) { *reason = "PQ subspaces must divide 128"; return false; }
    Impl& d = *impl_;
    d.pqm = M;
    std::vector<__half> halfbooks((size_t)256 * CUSEG_DIM);
    for(size_t i = 0; i < halfbooks.size(); ++i) {
        if(!std::isfinite(books[i])) { *reason = "nonfinite PQ centroid"; return false; }
        halfbooks[i] = __float2half_rn(books[i]);
    }
    if(!Put(&d.pqbooks, halfbooks.data(), halfbooks.size(), reason, "PQ centroids")) return false;
    d.Keep(d.pqbooks);
    return d.Load(codes, nullptr, segments, repoff, (size_t)M, reason);
}

bool SegmentEngine::Embed(const float* ca, const std::vector<long long>& offsets, std::vector<float>& out, std::string* reason)
{
    Impl& d = *impl_;
    const int nq = (int)offsets.size() - 1;
    out.assign((size_t)std::max(0, nq) * CUSEG_DIM, 0.0f);
    if(nq < 1) return true;
    const int nodes = (int)offsets.back();
    std::vector<int> start(nodes), len(nodes);
    for(int q = 0; q < nq; q++)
        for(long long i = offsets[q]; i < offsets[q + 1]; i++) { start[i] = (int)offsets[q]; len[i] = (int)(offsets[q + 1] - offsets[q]); }
    std::vector<void*> scratch;
    struct Free { std::vector<void*>& v; ~Free() { for(void* p: v) cudaFree(p); } } freeing{scratch};
    auto put = [&](auto** p, const auto* host, size_t n, const char* what) {
        if(!Put(p, host, n, reason, what)) return false;
        scratch.push_back(*p);
        return true;
    };
    auto alloc = [&](auto** p, size_t n, const char* what) {
        if(!Alloc(p, n, reason, what)) return false;
        scratch.push_back(*p);
        return true;
    };
    float* dca; int* dstart; int* dlen; int* ddeg;
    if(!put(&dca, ca, (size_t)nodes * 3, "the queries' CA") || !put(&dstart, start.data(), start.size(), "the queries' starts") ||
       !put(&dlen, len.data(), len.size(), "the queries' lengths") || !alloc(&ddeg, nodes, "the degrees")) return false;
    const int TB = 128, NB = (nodes + TB - 1) / TB;
    degree_kernel<<<NB, TB>>>(dca, dstart, dlen, nodes, ddeg);
    CUSEG_LAUNCHED("the contact degrees");
    std::vector<int> deg(nodes);
    CUSEG_TRY(cudaMemcpy(deg.data(), ddeg, nodes * sizeof(int), cudaMemcpyDeviceToHost), "the contact degrees");
    // the CSR and each node's degree over its query's largest
    std::vector<long long> ptr(nodes + 1, 0);
    for(int i = 0; i < nodes; i++) ptr[i + 1] = ptr[i] + deg[i];
    std::vector<float> normdeg(nodes);
    for(int q = 0; q < nq; q++) {
        int most = 0;
        for(long long i = offsets[q]; i < offsets[q + 1]; i++) most = std::max(most, deg[i]);
        for(long long i = offsets[q]; i < offsets[q + 1]; i++) normdeg[i] = (float)deg[i] / (float)most;
    }
    const long long edges = ptr[nodes];
    long long* dptr; int* dcol; float* dd2; float* dnorm; float* dx; float* dh; float* dcat; float* da; float* db;
    float* dt;
    if(!put(&dptr, ptr.data(), ptr.size(), "the contacts' offsets") || !alloc(&dcol, edges, "the contacts") ||
       !alloc(&dd2, edges, "the contacts' distances") || !put(&dnorm, normdeg.data(), normdeg.size(), "the degrees") ||
       !alloc(&dx, (size_t)nodes * CUSEG_FEATURES, "the node features") || !alloc(&dh, (size_t)nodes * CUSEG_DIM, "the nodes") ||
       !alloc(&dcat, (size_t)nodes * (CUSEG_DIM + CUSEG_MESSAGE), "the node MLP's input") ||
       !alloc(&da, (size_t)nodes * CUSEG_HIDDEN, "the edge MLP's node products") ||
       !alloc(&db, (size_t)nodes * CUSEG_HIDDEN, "the edge MLP's node products") ||
       !alloc(&dt, (size_t)nodes * CUSEG_HIDDEN, "the node MLP's hidden layer")) return false;
    contacts_kernel<<<NB, TB>>>(dca, dstart, dlen, dptr, nodes, dcol, dd2);
    CUSEG_LAUNCHED("the contacts");
    features_kernel<<<NB, TB>>>(dca, dstart, dlen, dnorm, d.invfreq, nodes, dx);
    CUSEG_LAUNCHED("the node features");
    if(!Linear(dx, CUSEG_FEATURES, d.nodeenc.w, CUSEG_FEATURES, d.nodeenc.b, nullptr, dh, CUSEG_DIM, nodes, CUSEG_DIM,
               CUSEG_FEATURES, ACT_NONE, reason)) return false;
    // the edges in parts of whole nodes, at most CHUNK edges (or one node's) a part
    const long long CHUNK = (long long)1 << 18;
    long long most = 0;
    for(int i = 0; i < nodes; i++) most = std::max<long long>(most, deg[i]);
    const long long room = std::max(CHUNK, most);
    float* dse; float* dy;
    if(!alloc(&dse, (size_t)std::min(room, edges) * CUSEG_HIDDEN, "the edge MLP's hidden layer") ||
       !alloc(&dy, (size_t)std::min(room, edges) * CUSEG_MESSAGE, "the edge MLP's output")) return false;
    const int W1 = 2 * CUSEG_DIM + 1;
    for(int k = 0; k < CUSEG_LAYERS; k++) {
        const Impl::Layer& L = d.layers[k];
        if(!Linear(dh, CUSEG_DIM, L.edge0.w, W1, nullptr, nullptr, da, CUSEG_HIDDEN, nodes, CUSEG_HIDDEN, CUSEG_DIM, ACT_NONE, reason) ||
           !Linear(dh, CUSEG_DIM, L.edge0.w + CUSEG_DIM, W1, nullptr, nullptr, db, CUSEG_HIDDEN, nodes, CUSEG_HIDDEN, CUSEG_DIM, ACT_NONE, reason))
            return false;
        for(int n0 = 0; n0 < nodes;) {
            int n1 = n0 + 1;
            while(n1 < nodes && ptr[n1 + 1] - ptr[n0] <= room) n1++;
            const long long e0 = ptr[n0], ne = ptr[n1] - e0;
            edge_pre_kernel<<<n1 - n0, 128>>>(da, db, dptr, dcol, dd2, L.dist, L.edge0.b, n0, n1, e0, dse);
            CUSEG_LAUNCHED("the edge MLP's first layer");
            if(!Linear(dse, CUSEG_HIDDEN, L.edge3.w, CUSEG_HIDDEN, nullptr, nullptr, dy, CUSEG_MESSAGE, (int)ne, CUSEG_MESSAGE,
                       CUSEG_HIDDEN, ACT_NONE, reason)) return false;
            edge_post_kernel<<<n1 - n0, CUSEG_MESSAGE>>>(dy, L.edge3.b, dptr, n0, n1, e0, dcat);
            CUSEG_LAUNCHED("the messages");
            n0 = n1;
        }
        copy_h_kernel<<<(int)(((size_t)nodes * CUSEG_DIM + 255) / 256), 256>>>(dh, nodes, dcat);
        CUSEG_LAUNCHED("the node MLP's input");
        if(!Linear(dcat, CUSEG_DIM + CUSEG_MESSAGE, L.node0.w, CUSEG_DIM + CUSEG_MESSAGE, L.node0.b, nullptr, dt, CUSEG_HIDDEN,
                   nodes, CUSEG_HIDDEN, CUSEG_DIM + CUSEG_MESSAGE, ACT_SILU, reason) ||
           !Linear(dt, CUSEG_HIDDEN, L.node3.w, CUSEG_HIDDEN, L.node3.b, dh, dh, CUSEG_DIM, nodes, CUSEG_DIM, CUSEG_HIDDEN,
                   ACT_NONE, reason)) return false;
    }
    // node_dec, the sum over each query's nodes, graph_dec
    float* dpool; float* dg; long long* doff;
    if(!Linear(dh, CUSEG_DIM, d.nodedec0.w, CUSEG_DIM, d.nodedec0.b, nullptr, dt, CUSEG_DIM, nodes, CUSEG_DIM, CUSEG_DIM, ACT_SILU, reason) ||
       !Linear(dt, CUSEG_DIM, d.nodedec3.w, CUSEG_DIM, d.nodedec3.b, nullptr, dh, CUSEG_DIM, nodes, CUSEG_DIM, CUSEG_DIM, ACT_NONE, reason) ||
       !put(&doff, offsets.data(), offsets.size(), "the queries' offsets") || !alloc(&dpool, (size_t)nq * CUSEG_DIM, "the pooled nodes") ||
       !alloc(&dg, (size_t)nq * CUSEG_DIM, "the graph decoder's hidden layer")) return false;
    pool_kernel<<<nq, CUSEG_DIM>>>(dh, doff, dpool);
    CUSEG_LAUNCHED("the pooling");
    if(!Linear(dpool, CUSEG_DIM, d.graphdec0.w, CUSEG_DIM, d.graphdec0.b, nullptr, dg, CUSEG_DIM, nq, CUSEG_DIM, CUSEG_DIM, ACT_SILU, reason) ||
       !Linear(dg, CUSEG_DIM, d.graphdec4.w, CUSEG_DIM, d.graphdec4.b, nullptr, dpool, CUSEG_DIM, nq, CUSEG_DIM, CUSEG_DIM, ACT_NONE, reason))
        return false;
    CUSEG_TRY(cudaMemcpy(out.data(), dpool, out.size() * sizeof(float), cudaMemcpyDeviceToHost), "the embeddings");
    // normalize(out, dim=1): x / max(|x|, 1e-12)
    for(int q = 0; q < nq; q++) {
        float* v = out.data() + (size_t)q * CUSEG_DIM;
        float s = 0.0f;
        for(int c = 0; c < CUSEG_DIM; c++) s += v[c] * v[c];
        const float n = std::max(std::sqrt(s), 1e-12f);
        for(int c = 0; c < CUSEG_DIM; c++) v[c] /= n;
    }
    return true;
}

bool SegmentEngine::Search(const std::vector<float>& embeddings, int queries, int top, std::vector<std::vector<int>>& rows,
                           std::string* reason)
{
    Impl& d = *impl_;
    rows.assign(std::max(0, queries), {});
    if(queries < 1 || d.hostrepoff.size() < 2 || top < 1) return true;
    int most = 0;
    for(const auto& h: d.shards) most = std::max(most, h.r1 - h.r0);
    std::vector<void*> scratch;
    struct Free { std::vector<void*>& v; ~Free() { for(void* p: v) cudaFree(p); } } freeing{scratch};
    float* dq; float* dlut = nullptr; unsigned short* dbest; unsigned int* dhist; int* dhi; unsigned int* dthr; unsigned int* dcount; int* dsel;
    unsigned short* dselkey;
    // the selection's slots: every representative above the threshold value and its ties
    const int cap = most;
    auto alloc = [&](auto** p, size_t n, const char* what) {
        if(!Alloc(p, n, reason, what)) return false;
        scratch.push_back(*p);
        return true;
    };
    if(!alloc(&dq, (size_t)SQ * CUSEG_DIM, "the queries' embeddings") || !alloc(&dbest, (size_t)SQ * most, "the best cosines") ||
       !alloc(&dhist, (size_t)SQ * 256, "the histograms") || !alloc(&dhi, SQ, "the high bytes") ||
       !alloc(&dthr, SQ, "the thresholds") || !alloc(&dcount, SQ, "the selections' counts") ||
       !alloc(&dsel, (size_t)SQ * cap, "the selections") || !alloc(&dselkey, (size_t)SQ * cap, "the selections' keys"))
        return false;
    if(d.pqm && !alloc(&dlut, (size_t)SQ * d.pqm * 256, "PQ lookup tables")) return false;
    std::vector<unsigned int> hist((size_t)SQ * 256), count(SQ), thr(SQ);
    std::vector<int> hi(SQ), sel;
    std::vector<unsigned short> keys;
    // each query's top k of each shard with their keys, in (key, representative) order
    std::vector<std::vector<std::pair<unsigned int, int>>> got(queries);
    const int want = d.binary? (int)std::min<long long>((long long)top * d.pool, INT32_MAX): top;
    for(size_t shard = 0; shard < d.shards.size(); ++shard) {
    if(!d.LoadShard((int)shard, reason)) return false;
    const int R = d.reps, k = std::min(want, R), rep0 = d.shards[shard].r0;
    const int scanblocks = std::min(1024, (R + 255) / 256);
    for(int q0 = 0; q0 < queries; q0 += SQ) {
        const int nq = std::min(SQ, queries - q0);
        CUSEG_TRY(cudaMemcpy(dq, embeddings.data() + (size_t)q0 * CUSEG_DIM, (size_t)nq * CUSEG_DIM * sizeof(float),
                             cudaMemcpyHostToDevice), "the queries' embeddings");
        if(d.pqm) {
            pq_lut_kernel<<<(SQ * d.pqm * 256 + 255) / 256, 256>>>(d.pqbooks, dq, nq, d.pqm, dlut);
            CUSEG_LAUNCHED("PQ lookup tables");
            best_pq_kernel<<<(R + 127) / 128, 128>>>(reinterpret_cast<const uint8_t*>(d.emb8), d.repoff, R, dlut, nq, d.pqm, dbest);
        } else if(d.binary) best_bits_kernel<<<(R + 127) / 128, 128>>>(reinterpret_cast<const uint32_t*>(d.emb8), d.scale, d.repoff, R,
                                                                 dq, nq, dbest);
        else if(d.emb8) best_kernel<<<(R + 127) / 128, 128>>>(d.emb8, d.scale, d.repoff, R, dq, nq, dbest);
        else best_kernel<<<(R + 127) / 128, 128>>>(d.emb, (const float*)nullptr, d.repoff, R, dq, nq, dbest);
        CUSEG_LAUNCHED("the best cosines");
        // the k-th largest value by its key's high byte, then its low byte; then everything at or above it
        const dim3 grid(scanblocks, nq);
        CUSEG_TRY(cudaMemset(dhist, 0, (size_t)nq * 256 * sizeof(unsigned int)), "the histograms");
        hist_kernel<<<grid, 256>>>(dbest, R, nullptr, 8, dhist);
        CUSEG_LAUNCHED("the high-byte histogram");
        CUSEG_TRY(cudaMemcpy(hist.data(), dhist, (size_t)nq * 256 * sizeof(unsigned int), cudaMemcpyDeviceToHost), "the histograms");
        std::vector<unsigned int> above(nq, 0);
        for(int q = 0; q < nq; q++) {
            unsigned int seen = 0; int b = 255;
            for(; b > 0 && seen + hist[(size_t)q * 256 + b] < (unsigned int)k; b--) seen += hist[(size_t)q * 256 + b];
            hi[q] = b; above[q] = seen;
        }
        CUSEG_TRY(cudaMemcpy(dhi, hi.data(), nq * sizeof(int), cudaMemcpyHostToDevice), "the high bytes");
        CUSEG_TRY(cudaMemset(dhist, 0, (size_t)nq * 256 * sizeof(unsigned int)), "the histograms");
        hist_kernel<<<grid, 256>>>(dbest, R, dhi, 0, dhist);
        CUSEG_LAUNCHED("the low-byte histogram");
        CUSEG_TRY(cudaMemcpy(hist.data(), dhist, (size_t)nq * 256 * sizeof(unsigned int), cudaMemcpyDeviceToHost), "the histograms");
        for(int q = 0; q < nq; q++) {
            unsigned int seen = above[q]; int b = 255;
            for(; b > 0 && seen + hist[(size_t)q * 256 + b] < (unsigned int)k; b--) seen += hist[(size_t)q * 256 + b];
            thr[q] = ((unsigned int)hi[q] << 8) | (unsigned int)b;
        }
        CUSEG_TRY(cudaMemcpy(dthr, thr.data(), nq * sizeof(unsigned int), cudaMemcpyHostToDevice), "the thresholds");
        CUSEG_TRY(cudaMemset(dcount, 0, nq * sizeof(unsigned int)), "the selections' counts");
        select_kernel<<<grid, 256>>>(dbest, R, dthr, cap, dcount, dsel, dselkey);
        CUSEG_LAUNCHED("the selection");
        CUSEG_TRY(cudaMemcpy(count.data(), dcount, nq * sizeof(unsigned int), cudaMemcpyDeviceToHost), "the selections' counts");
        for(int q = 0; q < nq; q++) {
            const int n = (int)std::min<unsigned int>(count[q], (unsigned int)cap);
            sel.resize(n); keys.resize(n);
            CUSEG_TRY(cudaMemcpy(sel.data(), dsel + (size_t)q * cap, n * sizeof(int), cudaMemcpyDeviceToHost), "the selection");
            CUSEG_TRY(cudaMemcpy(keys.data(), dselkey + (size_t)q * cap, n * sizeof(unsigned short), cudaMemcpyDeviceToHost),
                      "the selection's keys");
            std::vector<int> order(n);
            std::iota(order.begin(), order.end(), 0);
            auto key = [&](int i) { return (unsigned int)keys[i]; };
            std::sort(order.begin(), order.end(), [&](int a, int b) {
                return key(a) != key(b)? key(a) > key(b): sel[a] < sel[b]; });
            auto& to = got[q0 + q];
            for(int i = 0; i < std::min(n, k); i++) to.emplace_back(key(order[i]), rep0 + sel[order[i]]);
        }
    }
    }
    // binary codes: each query's pool rescored by the stored vectors as best_kernel scores them, its keys replaced
    if(d.binary) {
        const int threads = std::max(1u, std::min(32u, std::thread::hardware_concurrency()));
        std::vector<std::thread> pool;
        for(int t = 0; t < threads; t++) pool.emplace_back([&, t]() {
            float qh[CUSEG_DIM];
            for(int q = t; q < queries; q += threads) {
                for(int i = 0; i < CUSEG_DIM; i++) qh[i] = __half2float(__float2half_rn(embeddings[(size_t)q * CUSEG_DIM + i]));
                for(auto& g: got[q]) {
                    float best = -INFINITY;
                    for(long long s = d.hostrepoff[g.second]; s < d.hostrepoff[g.second + 1]; s++) {
                        const int8_t* e = d.rerank + (size_t)s * CUSEG_DIM;
                        float acc = 0.0f;
                        for(int i = 0; i < CUSEG_DIM / 2; i++)
                            acc = fmaf((float)e[2 * i + 1], qh[2 * i + 1], fmaf((float)e[2 * i], qh[2 * i], acc));
                        best = fmaxf(best, __half2float(__float2half_rn(d.rerankscale[s] * acc)));
                    }
                    const unsigned short h = static_cast<__half_raw>(__float2half_rn(best)).x;
                    g.first = (h & 0x8000u)? (~h & 0xFFFFu): (h | 0x8000u);
                }
            }
        });
        for(auto& th: pool) th.join();
    }
    // the merge: by key, then representative, as one shard's selection orders them
    const int k = std::min<long long>(top, (long long)d.hostrepoff.size() - 1);
    for(int q = 0; q < queries; q++) {
        auto& g = got[q];
        std::sort(g.begin(), g.end(), [](const std::pair<unsigned int, int>& a, const std::pair<unsigned int, int>& b) {
            return a.first != b.first? a.first > b.first: a.second < b.second; });
        for(int i = 0; i < std::min<int>((int)g.size(), k); i++) rows[q].push_back(g[i].second);
    }
    return true;
}
