/* The learned letters on the device (culetters.cuh): the featurizer and * encoder of scripts/learned_letters.py
 * in float32, op for op. * */
#include "culetters.cuh"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cmath>
#include <new>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <cuda_runtime.h>

namespace {

#define CULET_TRY(call, what) do { const cudaError_t e_ = (call); if(e_ != cudaSuccess) { \
    *reason = std::string("the learned letters: ") + (what) + ": " + cudaGetErrorString(e_); return false; } } while(0)
#define CULET_LAUNCHED(what) CULET_TRY(cudaGetLastError(), what)

constexpr float EPS = 1e-6f;           // learned_letters._unit
constexpr float MASKED = -1e4f;        // fill for masked attention logits and maxima
constexpr float NOPARTNER = 30.0f;     // a missing neighbour's distance

__device__ __forceinline__ float gelu(float x) { return 0.5f * x * (1.0f + erff(x * 0.70710678118654752f)); }

// a tiled linear layer, optional GELU
enum { ACT_NONE = 0, ACT_GELU = 1 };
constexpr int GT = 64, GK = 16;

__global__ void linear_kernel(const float* __restrict__ A, int lda, const float* __restrict__ W, int ldw,
                              const float* __restrict__ bias, float* __restrict__ C, int ldc, long long M, int N, int K,
                              int act)
{
    __shared__ float As[GK][GT + 1], Ws[GK][GT + 1];
    const int tx = threadIdx.x % 16, ty = threadIdx.x / 16;
    const long long m0 = (long long)blockIdx.y * GT;
    const int n0 = blockIdx.x * GT;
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
            float x[4], w[4];
            #pragma unroll
            for(int i = 0; i < 4; i++) { x[i] = As[k][ty * 4 + i]; w[i] = Ws[k][tx * 4 + i]; }
            #pragma unroll
            for(int i = 0; i < 4; i++)
                #pragma unroll
                for(int j = 0; j < 4; j++) acc[i][j] = fmaf(x[i], w[j], acc[i][j]);
        }
        __syncthreads();
    }
    #pragma unroll
    for(int i = 0; i < 4; i++) {
        const long long m = m0 + ty * 4 + i;
        if(m >= M) continue;
        #pragma unroll
        for(int j = 0; j < 4; j++) {
            const int n = n0 + tx * 4 + j;
            if(n >= N) continue;
            float v = acc[i][j] + (bias? bias[n]: 0.0f);
            if(act == ACT_GELU) v = gelu(v);
            C[(size_t)m * ldc + n] = v;
        }
    }
}

// The same layer for output widths that are multiples of 96; sums in k order as linear_kernel does, so the values
// match.
constexpr int WT_M = 128, WT_N = 96, WK = 16;

__global__ void linear96_kernel(const float* __restrict__ A, int lda, const float* __restrict__ W, int ldw,
                                const float* __restrict__ bias, float* __restrict__ C, int ldc, long long M, int N, int K,
                                int act)
{
    __shared__ float As[WK][WT_M + 4], Ws[WK][WT_N + 4];
    const int tx = threadIdx.x % 16, ty = threadIdx.x / 16;
    const long long m0 = (long long)blockIdx.y * WT_M;
    const int n0 = blockIdx.x * WT_N;
    float acc[8][6] = {};
    for(int k0 = 0; k0 < K; k0 += WK) {
        for(int t = threadIdx.x; t < WT_M * WK; t += 256) {
            const int r = t / WK, k = t % WK;
            As[k][r] = (m0 + r < M && k0 + k < K)? A[(size_t)(m0 + r) * lda + k0 + k]: 0.0f;
        }
        for(int t = threadIdx.x; t < WT_N * WK; t += 256) {
            const int r = t / WK, k = t % WK;
            Ws[k][r] = (k0 + k < K)? W[(size_t)(n0 + r) * ldw + k0 + k]: 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for(int k = 0; k < WK; k++) {
            float x[8], w[6];
            #pragma unroll
            for(int i = 0; i < 8; i++) x[i] = As[k][ty * 8 + i];
            #pragma unroll
            for(int j = 0; j < 6; j++) w[j] = Ws[k][tx * 6 + j];
            #pragma unroll
            for(int i = 0; i < 8; i++)
                #pragma unroll
                for(int j = 0; j < 6; j++) acc[i][j] = fmaf(x[i], w[j], acc[i][j]);
        }
        __syncthreads();
    }
    #pragma unroll
    for(int i = 0; i < 8; i++) {
        const long long m = m0 + ty * 8 + i;
        if(m >= M) continue;
        #pragma unroll
        for(int j = 0; j < 6; j++) {
            const int n = n0 + tx * 6 + j;
            float v = acc[i][j] + (bias? bias[n]: 0.0f);
            if(act == ACT_GELU) v = gelu(v);
            C[(size_t)m * ldc + n] = v;
        }
    }
}

// geometry
struct V3 { float x, y, z; };
__device__ __forceinline__ V3 sub(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
__device__ __forceinline__ V3 add(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
__device__ __forceinline__ V3 neg(V3 a) { return {-a.x, -a.y, -a.z}; }
__device__ __forceinline__ float dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ __forceinline__ V3 cross(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
__device__ __forceinline__ V3 unit(V3 a) { const float n = sqrtf(dot(a, a)) + EPS; return {a.x / n, a.y / n, a.z / n}; }
__device__ __forceinline__ V3 at(const float* ca, long long r) { return {ca[3 * r], ca[3 * r + 1], ca[3 * r + 2]}; }

// Per residue: frame R (columns b, n, c; R[c][k] at 3c + k), angles (cos/sin of theta and tau, 0 if undefined), flags.
__global__ void frames_kernel(const float* __restrict__ ca, const long long* __restrict__ start,
                              const int* __restrict__ len, const int* __restrict__ owner, long long residues,
                              float* __restrict__ R, float* __restrict__ ang, float* __restrict__ ok)
{
    const long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(r >= residues) return;
    const int s = owner[r];
    const long long s0 = start[s];
    const int i = (int)(r - s0), n = len[s];
    const bool hasnext = i < n - 1, hasprev = i >= 1;
    const V3 x = at(ca, r);
    V3 vn = hasnext? sub(at(ca, r + 1), x): V3{0, 0, 0};
    const V3 vp = hasprev? sub(at(ca, r - 1), x): neg(vn);
    if(!hasnext) vn = neg(vp);
    const V3 b = unit(add(unit(vn), unit(vp)));
    const V3 nr = unit(cross(vn, vp));
    const V3 c = cross(b, nr);
    const float m[9] = {b.x, nr.x, c.x, b.y, nr.y, c.y, b.z, nr.z, c.z};
    for(int t = 0; t < 9; t++) R[r * 9 + t] = m[t];
    float cost = fminf(1.0f, fmaxf(-1.0f, dot(unit(vn), unit(vp))));
    const bool okt = hasnext && hasprev;
    // the dihedral (i-1, i, i+1, i+2) from bb[k] = x[k+1] - x[k]
    const bool okd = hasprev && i < n - 2;
    float ct = 0.0f, st = 0.0f;
    if(okd) {
        const V3 b0 = sub(x, at(ca, r - 1)), b1 = sub(at(ca, r + 1), x), b2 = sub(at(ca, r + 2), at(ca, r + 1));
        const V3 n1 = cross(b0, b1), n2 = cross(b1, b2);
        const V3 m1 = cross(n1, unit(b1));
        const float tau = -atan2f(dot(m1, n2), dot(n1, n2));
        ct = cosf(tau); st = sinf(tau);
    }
    ang[r * 4 + 0] = okt? cost: 0.0f;
    ang[r * 4 + 1] = okt? sqrtf(1.0f - cost * cost): 0.0f;
    ang[r * 4 + 2] = ct;
    ang[r * 4 + 3] = st;
    ok[r * 2 + 0] = okt? 1.0f: 0.0f;
    ok[r * 2 + 1] = okd? 1.0f: 0.0f;
}

// Local features: angles and flags of residues i-2..i+2 (tau only up to i+1), zero outside the structure.
__global__ void local_kernel(const long long* __restrict__ start, const int* __restrict__ len,
                             const int* __restrict__ owner, long long residues, const float* __restrict__ ang,
                             const float* __restrict__ ok, float* __restrict__ out)
{
    const long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(r >= residues) return;
    const int s = owner[r];
    const int i = (int)(r - start[s]), n = len[s];
    float* o = out + r * CULET_LOCAL;
    int c = 0;
    for(int d = -2; d <= 2; d++) {
        const bool in = i + d >= 0 && i + d < n;
        const long long q = r + d;
        o[c++] = in? ang[q * 4 + 0]: 0.0f; o[c++] = in? ang[q * 4 + 1]: 0.0f; o[c++] = in? ok[q * 2 + 0]: 0.0f;
        if(d <= 1) { o[c++] = in? ang[q * 4 + 2]: 0.0f; o[c++] = in? ang[q * 4 + 3]: 0.0f; o[c++] = in? ok[q * 2 + 1]: 0.0f; }
    }
}

// The kmax nearest residues at least MINSEP apart (ties: lower index first), their 41 features and the mask; the
// remaining slots up to K are missing neighbours.
__global__ void neighbours_kernel(const float* __restrict__ ca, const long long* __restrict__ start,
                                  const int* __restrict__ len, const int* __restrict__ owner, long long residues, int kmax,
                                  const float* __restrict__ R, const float* __restrict__ ang, float* __restrict__ nb,
                                  unsigned char* __restrict__ nbm, int* __restrict__ nbj)
{
    const long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(r >= residues) return;
    const int s = owner[r];
    const long long s0 = start[s];
    const int i = (int)(r - s0), n = len[s];
    const V3 x = at(ca, r);
    float bd[CULET_K];
    int bj[CULET_K];
    int found = 0;
    for(int j = 0; j < n; j++) {
        if(abs(j - i) < CULET_MINSEP) continue;
        const V3 d = sub(at(ca, s0 + j), x);
        const float dist = sqrtf(dot(d, d));
        if(found == CULET_K && dist >= bd[CULET_K - 1]) continue;
        int p = found < CULET_K? found++: CULET_K - 1;
        while(p > 0 && bd[p - 1] > dist) { bd[p] = bd[p - 1]; bj[p] = bj[p - 1]; p--; }
        bd[p] = dist; bj[p] = j;
    }
    const float* Ri = R + r * 9;
    found = min(found, kmax);
    for(int k = 0; k < CULET_K; k++) {
        float* o = nb + (r * CULET_K + k) * CULET_NB;
        if(k >= found) {
            for(int t = 0; t < CULET_NB; t++) o[t] = 0.0f;
            nbm[r * CULET_K + k] = 0;
            if(nbj) nbj[r * CULET_K + k] = -1;
            continue;
        }
        nbm[r * CULET_K + k] = 1;
        const int j = bj[k];
        const long long q = s0 + j;
        if(nbj) nbj[r * CULET_K + k] = (int)q;
        const float dist = bd[k];
        int c = 0;
        for(int t = 0; t < 12; t++) { const float u = (dist - (3.0f + 17.0f * t / 11.0f)) / 1.5f; o[c++] = expf(-u * u); }
        const V3 d = sub(at(ca, q), x);
        // R^T (x_j - x_i) / dist
        for(int kk = 0; kk < 3; kk++) o[c++] = (Ri[kk] * d.x + Ri[3 + kk] * d.y + Ri[6 + kk] * d.z) / (dist + EPS);
        const float sep = (float)(j - i), sg = sep > 0? 1.0f: (sep < 0? -1.0f: 0.0f), as = fabsf(sep);
        o[c++] = sg * log1pf(as) / 6.0f;
        // torch.bucketize(|sep|, (5, 9, 17, 33, 65)): the first boundary >= |sep|
        const int bucket = as <= 5? 0: as <= 9? 1: as <= 17? 2: as <= 33? 3: as <= 65? 4: 5;
        const int hot = bucket + (sg > 0? 6: 0);
        for(int t = 0; t < 12; t++) o[c++] = t == hot? 1.0f: 0.0f;
        const float* Rj = R + q * 9;
        for(int a = 0; a < 3; a++)
            for(int b = 0; b < 3; b++)
                o[c++] = Ri[a] * Rj[b] + Ri[3 + a] * Rj[3 + b] + Ri[6 + a] * Rj[6 + b];
        for(int t = 0; t < 4; t++) o[c++] = ang[q * 4 + t];
    }
}

// The neighbour layers, attention and pooling fused for hidden width 96, a tile in shared memory between layers.
constexpr int FM = 64, FH = 96, FS = FH + 1;

// ADD: rows[i] >= 0 adds row rows[i] of add [.][FH] to tile row i's output before the activation.
template<int K, int ACT, bool ADD = false>
__device__ __forceinline__ void fused_layer(float (*X)[FS], float (*Ws)[FH + 4], const float* __restrict__ W,
                                            const float* __restrict__ bias, const float* __restrict__ add = nullptr,
                                            const int* rows = nullptr)
{
    const int tx = threadIdx.x % 16, ty = threadIdx.x / 16;
    float acc[8][6] = {};
    for(int k0 = 0; k0 < K; k0 += WK) {
        for(int t = threadIdx.x; t < FH * WK; t += 128) {
            const int r = t / WK, k = t % WK;
            Ws[k][r] = (k0 + k < K)? W[(size_t)r * K + k0 + k]: 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for(int k = 0; k < WK; k++) {
            float x[8], w[6];
            #pragma unroll
            for(int i = 0; i < 8; i++) x[i] = (k0 + k < K)? X[ty * 8 + i][k0 + k]: 0.0f;
            #pragma unroll
            for(int j = 0; j < 6; j++) w[j] = Ws[k][tx * 6 + j];
            #pragma unroll
            for(int i = 0; i < 8; i++)
                #pragma unroll
                for(int j = 0; j < 6; j++) acc[i][j] = fmaf(x[i], w[j], acc[i][j]);
        }
        __syncthreads();
    }
    #pragma unroll
    for(int i = 0; i < 8; i++)
        #pragma unroll
        for(int j = 0; j < 6; j++) {
            float v = acc[i][j] + bias[tx * 6 + j];
            if(ADD && rows[ty * 8 + i] >= 0) v += add[(size_t)rows[ty * 8 + i] * FH + tx * 6 + j];
            if(ACT == ACT_GELU) v = gelu(v);
            X[ty * 8 + i][tx * 6 + j] = v;
        }
    __syncthreads();
}

constexpr int FR = FM / CULET_K;  // residues per tile

// The tile's neighbour embeddings X pooled as pool_kernel pools them: attention logits by (Wa, ba), the masked softmax
// sum and maximum, written with the residues' rows of `local` as [local, pooled, max].
__device__ __forceinline__ void pool_tile(float (*X)[FS], float* lg, float (*w)[CULET_K], bool* any, long long residues,
                                          const float* __restrict__ Wa, const float* __restrict__ ba,
                                          const unsigned char* __restrict__ nbm, const float* __restrict__ local,
                                          float* __restrict__ out)
{
    if(threadIdx.x < FM) {
        float acc = 0.0f;
        for(int k = 0; k < FH; k++) acc = fmaf(X[threadIdx.x][k], Wa[k], acc);
        lg[threadIdx.x] = acc + ba[0];
    }
    __syncthreads();
    // as pool_kernel, for residue j of the tile
    const long long r0 = (long long)blockIdx.x * FR;
    if(threadIdx.x < FR && r0 + threadIdx.x < residues) {
        const int j = threadIdx.x;
        const long long r = r0 + j;
        float mx = -INFINITY;
        any[j] = false;
        for(int k = 0; k < CULET_K; k++) {
            const float v = nbm[r * CULET_K + k]? lg[j * CULET_K + k]: MASKED;
            w[j][k] = v; mx = fmaxf(mx, v); any[j] |= nbm[r * CULET_K + k] != 0;
        }
        float sum = 0.0f;
        for(int k = 0; k < CULET_K; k++) { w[j][k] = expf(w[j][k] - mx); sum += w[j][k]; }
        for(int k = 0; k < CULET_K; k++) w[j][k] = w[j][k] / sum * (nbm[r * CULET_K + k]? 1.0f: 0.0f);
    }
    __syncthreads();
    for(int t = threadIdx.x; t < FR * FH; t += 128) {
        const int j = t / FH, f = t % FH;
        const long long r = r0 + j;
        if(r >= residues) continue;
        float sum = 0.0f, mx = MASKED;
        for(int k = 0; k < CULET_K; k++) {
            const float v = X[j * CULET_K + k][f];
            sum += w[j][k] * v;
            mx = fmaxf(mx, nbm[r * CULET_K + k]? v: MASKED);
        }
        out[r * 3 * FH + f] = local[r * FH + f];
        out[r * 3 * FH + FH + f] = sum;
        out[r * 3 * FH + 2 * FH + f] = any[j]? mx: 0.0f;
    }
}

// eout (optional): the neighbour embeddings, the second spatial layer's input.
__global__ void __launch_bounds__(128) neighbour_layers_kernel(
    const float* __restrict__ nb, long long residues, const float* __restrict__ W0, const float* __restrict__ b0,
    const float* __restrict__ W1, const float* __restrict__ b1, const float* __restrict__ W2,
    const float* __restrict__ b2, const float* __restrict__ Wa, const float* __restrict__ ba,
    const unsigned char* __restrict__ nbm, const float* __restrict__ local, float* __restrict__ out,
    float* __restrict__ eout)
{
    __shared__ float X[FM][FS];
    __shared__ float Ws[WK][FH + 4];
    __shared__ float lg[FM], w[FR][CULET_K];
    __shared__ bool any[FR];
    const long long M = residues * CULET_K;
    const long long m0 = (long long)blockIdx.x * FM;
    for(int t = threadIdx.x; t < FM * CULET_NB; t += 128) {
        const int r = t / CULET_NB, k = t % CULET_NB;
        X[r][k] = (m0 + r < M)? nb[(size_t)(m0 + r) * CULET_NB + k]: 0.0f;
    }
    __syncthreads();
    fused_layer<CULET_NB, ACT_GELU>(X, Ws, W0, b0);
    fused_layer<FH, ACT_GELU>(X, Ws, W1, b1);
    fused_layer<FH, ACT_NONE>(X, Ws, W2, b2);
    if(eout)
        for(int t = threadIdx.x; t < FM * FH; t += 128) {
            const int r = t / FH, k = t % FH;
            if(m0 + r < M) eout[(size_t)(m0 + r) * FH + k] = X[r][k];
        }
    pool_tile(X, lg, w, any, residues, Wa, ba, nbm, local, out);
}

// The second spatial layer at hidden width 96
__global__ void __launch_bounds__(128) spatial2_layers_kernel(
    const float* __restrict__ e, const float* __restrict__ P, const int* __restrict__ nbj, long long residues,
    const float* __restrict__ W0, const float* __restrict__ b0, const float* __restrict__ W1,
    const float* __restrict__ b1, const float* __restrict__ Wa, const float* __restrict__ ba,
    const unsigned char* __restrict__ nbm, const float* __restrict__ z, float* __restrict__ out)
{
    __shared__ float X[FM][FS];
    __shared__ float Ws[WK][FH + 4];
    __shared__ float lg[FM], w[FR][CULET_K];
    __shared__ bool any[FR];
    __shared__ int rows[FM];
    const long long M = residues * CULET_K;
    const long long m0 = (long long)blockIdx.x * FM;
    for(int t = threadIdx.x; t < FM * FH; t += 128) {
        const int r = t / FH, k = t % FH;
        X[r][k] = (m0 + r < M)? e[(size_t)(m0 + r) * FH + k]: 0.0f;
    }
    if(threadIdx.x < FM) rows[threadIdx.x] = (m0 + threadIdx.x < M)? nbj[m0 + threadIdx.x]: -1;
    __syncthreads();
    fused_layer<FH, ACT_GELU, true>(X, Ws, W0, b0, P, rows);
    fused_layer<FH, ACT_NONE>(X, Ws, W1, b1);
    pool_tile(X, lg, w, any, residues, Wa, ba, nbm, z, out);
}

// x[m][f] = act(x[m][f] + P[nbj[m]][f]) for m < rows (nothing added where nbj[m] < 0): the unfused path's message.
__global__ void gather_add_kernel(float* __restrict__ x, const float* __restrict__ P, const int* __restrict__ nbj,
                                  long long rows, int h, int act)
{
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(t >= rows * h) return;
    const long long m = t / h;
    const int f = (int)(t % h);
    float v = x[t];
    if(nbj[m] >= 0) v += P[(size_t)nbj[m] * h + f];
    if(act == ACT_GELU) v = gelu(v);
    x[t] = v;
}

// z += d (the second spatial layer's residual).
__global__ void add_kernel(float* __restrict__ z, const float* __restrict__ d, long long count)
{
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(t < count) z[t] += d[t];
}

// Attention pooling: masked softmax-weighted sum and masked max of neighbour embeddings, with the local one: [3h].
__global__ void pool_kernel(const float* __restrict__ e, const float* __restrict__ logit,
                            const unsigned char* __restrict__ nbm, const float* __restrict__ local, int h,
                            long long residues, float* __restrict__ out)
{
    const long long r = blockIdx.x;
    if(r >= residues) return;
    __shared__ float w[CULET_K];
    __shared__ bool any;
    if(threadIdx.x == 0) {
        float mx = -INFINITY;
        any = false;
        for(int k = 0; k < CULET_K; k++) {
            const float v = nbm[r * CULET_K + k]? logit[r * CULET_K + k]: MASKED;
            w[k] = v; mx = fmaxf(mx, v); any |= nbm[r * CULET_K + k] != 0;
        }
        float sum = 0.0f;
        for(int k = 0; k < CULET_K; k++) { w[k] = expf(w[k] - mx); sum += w[k]; }
        for(int k = 0; k < CULET_K; k++) w[k] = w[k] / sum * (nbm[r * CULET_K + k]? 1.0f: 0.0f);
    }
    __syncthreads();
    for(int f = threadIdx.x; f < h; f += blockDim.x) {
        float sum = 0.0f, mx = MASKED;
        for(int k = 0; k < CULET_K; k++) {
            const float v = e[(r * CULET_K + k) * h + f];
            sum += w[k] * v;
            mx = fmaxf(mx, nbm[r * CULET_K + k]? v: MASKED);
        }
        out[r * 3 * h + f] = local[r * h + f];
        out[r * 3 * h + h + f] = sum;
        out[r * 3 * h + 2 * h + f] = any? mx: 0.0f;
    }
}

// Each residue's letter: the first maximum of its logits.
__global__ void argmax_kernel(const float* __restrict__ logits, int size, long long residues, unsigned char* __restrict__ out)
{
    const long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(r >= residues) return;
    int best = 0;
    for(int t = 1; t < size; t++) if(logits[r * size + t] > logits[r * size + best]) best = t;
    out[r] = (unsigned char)best;
}

// the vector head's pooling
constexpr int POOL_CHUNK = 256;   // residues whose weights a block holds at once
constexpr int POOL_HEADS = 8;     // the most heads (a warp each)
constexpr int POOL_THREADS = 256, POOL_PER = 16;   // the pooled features a thread sums: heads x width <= 4096

// One block a set: per head the softmax over the set's residues (first[k] ..
__global__ void __launch_bounds__(POOL_THREADS) set_pool_kernel(
    const float* __restrict__ e, const float* __restrict__ a, int W, int H, const long long* __restrict__ first,
    const long long* __restrict__ last, float* __restrict__ pooled)
{
    __shared__ float top[POOL_HEADS], den[POOL_HEADS];
    __shared__ float w[POOL_CHUNK][POOL_HEADS];
    const long long k = blockIdx.x, r0 = first[k], r1 = last[k];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    // warp h: head h's maximum logit and the sum of its exponentials
    if(warp < H) {
        float mx = -INFINITY;
        for(long long r = r0 + lane; r < r1; r += 32) mx = fmaxf(mx, a[r * H + warp]);
        for(int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        float sum = 0.0f;
        for(long long r = r0 + lane; r < r1; r += 32) sum += expf(a[r * H + warp] - mx);
        for(int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        if(lane == 0) { top[warp] = mx; den[warp] = sum; }
    }
    __syncthreads();
    const int F = H * W;
    float acc[POOL_PER];
    #pragma unroll
    for(int i = 0; i < POOL_PER; i++) acc[i] = 0.0f;
    for(long long c0 = r0; c0 < r1; c0 += POOL_CHUNK) {
        const int n = (int)min((long long)POOL_CHUNK, r1 - c0);
        for(int t = threadIdx.x; t < n * H; t += POOL_THREADS) {
            const int r = t / H, h = t % H;
            w[r][h] = expf(a[(c0 + r) * H + h] - top[h]);
        }
        __syncthreads();
        #pragma unroll
        for(int i = 0; i < POOL_PER; i++) {
            const int j = threadIdx.x + i * POOL_THREADS;
            if(j >= F) break;
            const int h = j / W, f = j % W;
            float s = acc[i];
            for(int r = 0; r < n; r++) s = fmaf(w[r][h], e[(c0 + r) * W + f], s);
            acc[i] = s;
        }
        __syncthreads();
    }
    #pragma unroll
    for(int i = 0; i < POOL_PER; i++) {
        const int j = threadIdx.x + i * POOL_THREADS;
        if(j >= F) break;
        pooled[k * F + j] = acc[i] / den[j / W];
    }
}

// Each row of x [rows][d] divided by max(its norm, 1e-12), a warp a row (torch.nn.functional.normalize).
__global__ void normalize_kernel(float* __restrict__ x, int d, long long rows)
{
    const long long k = ((long long)blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32;
    if(k >= rows) return;
    float s = 0.0f;
    for(int i = lane; i < d; i += 32) s = fmaf(x[k * d + i], x[k * d + i], s);
    for(int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    const float norm = fmaxf(sqrtf(s), 1e-12f);
    for(int i = lane; i < d; i += 32) x[k * d + i] /= norm;
}

// A layer on the device: weight [out][in], bias [out] (none: null).
struct DevLinear { float* w = nullptr; float* b = nullptr; int out = 0, in = 0; };

// C [M][W.out] = act(A W^T + b), A's rows lda apart: linear96_kernel at output widths that are multiples of 96,
// linear_kernel otherwise.
bool RunLinear(const float* A, int lda, const DevLinear& W, float* C, long long M, int act, std::string* reason)
{
    if(M <= 0) return true;
    if(W.out % WT_N == 0) {
        const dim3 grid(W.out / WT_N, (unsigned)((M + WT_M - 1) / WT_M));
        linear96_kernel<<<grid, 256>>>(A, lda, W.w, W.in, W.b, C, W.out, M, W.out, W.in, act);
    } else {
        const dim3 grid((W.out + GT - 1) / GT, (unsigned)((M + GT - 1) / GT));
        linear_kernel<<<grid, 256>>>(A, lda, W.w, W.in, W.b, C, W.out, M, W.out, W.in, act);
    }
    CULET_LAUNCHED("a linear layer");
    return true;
}

template<typename T>
bool Alloc(T** p, size_t count, std::string* reason, const char* what)
{
    CULET_TRY(cudaMalloc(p, std::max<size_t>(count, 1) * sizeof(T)), what);
    return true;
}

// One layer of an export_native file: its (out, in), weight and bias, the shape checked.
bool ReadLayer(std::ifstream& in, const std::string& path, int out, int inputs, LetterWeights::Linear& layer, int index,
               std::string* reason)
{
    int dims[2];
    in.read(reinterpret_cast<char*>(dims), sizeof dims);
    if(!in || dims[0] != out || dims[1] != inputs) {
        *reason = path + ": layer " + std::to_string(index) + " is not " + std::to_string(out) + " x " + std::to_string(inputs);
        return false;
    }
    layer.out = out; layer.in = inputs;
    layer.w.resize((size_t)out * inputs);
    layer.b.resize(out);
    in.read(reinterpret_cast<char*>(layer.w.data()), layer.w.size() * sizeof(float));
    in.read(reinterpret_cast<char*>(layer.b.data()), layer.b.size() * sizeof(float));
    if(!in) { *reason = path + " is truncated"; return false; }
    return true;
}
}// namespace

bool LetterWeights::Read(const std::string& path, std::string* reason)
{
    std::ifstream in(path, std::ios::binary);
    if(!in) { *reason = "cannot read " + path; return false; }
    char magic[4];
    in.read(magic, 4);
    // NLL1
    const bool v2 = in && std::memcmp(magic, "NLL2", 4) == 0, v3 = in && std::memcmp(magic, "NLL3", 4) == 0;
    const bool v4 = in && std::memcmp(magic, "NLL4", 4) == 0;
    if(!in || (!v2 && !v3 && !v4 && std::memcmp(magic, "NLL1", 4) != 0)) { *reason = path + " is not a learned-letters weights file"; return false; }
    *this = LetterWeights();
    int F = 2;
    if(v3 || v4) {
        int fields[6] = {};
        in.read(reinterpret_cast<char*>(fields), (v4? 6: 5) * sizeof(int));
        hidden = fields[0]; F = fields[1]; neighbours = fields[3]; letterdim = fields[4];
        if(in && fields[2] != 0) { *reason = path + ": the engine reads independent factors only"; return false; }
        if(in && v4 && fields[5] != 1) { *reason = path + ": the engine reads the second spatial layer only"; return false; }
        spatial2 = v4;
        if(!in || F < 1 || F > 26 || letterdim < 0) { *reason = path + ": bad factors or letter dimension"; return false; }
        sizes.resize(F);
        in.read(reinterpret_cast<char*>(sizes.data()), F * sizeof(int));
    } else {
        int fields[3];
        in.read(reinterpret_cast<char*>(fields), sizeof fields);
        hidden = fields[0]; sizes = {fields[1], fields[2]};
        if(v2) in.read(reinterpret_cast<char*>(&neighbours), sizeof neighbours);
    }
    if(!in || neighbours < 0 || neighbours > CULET_K) { *reason = path + ": neighbours not in 0.." + std::to_string(CULET_K); return false; }
    if(hidden < 1) { *reason = path + ": bad hidden width"; return false; }
    // a letter and the X in a byte
    for(int s: sizes) if(s < 1 || s > 255) { *reason = path + ": a factor of " + std::to_string(s) + " letters, not 1..255"; return false; }
    const int h = hidden;
    Linear* layers[] = {&local0, &local2, &nb0, &nb2, &nb4, &att, &mix0, &mix2};
    const int shape[][2] = {{h, CULET_LOCAL}, {h, h}, {h, CULET_NB}, {h, h}, {h, h}, {1, h}, {2 * h, 3 * h}, {h, 2 * h}};
    for(int l = 0; l < 8; l++) if(!ReadLayer(in, path, shape[l][0], shape[l][1], *layers[l], l, reason)) return false;
    int at = 8;
    if(spatial2) {
        Linear* second[] = {&s2nb0, &s2nb2, &s2att, &s2mix0, &s2mix2};
        const int shape2[][2] = {{h, 2 * h}, {h, h}, {1, h}, {2 * h, 3 * h}, {h, 2 * h}};
        for(int l = 0; l < 5; l++) if(!ReadLayer(in, path, shape2[l][0], shape2[l][1], *second[l], at++, reason)) return false;
    }
    head.resize(F);
    for(int f = 0; f < F; f++) if(!ReadLayer(in, path, sizes[f], h, head[f], at + f, reason)) return false;
    if(letterdim) {
        letters.resize(F);
        for(int f = 0; f < F; f++) {
            letters[f].resize((size_t)sizes[f] * letterdim);
            in.read(reinterpret_cast<char*>(letters[f].data()), letters[f].size() * sizeof(float));
        }
        in.read(reinterpret_cast<char*>(&scanscale), sizeof scanscale);
        in.read(reinterpret_cast<char*>(&scanbias), sizeof scanbias);
        if(!in) { *reason = path + " is truncated"; return false; }
    }
    return true;
}

bool VectorHeadWeights::Read(const std::string& path, std::string* reason)
{
    std::ifstream in(path, std::ios::binary);
    if(!in) { *reason = "cannot read " + path; return false; }
    char magic[4];
    in.read(magic, 4);
    if(!in || std::memcmp(magic, "NVH1", 4) != 0) { *reason = path + " is not a vector head file"; return false; }
    *this = VectorHeadWeights();
    int fields[4];
    in.read(reinterpret_cast<char*>(fields), sizeof fields);
    hidden = fields[0]; width = fields[1]; heads = fields[2]; out = fields[3];
    if(!in || hidden < 1 || width < 1 || out < 1 || heads < 1 || heads > POOL_HEADS || heads * width > POOL_THREADS * POOL_PER) {
        *reason = path + ": bad widths (heads 1.." + std::to_string(POOL_HEADS) + ", heads x width <= " +
                  std::to_string(POOL_THREADS * POOL_PER) + ")";
        return false;
    }
    return ReadLayer(in, path, width, hidden, pre0, 0, reason) && ReadLayer(in, path, width, width, pre2, 1, reason) &&
           ReadLayer(in, path, heads, width, att, 2, reason) && ReadLayer(in, path, out, heads * width, proj, 3, reason);
}

struct LetterEncoder::Impl {
    int h = 0, neighbours = CULET_K;
    std::vector<int> sizes;
    // the eight layers, then the heads
    using Dev = DevLinear;
    std::vector<Dev> layers;
    // the second spatial layer (none without it): nb2.0's halves over the neighbour embeddings (with its bias) and over
    // the neighbours' states (no bias), nb2.2, att2, mix2.0, mix2.2
    std::vector<Dev> second;
    // the vector head (none until LoadHead): pre.0, pre.2, att, proj
    std::vector<Dev> head;
    int width = 0, heads = 0, out = 0;
    ~Impl() {
        for(Dev& d: layers) { cudaFree(d.w); cudaFree(d.b); }
        for(Dev& d: second) { cudaFree(d.w); cudaFree(d.b); }
        for(Dev& d: head) { cudaFree(d.w); cudaFree(d.b); }
    }
};

LetterEncoder::LetterEncoder(): impl_(new Impl) {}
LetterEncoder::~LetterEncoder() { delete impl_; }

int LetterEncoder::VectorSize() const { return impl_->out; }

bool LetterEncoder::Load(const LetterWeights& w, std::string* reason)
{
    std::vector<const LetterWeights::Linear*> src = {&w.local0, &w.local2, &w.nb0, &w.nb2, &w.nb4, &w.att, &w.mix0, &w.mix2};
    for(const LetterWeights::Linear& head: w.head) src.push_back(&head);
    impl_->h = w.hidden;
    impl_->neighbours = w.neighbours;
    impl_->sizes = sizes_ = w.sizes;
    impl_->layers.assign(src.size(), Impl::Dev());
    for(size_t l = 0; l < src.size(); l++) {
        Impl::Dev& d = impl_->layers[l];
        d.out = src[l]->out; d.in = src[l]->in;
        if(!Alloc(&d.w, src[l]->w.size(), reason, "the weights") || !Alloc(&d.b, src[l]->b.size(), reason, "the biases"))
            return false;
        CULET_TRY(cudaMemcpy(d.w, src[l]->w.data(), src[l]->w.size() * sizeof(float), cudaMemcpyHostToDevice), "the weights");
        CULET_TRY(cudaMemcpy(d.b, src[l]->b.data(), src[l]->b.size() * sizeof(float), cudaMemcpyHostToDevice), "the biases");
    }
    impl_->second.clear();
    if(w.spatial2) {
        const int h = w.hidden;
        // nb2.0 [h][2h] split by its input: columns 0..h-1 read the neighbour embedding, h..2h-1 the neighbour's state
        LetterWeights::Linear half[2];
        for(int part = 0; part < 2; part++) {
            half[part].out = h; half[part].in = h;
            half[part].w.resize((size_t)h * h);
            for(int o = 0; o < h; o++)
                std::copy_n(w.s2nb0.w.begin() + (size_t)o * 2 * h + part * h, h, half[part].w.begin() + (size_t)o * h);
        }
        half[0].b = w.s2nb0.b;
        const LetterWeights::Linear* src2[] = {&half[0], &half[1], &w.s2nb2, &w.s2att, &w.s2mix0, &w.s2mix2};
        impl_->second.assign(6, Impl::Dev());
        for(int l = 0; l < 6; l++) {
            Impl::Dev& d = impl_->second[l];
            d.out = src2[l]->out; d.in = src2[l]->in;
            if(!Alloc(&d.w, src2[l]->w.size(), reason, "the weights")) return false;
            CULET_TRY(cudaMemcpy(d.w, src2[l]->w.data(), src2[l]->w.size() * sizeof(float), cudaMemcpyHostToDevice), "the weights");
            if(src2[l]->b.empty()) continue;
            if(!Alloc(&d.b, src2[l]->b.size(), reason, "the biases")) return false;
            CULET_TRY(cudaMemcpy(d.b, src2[l]->b.data(), src2[l]->b.size() * sizeof(float), cudaMemcpyHostToDevice), "the biases");
        }
    }
    return true;
}

bool LetterEncoder::LoadHead(const VectorHeadWeights& w, std::string* reason)
{
    if(w.hidden != impl_->h) {
        *reason = "the vector head reads states of width " + std::to_string(w.hidden) + ", the encoder's are " +
                  std::to_string(impl_->h);
        return false;
    }
    for(Impl::Dev& d: impl_->head) { cudaFree(d.w); cudaFree(d.b); }
    const LetterWeights::Linear* src[] = {&w.pre0, &w.pre2, &w.att, &w.proj};
    impl_->head.assign(4, Impl::Dev());
    for(int l = 0; l < 4; l++) {
        Impl::Dev& d = impl_->head[l];
        d.out = src[l]->out; d.in = src[l]->in;
        if(!Alloc(&d.w, src[l]->w.size(), reason, "the vector head") || !Alloc(&d.b, src[l]->b.size(), reason, "the vector head"))
            return false;
        CULET_TRY(cudaMemcpy(d.w, src[l]->w.data(), src[l]->w.size() * sizeof(float), cudaMemcpyHostToDevice), "the vector head");
        CULET_TRY(cudaMemcpy(d.b, src[l]->b.data(), src[l]->b.size() * sizeof(float), cudaMemcpyHostToDevice), "the vector head");
    }
    impl_->width = w.width; impl_->heads = w.heads; impl_->out = w.out;
    return true;
}

bool LetterEncoder::Trunk(const float* ca, const std::vector<long long>& offsets, long long residues, std::string* reason,
                          const std::function<bool(size_t, size_t, const float*, long long)>& consume)
{
    const int h = impl_->h;
    const size_t structures = offsets.size() - 1;
    // parts of whole structures, at most `residues` residues each (a longer structure is a part alone)
    size_t s0 = 0;
    struct Buffers {
        float *ca = nullptr, *R = nullptr, *ang = nullptr, *ok = nullptr, *local = nullptr, *lh = nullptr, *lt = nullptr,
              *nb = nullptr, *e1 = nullptr, *e2 = nullptr, *logit = nullptr, *mix = nullptr, *m1 = nullptr, *z = nullptr,
              *P = nullptr;
        long long* start = nullptr; int* len = nullptr; int* owner = nullptr; unsigned char* nbm = nullptr;
        int* nbj = nullptr;   // the neighbours' residues (the second spatial layer)
        ~Buffers() {
            for(void* p: {(void*)ca, (void*)R, (void*)ang, (void*)ok, (void*)local, (void*)lh, (void*)lt, (void*)nb,
                          (void*)e1, (void*)e2, (void*)logit, (void*)mix, (void*)m1, (void*)z, (void*)start,
                          (void*)len, (void*)owner, (void*)nbm, (void*)P, (void*)nbj}) cudaFree(p);
        }
    } d;
    const bool spatial2 = !impl_->second.empty();
    long long cap = 0;
    // CULETTERS_TIMING=1: print each stage's device time (synchronises)
    const bool timing = getenv("CULETTERS_TIMING") != nullptr;
    const bool layerwise = getenv("CULETTERS_LAYERWISE") != nullptr;
    double stage[7] = {};
    auto lap = [&](int k, std::chrono::steady_clock::time_point& t) {
        if(!timing) return;
        cudaDeviceSynchronize();
        const auto now = std::chrono::steady_clock::now();
        stage[k] += std::chrono::duration<double>(now - t).count();
        t = now;
    };
    while(s0 < structures) {
        auto t = std::chrono::steady_clock::now();
        size_t s1 = s0 + 1;
        while(s1 < structures && offsets[s1 + 1] - offsets[s0] <= residues) s1++;
        const long long n = offsets[s1] - offsets[s0];
        const int ns = (int)(s1 - s0);
        if(n > cap) {
            d.~Buffers();
            new (&d) Buffers();
            cap = std::max(n, residues);
            const size_t rk = (size_t)cap * CULET_K;
            if(!Alloc(&d.ca, cap * 3, reason, "Cα") || !Alloc(&d.R, cap * 9, reason, "frames") ||
               !Alloc(&d.ang, cap * 4, reason, "angles") || !Alloc(&d.ok, cap * 2, reason, "flags") ||
               !Alloc(&d.local, cap * CULET_LOCAL, reason, "local features") || !Alloc(&d.lh, cap * h, reason, "local") ||
               !Alloc(&d.lt, cap * h, reason, "local") || !Alloc(&d.nb, rk * CULET_NB, reason, "neighbour features") ||
               !Alloc(&d.e1, rk * h, reason, "neighbours") || !Alloc(&d.e2, rk * h, reason, "neighbours") ||
               !Alloc(&d.logit, rk, reason, "attention") || !Alloc(&d.mix, cap * 3 * h, reason, "mix") ||
               !Alloc(&d.m1, cap * 2 * h, reason, "mix") || !Alloc(&d.z, cap * h, reason, "mix") ||
               !Alloc(&d.start, structures + 1, reason, "starts") || !Alloc(&d.len, structures + 1, reason, "lengths") ||
               !Alloc(&d.owner, cap, reason, "owners") || !Alloc(&d.nbm, rk, reason, "neighbour mask") ||
               (spatial2 && (!Alloc(&d.P, cap * h, reason, "neighbour states") ||
                             !Alloc(&d.nbj, rk, reason, "neighbour residues"))))
                return false;
        }
        std::vector<long long> start(ns);
        std::vector<int> len(ns), owner(n);
        for(int s = 0; s < ns; s++) {
            start[s] = offsets[s0 + s] - offsets[s0];
            len[s] = (int)(offsets[s0 + s + 1] - offsets[s0 + s]);
            for(int i = 0; i < len[s]; i++) owner[start[s] + i] = s;
        }
        CULET_TRY(cudaMemcpy(d.ca, ca + offsets[s0] * 3, n * 3 * sizeof(float), cudaMemcpyHostToDevice), "Cα");
        CULET_TRY(cudaMemcpy(d.start, start.data(), ns * sizeof(long long), cudaMemcpyHostToDevice), "starts");
        CULET_TRY(cudaMemcpy(d.len, len.data(), ns * sizeof(int), cudaMemcpyHostToDevice), "lengths");
        CULET_TRY(cudaMemcpy(d.owner, owner.data(), n * sizeof(int), cudaMemcpyHostToDevice), "owners");
        lap(0, t);
        const int T = 128;
        const unsigned blocks = (unsigned)((n + T - 1) / T);
        frames_kernel<<<blocks, T>>>(d.ca, d.start, d.len, d.owner, n, d.R, d.ang, d.ok);
        CULET_LAUNCHED("frames");
        local_kernel<<<blocks, T>>>(d.start, d.len, d.owner, n, d.ang, d.ok, d.local);
        CULET_LAUNCHED("local features");
        lap(1, t);
        neighbours_kernel<<<blocks, T>>>(d.ca, d.start, d.len, d.owner, n, impl_->neighbours, d.R, d.ang, d.nb, d.nbm,
                                         d.nbj);
        CULET_LAUNCHED("neighbours");
        lap(2, t);
        const bool fused = h == FH && !layerwise;
        const Impl::Dev* L = impl_->layers.data();
        auto linear = [&](const float* A, int lda, const Impl::Dev& W, float* C, long long M, int act) -> bool {
            return RunLinear(A, lda, W, C, M, act, reason);
        };
        const long long nk = n * CULET_K;
        // local and neighbour layers; fused at h = 96 unless CULETTERS_LAYERWISE=1
        if(!linear(d.local, CULET_LOCAL, L[0], d.lt, n, ACT_GELU) || !linear(d.lt, h, L[1], d.lh, n, ACT_NONE))
            return false;
        if(fused) {
            neighbour_layers_kernel<<<(unsigned)((n + FR - 1) / FR), 128>>>(d.nb, n, L[2].w, L[2].b, L[3].w,
                L[3].b, L[4].w, L[4].b, L[5].w, L[5].b, d.nbm, d.lh, d.mix, spatial2? d.e1: nullptr);
            CULET_LAUNCHED("the neighbours' layers");
            lap(3, t);
        } else {
            if(!linear(d.nb, CULET_NB, L[2], d.e1, nk, ACT_GELU) || !linear(d.e1, h, L[3], d.e2, nk, ACT_GELU) ||
               !linear(d.e2, h, L[4], d.e1, nk, ACT_NONE) || !linear(d.e1, h, L[5], d.logit, nk, ACT_NONE))
                return false;
            lap(3, t);
            pool_kernel<<<(unsigned)n, 128>>>(d.e1, d.logit, d.nbm, d.lh, h, n, d.mix);
            CULET_LAUNCHED("pooling");
        }
        lap(4, t);
        // mix: 3h -> 2h (GELU) -> h
        if(!linear(d.mix, 3 * h, L[6], d.m1, n, ACT_GELU) || !linear(d.m1, 2 * h, L[7], d.z, n, ACT_NONE))
            return false;
        if(spatial2) {
            // the second spatial layer over the neighbour embeddings (e1) and the neighbours' states: z += mix2([z,
            // pool(nb2([e, z_j]))]), nb2.0's half on z_j computed once a residue (P)
            const Impl::Dev* S = impl_->second.data();
            if(!linear(d.z, h, S[1], d.P, n, ACT_NONE)) return false;
            if(fused) {
                spatial2_layers_kernel<<<(unsigned)((n + FR - 1) / FR), 128>>>(d.e1, d.P, d.nbj, n, S[0].w, S[0].b,
                    S[2].w, S[2].b, S[3].w, S[3].b, d.nbm, d.z, d.mix);
                CULET_LAUNCHED("the second spatial layer");
            } else {
                if(!linear(d.e1, h, S[0], d.e2, nk, ACT_NONE)) return false;
                if(nk > 0) {
                    gather_add_kernel<<<(unsigned)((nk * h + 255) / 256), 256>>>(d.e2, d.P, d.nbj, nk, h, ACT_GELU);
                    CULET_LAUNCHED("the second spatial layer's messages");
                }
                if(!linear(d.e2, h, S[2], d.e1, nk, ACT_NONE) || !linear(d.e1, h, S[3], d.logit, nk, ACT_NONE))
                    return false;
                pool_kernel<<<(unsigned)n, 128>>>(d.e1, d.logit, d.nbm, d.z, h, n, d.mix);
                CULET_LAUNCHED("pooling");
            }
            if(!linear(d.mix, 3 * h, S[4], d.m1, n, ACT_GELU) || !linear(d.m1, 2 * h, S[5], d.lt, n, ACT_NONE))
                return false;
            add_kernel<<<(unsigned)((n * h + 255) / 256), 256>>>(d.z, d.lt, n * h);
            CULET_LAUNCHED("the second spatial layer's residual");
            lap(6, t);
        }
        if(!consume(s0, s1, d.z, n)) return false;
        lap(5, t);
        s0 = s1;
    }
    if(timing)
        fprintf(stderr, "CULETTERS_TIMING upload %.3f frames+local %.3f neighbours %.3f mlp %.3f pool %.3f mix+heads+download %.3f "
                "spatial2 %.3f s\n", stage[0], stage[1], stage[2], stage[3], stage[4], stage[5], stage[6]);
    return true;
}

bool LetterEncoder::Letters(const float* ca, const std::vector<long long>& offsets,
                            std::vector<std::vector<unsigned char>>& tracks, std::string* reason, long long residues)
{
    return Encode(ca, offsets, &tracks, nullptr, nullptr, nullptr, 0, nullptr, reason, residues);
}

bool LetterEncoder::Vectors(const float* ca, const std::vector<long long>& offsets, const long long* owner,
                            const long long* start, const long long* end, long long sets, std::vector<float>& out,
                            std::string* reason, long long residues)
{
    return Encode(ca, offsets, nullptr, owner, start, end, sets, &out, reason, residues);
}

bool LetterEncoder::Encode(const float* ca, const std::vector<long long>& offsets,
                           std::vector<std::vector<unsigned char>>* tracks, const long long* owner,
                           const long long* start, const long long* end, long long sets, std::vector<float>* out,
                           std::string* reason, long long residues)
{
    Impl& m = *impl_;
    const int h = m.h;
    // the letters: every factor's of every residue
    const int F = (int)m.sizes.size();
    const int widest = *std::max_element(m.sizes.begin(), m.sizes.end());
    if(tracks) tracks->assign(F, std::vector<unsigned char>(offsets.back(), 0));
    struct LetterBuffers {
        float* heads = nullptr; unsigned char* out = nullptr;
        ~LetterBuffers() { cudaFree(heads); cudaFree(out); }
    } l;
    long long lcap = 0;
    const Impl::Dev* L = m.layers.data();
    // the vectors: one a set, the sets checked inside their structures and taken by structure
    if(out && m.head.empty()) { *reason = "the learned letters: no vector head loaded"; return false; }
    const long long structures = (long long)offsets.size() - 1;
    const int W = m.width, H = m.heads, D = m.out;
    std::vector<long long> order;
    if(out) {
        out->assign((size_t)std::max(0LL, sets) * D, 0.0f);
        order.resize(std::max(0LL, sets));
        for(long long k = 0; k < sets; k++) {
            if(owner[k] < 0 || owner[k] >= structures || start[k] < 0 || end[k] <= start[k] ||
               end[k] > offsets[owner[k] + 1] - offsets[owner[k]]) {
                *reason = "the learned letters: set " + std::to_string(k) + " is not a non-empty span of its structure";
                return false;
            }
            order[k] = k;
        }
        std::stable_sort(order.begin(), order.end(), [&](long long a, long long b) { return owner[a] < owner[b]; });
    }
    struct VectorBuffers {
        float *e1 = nullptr, *e2 = nullptr, *a = nullptr, *pooled = nullptr, *v = nullptr;
        long long *first = nullptr, *last = nullptr;
        ~VectorBuffers() { for(void* p: {(void*)e1, (void*)e2, (void*)a, (void*)pooled, (void*)v, (void*)first, (void*)last}) cudaFree(p); }
    } d;
    long long cap = 0, setcap = 0;
    size_t next = 0;
    std::vector<long long> first, last;
    std::vector<float> host;
    const Impl::Dev* V = m.head.data();
    // one pass of the trunk: each part's states give its letters (the heads and each residue's argmax), then its sets'
    // vectors (the residue MLP and the attention logits once, each set pooled)
    return Trunk(ca, offsets, residues, reason, [&](size_t s0, size_t s1, const float* z, long long n) -> bool {
        if(tracks) {
            if(n > lcap) {
                l.~LetterBuffers();
                new (&l) LetterBuffers();
                lcap = std::max(n, residues);
                if(!Alloc(&l.heads, lcap * widest, reason, "heads") || !Alloc(&l.out, lcap, reason, "letters")) return false;
            }
            const unsigned blocks = (unsigned)((n + 127) / 128);
            for(int track = 0; track < F; track++) {
                if(!RunLinear(z, h, L[8 + track], l.heads, n, ACT_NONE, reason)) return false;
                argmax_kernel<<<blocks, 128>>>(l.heads, m.sizes[track], n, l.out);
                CULET_LAUNCHED("argmax");
                CULET_TRY(cudaMemcpy((*tracks)[track].data() + offsets[s0], l.out, n, cudaMemcpyDeviceToHost), "letters");
            }
        }
        if(!out) return true;
        size_t stop = next;
        while(stop < order.size() && owner[order[stop]] < (long long)s1) stop++;
        const long long ms = (long long)(stop - next);
        if(!ms) return true;
        if(n > cap) {
            cudaFree(d.e1); cudaFree(d.e2); cudaFree(d.a);
            d.e1 = d.e2 = d.a = nullptr;
            cap = std::max(n, residues);
            if(!Alloc(&d.e1, cap * W, reason, "the vector head") || !Alloc(&d.e2, cap * W, reason, "the vector head") ||
               !Alloc(&d.a, cap * H, reason, "the vector head"))
                return false;
        }
        if(ms > setcap) {
            cudaFree(d.pooled); cudaFree(d.v); cudaFree(d.first); cudaFree(d.last);
            d.pooled = d.v = nullptr; d.first = d.last = nullptr;
            setcap = std::max<long long>(ms, 1024);
            if(!Alloc(&d.pooled, setcap * H * W, reason, "the pooled sets") || !Alloc(&d.v, setcap * D, reason, "the vectors") ||
               !Alloc(&d.first, setcap, reason, "the sets") || !Alloc(&d.last, setcap, reason, "the sets"))
                return false;
        }
        first.resize(ms); last.resize(ms);
        for(long long i = 0; i < ms; i++) {
            const long long k = order[next + i], base = offsets[owner[k]] - offsets[s0];
            first[i] = base + start[k]; last[i] = base + end[k];
        }
        CULET_TRY(cudaMemcpy(d.first, first.data(), ms * sizeof(long long), cudaMemcpyHostToDevice), "the sets");
        CULET_TRY(cudaMemcpy(d.last, last.data(), ms * sizeof(long long), cudaMemcpyHostToDevice), "the sets");
        if(!RunLinear(z, h, V[0], d.e1, n, ACT_GELU, reason) || !RunLinear(d.e1, W, V[1], d.e2, n, ACT_NONE, reason) ||
           !RunLinear(d.e2, W, V[2], d.a, n, ACT_NONE, reason))
            return false;
        set_pool_kernel<<<(unsigned)ms, POOL_THREADS>>>(d.e2, d.a, W, H, d.first, d.last, d.pooled);
        CULET_LAUNCHED("the sets' pooling");
        if(!RunLinear(d.pooled, H * W, V[3], d.v, ms, ACT_NONE, reason)) return false;
        normalize_kernel<<<(unsigned)((ms * 32 + 255) / 256), 256>>>(d.v, D, ms);
        CULET_LAUNCHED("the vectors' norm");
        host.resize((size_t)ms * D);
        CULET_TRY(cudaMemcpy(host.data(), d.v, host.size() * sizeof(float), cudaMemcpyDeviceToHost), "the vectors");
        for(long long i = 0; i < ms; i++)
            std::copy_n(host.begin() + i * D, D, out->begin() + order[next + i] * D);
        next = stop;
        return true;
    });
}
