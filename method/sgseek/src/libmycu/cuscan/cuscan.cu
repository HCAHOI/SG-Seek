
#include "cuscan.cuh"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cub/cub.cuh>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <string>
#include <vector>

namespace {

// relu(a * b + c) on half2: fused on sm_80+, fma then max before it (equal for finite values)
__device__ __forceinline__ half2 hfma2_relu(half2 a, half2 b, half2 c)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __hfma2_relu(a, b, c);
#else
    return __hmax2(__hfma2(a, b, c), __float2half2_rn(0.f));
#endif
}

constexpr int THREADS = 256, GRID = 108 * 8;
constexpr size_t SHARED_LIMIT = 160 * 1024;

// Shared profile bytes: min(SHARED_LIMIT, the device's opt-in maximum); a larger profile reads from global memory.
size_t SharedLimit()
{
    int device = 0, optin = 0;
    if(cudaGetDevice(&device) != cudaSuccess ||
       cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) != cudaSuccess || optin <= 0)
        return SHARED_LIMIT;
    return std::min(SHARED_LIMIT, (size_t)optin);
}

// The half2 register-tile form (after marv's gapless kernel): the target's letters in the outer loop, the query in
// registers.
template<int TRACKS, int G, int R, bool SHARED>
__global__ void scan_g2(const half2* __restrict__ pssm, int ntiles, int a0, int a1, int a2,
                        const unsigned* __restrict__ words, long long wstride,
                        const int64_t* __restrict__ offsets, const int* __restrict__ lengths,
                        const int* __restrict__ order, int targets, __half* __restrict__ scratch, int maxn,
                        float* __restrict__ best, const int* __restrict__ positions)
{
    // the profile in shared memory when it fits (every query of the labelled sets); a longer query's (AFDB's to 2,291
    // residues) read from global memory through the read-only cache, the same values.
    extern __shared__ half2 sp[];
    const int T2 = G * R;
    // row stride: T2, padded by one quad per lane for one-track tiles to avoid bank conflicts (must match the host)
    constexpr int T2P = (TRACKS == 1 && G == 4 && R % 8 == 0) ? G * R + 4 * G : G * R;
    const int rows = a0 + (TRACKS > 1 ? a1 : 0) + (TRACKS > 2 ? a2 : 0);
    if (SHARED)
        for (int k = threadIdx.x; k < rows * ntiles * T2P; k += blockDim.x) sp[k] = pssm[k];
    const half2* __restrict__ ps = SHARED ? sp : pssm;
    __syncthreads();
    const int lane = threadIdx.x & 31, sub = lane % G;
    const int groups = blockDim.x / G;
    const int ggroup = blockIdx.x * groups + threadIdx.x / G;
    // a single tile has no border, so no scratch
    __half* buf0 = scratch + (ntiles > 1 ? (size_t)ggroup * 2 * maxn : 0);
    __half* buf1 = buf0 + maxn;
    const half2 zero = __float2half2_rn(0.f);
    const half2 one = __float2half2_rn(1.f);   // relu(h * 1 + s) in one fused instruction
    // every lane of a warp takes the same number of rounds, so the shuffles stay converged
    const int stride = gridDim.x * groups;
    const int first = blockIdx.x * groups + (threadIdx.x & ~31) / G;   // the warp's first group
    const int perwarp = 32 / G;
    for (int base = first; base < targets + perwarp; base += stride) {
        const int tpos = base + (lane / G);
        const bool live = tpos < targets && base < targets;
        const int t = live ? order[tpos] : 0;
        const int n = live ? lengths[t] : 0;
        const long long off = live ? offsets[t] : 0;
        int nmax = n;
        for (int w = 16; w > 0; w >>= 1) nmax = max(nmax, __shfl_xor_sync(0xffffffff, nmax, w));
        if (nmax == 0) continue;
        half2 top = zero;
        for (int c = 0; c < ntiles; ++c) {
            const __half* rd = (c & 1) ? buf1 : buf0;
            __half* wr = (c & 1) ? buf0 : buf1;
            half2 h[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) h[r] = zero;
            __half border = __float2half(0.f);
            // the target's letters four at a time: the aligned words holding bytes j4..j4+3 (lo, hi), funnel-shifted by
            // the target's byte phase; the next word loaded a step ahead.
            const unsigned* wt = words + (off >> 2);
            const int phase = 8 * (int)(off & 3);
            unsigned lo[TRACKS], hi[TRACKS];
            #pragma unroll
            for (int k = 0; k < TRACKS; ++k) { lo[k] = live ? wt[k * wstride] : 0; hi[k] = live ? wt[k * wstride + 1] : 0; }
            for (int j4 = 0; j4 < nmax; j4 += 4) {
                unsigned q[TRACKS];
                #pragma unroll
                for (int k = 0; k < TRACKS; ++k) {
                    q[k] = __funnelshift_r(lo[k], hi[k], phase);
                    lo[k] = hi[k];
                    hi[k] = j4 + 4 < n ? wt[k * wstride + (j4 >> 2) + 2] : 0;
                }
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int j = j4 + u;
                    const bool on = j < n;
                    const int l0 = __byte_perm(q[0], 0, 0x4440 + u);
                    const half2* row0 = ps + ((size_t)l0 * ntiles + c) * T2 + sub * R;
                    half2 sc[R];
                    if (TRACKS == 1 && G == 4) {
                        // one 16-byte load per four registers; the host's strided layout puts the group's quads side by
                        // side so the four lanes read 64 contiguous bytes
                        const float4* v = reinterpret_cast<const float4*>(ps + ((size_t)l0 * ntiles + c) * T2P) + sub;
                        #pragma unroll
                        for (int i = 0; i < R / 4; ++i) {
                            const float4 f = v[i * G];
                            sc[4 * i] = *reinterpret_cast<const half2*>(&f.x);
                            sc[4 * i + 1] = *reinterpret_cast<const half2*>(&f.y);
                            sc[4 * i + 2] = *reinterpret_cast<const half2*>(&f.z);
                            sc[4 * i + 3] = *reinterpret_cast<const half2*>(&f.w);
                        }
                    } else {
                        #pragma unroll
                        for (int r = 0; r < R; ++r) sc[r] = row0[r];
                    }
                    if (TRACKS > 1) {
                        const int l1 = __byte_perm(q[TRACKS > 1 ? 1 : 0], 0, 0x4440 + u);
                        const half2* row1 = ps + ((size_t)(a0 + l1) * ntiles + c) * T2 + sub * R;
                        #pragma unroll
                        for (int r = 0; r < R; ++r) sc[r] = __hadd2(sc[r], row1[r]);
                    }
                    if (TRACKS > 2) {
                        const int l2 = __byte_perm(q[TRACKS > 2 ? 2 : 0], 0, 0x4440 + u);
                        const half2* row2 = ps + ((size_t)(a0 + a1 + l2) * ntiles + c) * T2 + sub * R;
                        #pragma unroll
                        for (int r = 0; r < R; ++r) sc[r] = __hadd2(sc[r], row2[r]);
                    }
                    // one rotating shuffle: lane l takes lane l-1's last register, lane 0 the group's last lane's
                    const half2 up = __shfl_sync(0xffffffff, h[R - 1], sub + G - 1, G);
                    if (on) {
                        #pragma unroll
                        for (int r = R - 1; r >= 1; --r) h[r] = hfma2_relu(h[r - 1], one, sc[r]);
                        half2 pred = up;
                        if (sub == 0) pred = __halves2half2(border, __low2half(up));
                        h[0] = hfma2_relu(pred, one, sc[0]);
                        if (sub == 0) border = (c > 0) ? rd[j] : __float2half(0.f);
                        #pragma unroll
                        for (int r = 0; r < R; ++r) top = __hmax2(top, h[r]);
                        if (sub == G - 1 && c + 1 < ntiles) wr[j] = __high2half(h[R - 1]);
                    }
                }
            }
            __syncwarp();
        }
        float v = fmaxf(__low2float(top), __high2float(top));
        for (int w = G / 2; w > 0; w >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffff, v, w, G));
        if (sub == 0 && live) best[positions ? positions[tpos] : t] = v;
    }
}

// scan_g2 for one track with its letters 5 bits each, six to a 32-bit word, a target from a word of its own
// (ScanTargets::packed): the same scores, a third of the letters' bytes
template<int G, int R, bool SHARED>
__global__ void scan_p6(const half2* __restrict__ pssm, int ntiles, int a0, int a1, int a2,
                        const unsigned* __restrict__ words, long long wstride,
                        const int64_t* __restrict__ offsets, const int* __restrict__ lengths,
                        const int* __restrict__ order, int targets, __half* __restrict__ scratch, int maxn,
                        float* __restrict__ best, const int* __restrict__ positions)
{
    constexpr int TRACKS = 1;
    // the profile in shared memory when it fits (every query of the labelled sets); a longer query's (AFDB's to 2,291
    // residues) read from global memory through the read-only cache, the same values.
    extern __shared__ half2 sp[];
    const int T2 = G * R;
    // row stride: T2, padded by one quad per lane for one-track tiles to avoid bank conflicts (must match the host)
    constexpr int T2P = (TRACKS == 1 && G == 4 && R % 8 == 0) ? G * R + 4 * G : G * R;
    const int rows = a0 + (TRACKS > 1 ? a1 : 0) + (TRACKS > 2 ? a2 : 0);
    if (SHARED)
        for (int k = threadIdx.x; k < rows * ntiles * T2P; k += blockDim.x) sp[k] = pssm[k];
    const half2* __restrict__ ps = SHARED ? sp : pssm;
    __syncthreads();
    const int lane = threadIdx.x & 31, sub = lane % G;
    const int groups = blockDim.x / G;
    const int ggroup = blockIdx.x * groups + threadIdx.x / G;
    // a single tile has no border, so no scratch
    __half* buf0 = scratch + (ntiles > 1 ? (size_t)ggroup * 2 * maxn : 0);
    __half* buf1 = buf0 + maxn;
    const half2 zero = __float2half2_rn(0.f);
    const half2 one = __float2half2_rn(1.f);   // relu(h * 1 + s) in one fused instruction
    // every lane of a warp takes the same number of rounds, so the shuffles stay converged
    const int stride = gridDim.x * groups;
    const int first = blockIdx.x * groups + (threadIdx.x & ~31) / G;   // the warp's first group
    const int perwarp = 32 / G;
    for (int base = first; base < targets + perwarp; base += stride) {
        const int tpos = base + (lane / G);
        const bool live = tpos < targets && base < targets;
        const int t = live ? order[tpos] : 0;
        const int n = live ? lengths[t] : 0;
        const long long off = live ? offsets[t] : 0;
        int nmax = n;
        for (int w = 16; w > 0; w >>= 1) nmax = max(nmax, __shfl_xor_sync(0xffffffff, nmax, w));
        if (nmax == 0) continue;
        half2 top = zero;
        for (int c = 0; c < ntiles; ++c) {
            const __half* rd = (c & 1) ? buf1 : buf0;
            __half* wr = (c & 1) ? buf0 : buf1;
            half2 h[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) h[r] = zero;
            __half border = __float2half(0.f);
            // the target's letters six to a word, its first word at off (a target starts a word)
            const unsigned* wt = words + off;
            for (int j4 = 0; j4 < nmax; j4 += 6) {
                const unsigned w = live && j4 < n ? wt[j4 / 6] : 0u;
                #pragma unroll
                for (int u = 0; u < 6; ++u) {
                    const int j = j4 + u;
                    const bool on = j < n;
                    const int l0 = (int)((w >> (5 * u)) & 31u);
                    const half2* row0 = ps + ((size_t)l0 * ntiles + c) * T2 + sub * R;
                    half2 sc[R];
                    if (TRACKS == 1 && G == 4) {
                        // one 16-byte load per four registers; the host's strided layout puts the group's quads side by
                        // side so the four lanes read 64 contiguous bytes
                        const float4* v = reinterpret_cast<const float4*>(ps + ((size_t)l0 * ntiles + c) * T2P) + sub;
                        #pragma unroll
                        for (int i = 0; i < R / 4; ++i) {
                            const float4 f = v[i * G];
                            sc[4 * i] = *reinterpret_cast<const half2*>(&f.x);
                            sc[4 * i + 1] = *reinterpret_cast<const half2*>(&f.y);
                            sc[4 * i + 2] = *reinterpret_cast<const half2*>(&f.z);
                            sc[4 * i + 3] = *reinterpret_cast<const half2*>(&f.w);
                        }
                    } else {
                        #pragma unroll
                        for (int r = 0; r < R; ++r) sc[r] = row0[r];
                    }
                    // one rotating shuffle: lane l takes lane l-1's last register, lane 0 the group's last lane's
                    const half2 up = __shfl_sync(0xffffffff, h[R - 1], sub + G - 1, G);
                    if (on) {
                        #pragma unroll
                        for (int r = R - 1; r >= 1; --r) h[r] = hfma2_relu(h[r - 1], one, sc[r]);
                        half2 pred = up;
                        if (sub == 0) pred = __halves2half2(border, __low2half(up));
                        h[0] = hfma2_relu(pred, one, sc[0]);
                        if (sub == 0) border = (c > 0) ? rd[j] : __float2half(0.f);
                        #pragma unroll
                        for (int r = 0; r < R; ++r) top = __hmax2(top, h[r]);
                        if (sub == G - 1 && c + 1 < ntiles) wr[j] = __high2half(h[R - 1]);
                    }
                }
            }
            __syncwarp();
        }
        float v = fmaxf(__low2float(top), __high2float(top));
        for (int w = G / 2; w > 0; w >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffff, v, w, G));
        if (sub == 0 && live) best[positions ? positions[tpos] : t] = v;
    }
}

// Two tracks at G = 4 lanes a target with the profile as bytes (ByteTiles)
template<int R, bool SHARED>
__global__ void scan_g4b(const uint2* __restrict__ pssm, int ntiles, int a0, int a1,
                         const unsigned* __restrict__ words, long long wstride,
                         const int64_t* __restrict__ offsets, const int* __restrict__ lengths,
                         const int* __restrict__ order, int targets, __half* __restrict__ scratch, int maxn,
                         float* __restrict__ best, const int* __restrict__ positions)
{
    constexpr int G = 4;
    // a row's slots in uint2s: T2P / 4, the one-track tiles' padding
    constexpr int Q = (R % 8 == 0 ? G * R + 4 * G : G * R) / 4;
    extern __shared__ uint2 sb[];
    if (SHARED)
        for (int k = threadIdx.x; k < (a0 + a1) * ntiles * Q; k += blockDim.x) sb[k] = pssm[k];
    const uint2* __restrict__ ps = SHARED ? sb : pssm;
    __syncthreads();
    const int lane = threadIdx.x & 31, sub = lane % G;
    const int groups = blockDim.x / G;
    const int ggroup = blockIdx.x * groups + threadIdx.x / G;
    __half* buf0 = scratch + (ntiles > 1 ? (size_t)ggroup * 2 * maxn : 0);
    __half* buf1 = buf0 + maxn;
    const half2 zero = __float2half2_rn(0.f);
    const half2 one = __float2half2_rn(1.f);
    const int stride = gridDim.x * groups;
    const int first = blockIdx.x * groups + (threadIdx.x & ~31) / G;
    const int perwarp = 32 / G;
    for (int base = first; base < targets + perwarp; base += stride) {
        const int tpos = base + (lane / G);
        const bool live = tpos < targets && base < targets;
        const int t = live ? order[tpos] : 0;
        const int n = live ? lengths[t] : 0;
        const long long off = live ? offsets[t] : 0;
        int nmax = n;
        for (int w = 16; w > 0; w >>= 1) nmax = max(nmax, __shfl_xor_sync(0xffffffff, nmax, w));
        if (nmax == 0) continue;
        half2 top = zero;
        for (int c = 0; c < ntiles; ++c) {
            const __half* rd = (c & 1) ? buf1 : buf0;
            __half* wr = (c & 1) ? buf0 : buf1;
            half2 h[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) h[r] = zero;
            __half border = __float2half(0.f);
            const unsigned* wt = words + (off >> 2);
            const int phase = 8 * (int)(off & 3);
            unsigned lo[2], hi[2];
            #pragma unroll
            for (int k = 0; k < 2; ++k) { lo[k] = live ? wt[k * wstride] : 0; hi[k] = live ? wt[k * wstride + 1] : 0; }
            for (int j4 = 0; j4 < nmax; j4 += 4) {
                unsigned q[2];
                #pragma unroll
                for (int k = 0; k < 2; ++k) {
                    q[k] = __funnelshift_r(lo[k], hi[k], phase);
                    lo[k] = hi[k];
                    hi[k] = j4 + 4 < n ? wt[k * wstride + (j4 >> 2) + 2] : 0;
                }
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int j = j4 + u;
                    const bool on = j < n;
                    const int l0 = __byte_perm(q[0], 0, 0x4440 + u), l1 = __byte_perm(q[1], 0, 0x4440 + u);
                    const uint2* v0 = ps + ((size_t)l0 * ntiles + c) * Q + sub;
                    const uint2* v1 = ps + ((size_t)(a0 + l1) * ntiles + c) * Q + sub;
                    half2 sc[R];
                    #pragma unroll
                    for (int i = 0; i < R / 4; ++i) {
                        const uint2 f0 = v0[i * G], f1 = v1[i * G];
                        const unsigned w0[2] = {f0.x, f0.y}, w1[2] = {f1.x, f1.y};
                        #pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            const unsigned p0 = __byte_perm(w0[e], 0x6464, 0x5140), p1 = __byte_perm(w1[e], 0x6464, 0x5140);
                            const unsigned q0 = __byte_perm(w0[e], 0x6464, 0x5342), q1 = __byte_perm(w1[e], 0x6464, 0x5342);
                            sc[4 * i + 2 * e] = __hsub2(*reinterpret_cast<const half2*>(&p0), *reinterpret_cast<const half2*>(&p1));
                            sc[4 * i + 2 * e + 1] = __hsub2(*reinterpret_cast<const half2*>(&q0), *reinterpret_cast<const half2*>(&q1));
                        }
                    }
                    const half2 up = __shfl_sync(0xffffffff, h[R - 1], sub + G - 1, G);
                    if (on) {
                        #pragma unroll
                        for (int r = R - 1; r >= 1; --r) h[r] = hfma2_relu(h[r - 1], one, sc[r]);
                        half2 pred = up;
                        if (sub == 0) pred = __halves2half2(border, __low2half(up));
                        h[0] = hfma2_relu(pred, one, sc[0]);
                        if (sub == 0) border = (c > 0) ? rd[j] : __float2half(0.f);
                        #pragma unroll
                        for (int r = 0; r < R; ++r) top = __hmax2(top, h[r]);
                        if (sub == G - 1 && c + 1 < ntiles) wr[j] = __high2half(h[R - 1]);
                    }
                }
            }
            __syncwarp();
        }
        float v = fmaxf(__low2float(top), __high2float(top));
        for (int w = G / 2; w > 0; w >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffff, v, w, G));
        if (sub == 0 && live) best[positions ? positions[tpos] : t] = v;
    }
}


void TileShape(int m, int& g, int& r)
{
    static const int shapes[6][2] = {{8, 4}, {16, 4}, {16, 6}, {32, 4}, {32, 6}, {32, 8}};
    for(const auto& s: shapes)
        if(2 * s[0] * s[1] >= m) { g = s[0]; r = s[1]; return; }
    g = 32; r = 8;
}

// Long queries: one more tile than the 512-position tiling, with R fitted in multiples of four.
void FittedShape(int m, int& g, int& r)
{
    const int tiles = (m + 511) / 512 + 1;
    g = 4;
    r = 4 * ((m + 32 * tiles - 1) / (32 * tiles));
}

// A single G = 4 tile up to 512 positions; fitted G = 4 tiles above it. The short-query choices stay unchanged.
constexpr int kOneTrackRegs[] = {4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64};  // multiples of 4 (strided quads)
void OneTrackShape(int m, int& g, int& r)
{
    for(int s: kOneTrackRegs)
        if(2 * 4 * s >= m) { g = 4; r = s; return; }
    FittedShape(m, g, r);
}

// Scratch holds GRID * (THREADS / 8) groups. Multi-tile G = 4 uses that same capacity at half the grid.
int Grid(int g, int ntiles)
{
    return g == 4 && ntiles > 1 ? GRID / 2 : GRID;
}

// scan_g4b's profile
bool ByteTiles(const float* profile, int m, int a0, int rows, int r, std::vector<unsigned char>& out)
{
    const int g = 4, T2 = g * r, T = 2 * T2, ntiles = (m + T - 1) / T;
    const int T2P = r % 8 == 0 ? T2 + 4 * g : T2;
    out.assign((size_t)rows * ntiles * T2P * 2, 0);
    for(int row = 0; row < rows; ++row) {
        const bool second = row >= a0;
        for(int c = 0; c < ntiles; ++c)
            for(int k = 0; k < T2; ++k) {
                unsigned char* slot = &out[(((size_t)row * ntiles + c) * T2P + ((k % r) / 4 * g + k / r) * 4 + k % 4) * 2];
                for(int e = 0; e < 2; ++e) {
                    const int p = c * T + k + e * T2;
                    int b = second ? 255 : 0;
                    if(p < m) {
                        const float v = profile[(size_t)row * m + p];
                        if(v != std::floor(v)) return false;
                        b = second ? 128 - (int)v : 128 + (int)v;
                        if(b < 0 || b > 255) return false;
                    }
                    slot[e] = (unsigned char)b;
                }
            }
    }
    return true;
}

// A synchronous copy on the scan's stream
bool Copy(void* to, const void* from, size_t bytes, cudaMemcpyKind kind, cudaStream_t stream)
{
    return cudaMemcpyAsync(to, from, bytes, kind, stream) == cudaSuccess && cudaStreamSynchronize(stream) == cudaSuccess;
}

template<typename T>
bool Upload(const T* host, size_t count, T** dev, cudaStream_t stream, std::string* reason)
{
    if(cudaMalloc((void**)dev, count * sizeof(T)) != cudaSuccess) { *reason = "cudaMalloc failed in the letter scan"; return false; }
    if(!Copy(*dev, host, count * sizeof(T), cudaMemcpyHostToDevice, stream)) { *reason = "cudaMemcpy failed in the letter scan"; return false; }
    return true;
}

}// namespace

struct DeviceScan::Impl {
    ScanStream kind = ScanStream::Legacy;
    cudaStream_t stream = 0;           // 0: legacy stream; Background: created by Load
    int tracks = 0, targets = 0;       // targets: the loaded shard's
    long long stride = 0;              // 32-bit words per track: the residues and at least 8 zero bytes
    unsigned* words = nullptr;         // [tracks][stride], the tokens as bytes
    int64_t* offsets = nullptr;
    int* lengths = nullptr;
    int* order = nullptr;
    __half* scratch = nullptr;         // the ping-pong border buffers, sized for G = 8
    int maxn = 0;                      // their length: the longest target
    half2* pssm = nullptr;             // the current query's profile tiles
    size_t pssmcap = 0;
    float* best = nullptr;
    // the ranking: a radix sort of every target's score with its index (CUB, temp storage allocated once; a per-query
    // allocation cost more than the sort)
    float* sorted = nullptr;
    int* iota = nullptr;
    int* ranked = nullptr;
    void* temp = nullptr;
    size_t tempbytes = 0;
    std::vector<half2> hostpssm;
    std::vector<unsigned char> hostbytes;  // scan_g4b's profile
    bool packed = false;                   // one track, the letters six to a word (scan_p6): words at a target's word
    int *selected_order = nullptr, *selected_positions = nullptr, *selected_ids = nullptr;
    size_t selected_capacity = 0;
    std::vector<int> host_lengths;
    // Sharded (the tokens above the device's budget): the targets in consecutive ranges, one resident at a time and
    // uploaded from the caller's tokens, which then outlive the scan.
    struct Shard { int t0, t1; long long b0, b1; };
    std::vector<Shard> shards;
    int current = -1;
    ScanTargets host;
    std::vector<long long> first;
    std::vector<int> all_lengths;
    ~Impl() {
        for(void* p: {(void*)words, (void*)offsets, (void*)lengths, (void*)order, (void*)scratch, (void*)pssm, (void*)best,
                      (void*)sorted, (void*)iota, (void*)ranked, temp, (void*)selected_order,
                      (void*)selected_positions, (void*)selected_ids})
            if(p) cudaFree(p);
        if(stream) cudaStreamDestroy(stream);
    }
    bool LoadShard(int s, std::string* reason);
};

DeviceScan::DeviceScan(ScanStream stream): impl_(new Impl) { impl_->kind = stream; }
DeviceScan::~DeviceScan() { delete impl_; }

int DeviceScan::MaxQueryLength(const int* rows_per, int tracks)
{
    int rows = 0;
    for(int k = 0; k < tracks; ++k) rows += rows_per[k];
    // rows x tiles x 512 positions in half precision within the shared limit
    return (int)(SharedLimit() / (2 * (size_t)rows * 512)) * 512;
}

// The shard budget: SGSEEK_SCAN_SHARD_MB when set, else the device's free memory less 2 GB, halved when the tokens do
// not fit it (the targets' arrays and the ranking take about 24 bytes a target beside them).
static size_t ShardBudget(size_t tokens, size_t targets)
{
    if(const char* mb = getenv("SGSEEK_SCAN_SHARD_MB")) return (size_t)std::max(1LL, atoll(mb)) << 20;
    size_t free = 0, total = 0;
    if(cudaMemGetInfo(&free, &total) != cudaSuccess) return SIZE_MAX;
    const size_t need = tokens + 24 * targets, reserve = (size_t)2 << 30;
    return need + reserve <= free ? SIZE_MAX : (free > reserve ? (free - reserve) / 2 : free / 4);
}

bool DeviceScan::Load(const ScanTargets& t, std::string* reason)
{
    Impl& d = *impl_;
    if(t.tracks < 1 || t.tracks > 3 || t.targets < 1) { *reason = "the scan needs one to three tracks and at least one target"; return false; }
    if(t.packed && t.tracks != 1) { *reason = "packed letters are one track's"; return false; }
    if(d.kind == ScanStream::Background && !d.stream) {
        int least = 0, greatest = 0;
        if(cudaDeviceGetStreamPriorityRange(&least, &greatest) != cudaSuccess ||
           cudaStreamCreateWithPriority(&d.stream, cudaStreamNonBlocking, least) != cudaSuccess) { *reason = "cannot create the scan's stream"; return false; }
    }
    d.tracks = t.tracks; d.packed = t.packed != nullptr; d.host = t;
    d.all_lengths.assign(t.lengths, t.lengths + t.targets);
    d.maxn = 0;
    for(int i = 0; i < t.targets; ++i) {
        if(t.lengths[i] <= 0) { *reason = "the scan's targets must have positive lengths"; return false; }
        d.maxn = std::max(d.maxn, t.lengths[i]);
    }
    // each target's first byte (packed: word), the bytes in target order
    d.first.resize(t.targets + 1);
    long long at = 0;
    for(int i = 0; i < t.targets; ++i) { d.first[i] = d.packed ? at : t.offsets[i]; at += d.packed ? (t.lengths[i] + 5) / 6 : t.lengths[i]; }
    d.first[t.targets] = d.packed ? at : t.total;
    if(d.packed && t.words < at) { *reason = "the packed letters are fewer words than their lengths ask"; return false; }
    // the shards: consecutive targets within the budget (one: every byte as given)
    const size_t unit = d.packed ? 4 : (size_t)t.tracks;
    const long long all = d.packed ? t.words : t.total;
    const size_t budget = ShardBudget((size_t)all * unit, (size_t)t.targets);
    d.shards.clear();
    if((size_t)all * unit + 24 * (size_t)t.targets <= budget) d.shards.push_back({0, t.targets, 0, all});
    else {
        for(int i = 0; !d.packed && i + 1 < t.targets; ++i)
            if(t.offsets[i + 1] != t.offsets[i] + t.lengths[i]) { *reason = "sharded, the scan's targets must be consecutive"; return false; }
        for(int t0 = 0; t0 < t.targets; ) {
            int t1 = t0 + 1;
            while(t1 < t.targets && (size_t)(d.first[t1 + 1] - d.first[t0]) * unit + 24 * (size_t)(t1 + 1 - t0) <= budget) ++t1;
            d.shards.push_back({t0, t1, d.first[t0], d.first[t1]});
            t0 = t1;
        }
    }
    // the device's buffers for the largest shard
    int most = 0;
    long long span = 0;
    for(const auto& s: d.shards) { most = std::max(most, s.t1 - s.t0); span = std::max(span, s.b1 - s.b0); }
    d.stride = d.packed ? 0 : (span + 8 + 3) / 4;
    const size_t bytes = d.packed ? ((size_t)span + 1) * 4 : (size_t)t.tracks * d.stride * 4;
    if(cudaMalloc((void**)&d.words, bytes) != cudaSuccess) { *reason = "cudaMalloc failed for the scan's tokens"; return false; }
    if(cudaMalloc((void**)&d.offsets, (size_t)most * sizeof(int64_t)) != cudaSuccess ||
       cudaMalloc((void**)&d.lengths, (size_t)most * sizeof(int)) != cudaSuccess ||
       cudaMalloc((void**)&d.order, (size_t)most * sizeof(int)) != cudaSuccess) { *reason = "cudaMalloc failed for the scan's targets"; return false; }
    const size_t scratchbytes = (size_t)GRID * (THREADS / 8) * 2 * d.maxn * sizeof(__half);
    if(cudaMalloc((void**)&d.scratch, scratchbytes) != cudaSuccess) { *reason = "cudaMalloc failed for the scan's scratch"; return false; }
    if(cudaMalloc((void**)&d.best, (size_t)most * sizeof(float)) != cudaSuccess) { *reason = "cudaMalloc failed for the scan's scores"; return false; }
    std::vector<int> iota(most);
    std::iota(iota.begin(), iota.end(), 0);
    if(!Upload(iota.data(), most, &d.iota, d.stream, reason)) return false;
    if(cudaMalloc((void**)&d.sorted, (size_t)most * sizeof(float)) != cudaSuccess ||
       cudaMalloc((void**)&d.ranked, (size_t)most * sizeof(int)) != cudaSuccess) { *reason = "cudaMalloc failed for the scan's ranking"; return false; }
    if(cub::DeviceRadixSort::SortPairsDescending(nullptr, d.tempbytes, d.best, d.sorted, d.iota, d.ranked, most) != cudaSuccess ||
       cudaMalloc(&d.temp, d.tempbytes) != cudaSuccess) { *reason = "the scan's sort could not allocate"; return false; }
    d.current = -1;
    if(!d.LoadShard(0, reason)) return false;
    // one shard: the caller's arrays are not read again
    if(d.shards.size() == 1) d.host = ScanTargets();
    else { fprintf(stderr, "SCAN_SHARDS %zu (%d targets)\n", d.shards.size(), t.targets); fflush(stderr); }
    fprintf(stderr, "SCAN_LOAD tracks %d packed %d targets %d maxn %d scratch_bytes %zu g4_full_grid_scratch_bytes %zu\n",
            d.tracks, (int)d.packed, t.targets, d.maxn, scratchbytes, 2 * scratchbytes);
    fflush(stderr);
    return true;
}

bool DeviceScan::Impl::LoadShard(int s, std::string* reason)
{
    if(current == s) return true;
    const Shard& h = shards[s];
    targets = h.t1 - h.t0;
    const long long n = h.b1 - h.b0;
    // the shard's letters at the buffer's start, zeros past them (the kernels read past a target's end)
    if(packed) {
        if(cudaMemsetAsync(words, 0, ((size_t)n + 1) * 4, stream) != cudaSuccess ||
           !Copy(words, host.packed + h.b0, (size_t)n * 4, cudaMemcpyHostToDevice, stream)) { *reason = "cudaMemcpy failed for the scan's tokens"; return false; }
    } else {
        if(cudaMemsetAsync(words, 0, (size_t)tracks * stride * 4, stream) != cudaSuccess) { *reason = "cudaMemset failed for the scan's tokens"; return false; }
        for(int k = 0; k < tracks; ++k)
            if(!Copy(words + (size_t)k * stride, host.tokens[k] + h.b0, (size_t)n, cudaMemcpyHostToDevice, stream)) { *reason = "cudaMemcpy failed for the scan's tokens"; return false; }
    }
    std::vector<int64_t> off(targets);
    for(int i = 0; i < targets; ++i) off[i] = first[h.t0 + i] - h.b0;
    host_lengths.assign(all_lengths.begin() + h.t0, all_lengths.begin() + h.t1);
    std::vector<int> bylength(targets);
    std::iota(bylength.begin(), bylength.end(), 0);
    std::stable_sort(bylength.begin(), bylength.end(), [&](int a, int b) { return host_lengths[a] < host_lengths[b]; });
    if(!Copy(offsets, off.data(), (size_t)targets * sizeof(int64_t), cudaMemcpyHostToDevice, stream) ||
       !Copy(lengths, host_lengths.data(), (size_t)targets * sizeof(int), cudaMemcpyHostToDevice, stream) ||
       !Copy(order, bylength.data(), (size_t)targets * sizeof(int), cudaMemcpyHostToDevice, stream)) { *reason = "cudaMemcpy failed for the scan's targets"; return false; }
    current = s;
    return true;
}

int DeviceScan::Shards() const { return (int)impl_->shards.size(); }

bool DeviceScan::ScanMany(const std::vector<const float*>& profiles, const std::vector<int>& lengths, const int* rows_per,
                          int tracks, int topk, std::vector<std::vector<int>>& index,
                          std::vector<std::vector<float>>& score, std::string* reason)
{
    Impl& d = *impl_;
    const size_t nq = profiles.size();
    index.assign(nq, {}); score.assign(nq, {});
    std::vector<int> idx;
    std::vector<float> sc;
    // shard by shard, every query on each; a query's lists, shard after shard, are in ascending target order
    for(size_t s = 0; s < d.shards.size(); ++s) {
        if(!d.LoadShard((int)s, reason)) return false;
        const int base = d.shards[s].t0;
        for(size_t q = 0; q < nq; ++q) {
            if(lengths[q] <= 0) continue;
            if(!Scan(profiles[q], lengths[q], rows_per, tracks, topk, idx, sc, reason)) return false;
            for(int& i: idx) i += base;
            index[q].insert(index[q].end(), idx.begin(), idx.end());
            score[q].insert(score[q].end(), sc.begin(), sc.end());
        }
    }
    if(d.shards.size() == 1) return true;
    // the merge: by score, ties in target order, as the one-shard radix sort (stable) leaves them
    std::vector<int> by;
    for(size_t q = 0; q < nq; ++q) {
        by.resize(index[q].size());
        std::iota(by.begin(), by.end(), 0);
        std::stable_sort(by.begin(), by.end(), [&](int a, int b) { return score[q][a] > score[q][b]; });
        by.resize(std::min(by.size(), (size_t)topk));
        std::vector<int> i2(by.size());
        std::vector<float> s2(by.size());
        for(size_t r = 0; r < by.size(); ++r) { i2[r] = index[q][by[r]]; s2[r] = score[q][by[r]]; }
        index[q].swap(i2); score[q].swap(s2);
    }
    return true;
}

bool DeviceScan::Scan(const float* profile, int m, const int* rows_per, int tracks, int topk,
                      std::vector<int>& index, std::vector<float>& score, std::string* reason,
                      const std::vector<int>* selected)
{
    Impl& d = *impl_;
    int count = d.targets;
    const int *order = d.order, *positions = nullptr, *ids = d.iota;
    if(selected && d.shards.size() > 1) { *reason = "word candidates need the scan's targets in one shard"; return false; }
    if(selected) {
        std::vector<int> targets = *selected;
        std::sort(targets.begin(), targets.end());
        targets.erase(std::unique(targets.begin(), targets.end()), targets.end());
        if(targets.empty()) { index.clear(); score.clear(); return true; }
        if(targets.front() < 0 || targets.back() >= d.targets) { *reason = "word candidate is outside the token index"; return false; }
        count = (int)targets.size();
        std::vector<int> bylength(count), visiting(count);
        std::iota(bylength.begin(), bylength.end(), 0);
        std::stable_sort(bylength.begin(), bylength.end(), [&](int a, int b) { return d.host_lengths[targets[a]] < d.host_lengths[targets[b]]; });
        for(int i = 0; i < count; ++i) visiting[i] = targets[bylength[i]];
        if(d.selected_capacity < targets.size()) {
            for(int** p: {&d.selected_order, &d.selected_positions, &d.selected_ids}) {
                if(*p) cudaFree(*p);
                *p = nullptr;
                if(cudaMalloc((void**)p, (size_t)count * sizeof(int)) != cudaSuccess) { *reason = "cannot allocate word candidates"; return false; }
            }
            d.selected_capacity = targets.size();
        }
        if(!Copy(d.selected_order, visiting.data(), (size_t)count * sizeof(int), cudaMemcpyHostToDevice, d.stream) ||
           !Copy(d.selected_positions, bylength.data(), (size_t)count * sizeof(int), cudaMemcpyHostToDevice, d.stream) ||
           !Copy(d.selected_ids, targets.data(), (size_t)count * sizeof(int), cudaMemcpyHostToDevice, d.stream)) {
            *reason = "cannot upload word candidates"; return false;
        }
        order = d.selected_order; positions = d.selected_positions; ids = d.selected_ids;
    }
    if(tracks != d.tracks) { *reason = "the query's tracks differ from the index's"; return false; }
    // after the kernel: the ranking on the device, every target's score sorted descending with its index along
    auto rank = [&]() {
        const cudaError_t launched = cudaGetLastError();
        if(launched != cudaSuccess) { *reason = std::string("the scan kernel failed: ") + cudaGetErrorString(launched); return false; }
        const int keep = std::min(topk, count);
        if(cub::DeviceRadixSort::SortPairsDescending(d.temp, d.tempbytes, d.best, d.sorted, ids, d.ranked, count, 0, (int)sizeof(float) * 8, d.stream) != cudaSuccess) {
            *reason = std::string("the scan's sort failed: ") + cudaGetErrorString(cudaGetLastError()); return false;
        }
        index.resize(keep); score.resize(keep);
        if(!Copy(index.data(), d.ranked, (size_t)keep * sizeof(int), cudaMemcpyDeviceToHost, d.stream) ||
           !Copy(score.data(), d.sorted, (size_t)keep * sizeof(float), cudaMemcpyDeviceToHost, d.stream)) { *reason = "cudaMemcpy failed for the scan's ranking"; return false; }
        return true;
    };
    int g, r;
    // two tracks: the byte profile at G = 4 when the query fits its tiles and its scores a byte
    if(tracks == 2) OneTrackShape(m, g, r);
    const size_t limit = SharedLimit();
    if(tracks == 2 && g == 4 && ByteTiles(profile, m, rows_per[0], rows_per[0] + rows_per[1], r, d.hostbytes)) {
        const int ntiles = (m + 2 * g * r - 1) / (2 * g * r);
        const size_t bytes = d.hostbytes.size();
        if(d.pssmcap * sizeof(half2) < bytes) {
            if(d.pssm) cudaFree(d.pssm);
            d.pssm = nullptr; d.pssmcap = 0;
            if(cudaMalloc((void**)&d.pssm, bytes) != cudaSuccess) { *reason = "cudaMalloc failed for the query profile"; return false; }
            d.pssmcap = (bytes + sizeof(half2) - 1) / sizeof(half2);
        }
        if(!Copy(d.pssm, d.hostbytes.data(), bytes, cudaMemcpyHostToDevice, d.stream)) { *reason = "cudaMemcpy failed for the query profile"; return false; }
        const bool inshared = bytes <= limit;
        const uint2* bp = reinterpret_cast<const uint2*>(d.pssm);
        #define GB(RR, SH) do { cudaFuncSetAttribute(scan_g4b<RR, SH>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)limit); \
            scan_g4b<RR, SH><<<Grid(g, ntiles), THREADS, SH ? bytes : 0, d.stream>>>(bp, ntiles, rows_per[0], rows_per[1], d.words, \
                d.stride, d.offsets, d.lengths, order, count, d.scratch, d.maxn, d.best, positions); } while(0)
        #define GB4(RR) else if(r == RR) { if(inshared) GB(RR, true); else GB(RR, false); }
        if(false) {} GB4(4) GB4(8) GB4(12) GB4(16) GB4(20) GB4(24) GB4(28) GB4(32) GB4(36) GB4(40) GB4(44) GB4(48) GB4(52) GB4(56) GB4(60) GB4(64)
        #undef GB4
        #undef GB
        return rank();
    }
    if(tracks == 1) OneTrackShape(m, g, r);
    else TileShape(m, g, r);
    const int T2 = g * r, T = 2 * T2;
    // padded row stride for one-track tiles, as the kernel's T2P
    const int T2P = tracks == 1 && g == 4 && r % 8 == 0 ? T2 + 4 * g : T2;
    const int ntiles = (m + T - 1) / T;
    int rows = 0;
    for(int k = 0; k < tracks; ++k) rows += rows_per[k];
    const size_t entries = (size_t)rows * ntiles * T2P;
    const bool inshared = entries * sizeof(half2) <= limit;
    // per row and tile, T/2 half2 words (.x position k, .y position k + T/2; -1000 past the query); one-track tiles
    // strided so the kernel's TRACKS == 1, G == 4 load reads contiguous quads
    const bool strided = tracks == 1 && g == 4;
    d.hostpssm.assign(entries, __floats2half2_rn(0.f, 0.f));
    for(int row = 0; row < rows; ++row)
        for(int c = 0; c < ntiles; ++c)
            for(int k = 0; k < T2; ++k) {
                const int px = c * T + k, py = px + T2;
                const float x = px < m? profile[(size_t)row * m + px]: -1000.f;
                const float y = py < m? profile[(size_t)row * m + py]: -1000.f;
                const int at = strided ? ((k % r) / 4 * g + k / r) * 4 + k % 4 : k;
                d.hostpssm[((size_t)row * ntiles + c) * T2P + at] = __floats2half2_rn(x, y);
            }
    if(d.pssmcap < entries) {
        if(d.pssm) cudaFree(d.pssm);
        d.pssm = nullptr; d.pssmcap = 0;
        if(cudaMalloc((void**)&d.pssm, entries * sizeof(half2)) != cudaSuccess) { *reason = "cudaMalloc failed for the query profile"; return false; }
        d.pssmcap = entries;
    }
    if(!Copy(d.pssm, d.hostpssm.data(), entries * sizeof(half2), cudaMemcpyHostToDevice, d.stream)) { *reason = "cudaMemcpy failed for the query profile"; return false; }
    const int a0 = rows_per[0], a1 = tracks > 1? rows_per[1]: 0, a2 = tracks > 2? rows_per[2]: 0;
    const size_t shared = inshared ? entries * sizeof(half2) : 0;
    #define G2S(TR, GG, RR, SH) do { cudaFuncSetAttribute(scan_g2<TR, GG, RR, SH>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)limit); \
        scan_g2<TR, GG, RR, SH><<<Grid(GG, ntiles), THREADS, shared, d.stream>>>(d.pssm, ntiles, a0, a1, a2, d.words, d.stride, d.offsets, d.lengths, order, count, d.scratch, d.maxn, d.best, positions); } while(0)
    #define G2(TR, GG, RR) do { if(inshared) G2S(TR, GG, RR, true); else G2S(TR, GG, RR, false); } while(0)
    #define G2T(TR) do { if(g == 8) G2(TR, 8, 4); else if(g == 16 && r == 4) G2(TR, 16, 4); else if(g == 16) G2(TR, 16, 6); \
        else if(r == 4) G2(TR, 32, 4); else if(r == 6) G2(TR, 32, 6); else G2(TR, 32, 8); } while(0)
    #define G4(RR) else if(r == RR) { G2(1, 4, RR); }
    #define P6S(GG, RR, SH) do { cudaFuncSetAttribute(scan_p6<GG, RR, SH>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)limit); \
        scan_p6<GG, RR, SH><<<Grid(GG, ntiles), THREADS, shared, d.stream>>>(d.pssm, ntiles, a0, a1, a2, d.words, d.stride, d.offsets, d.lengths, order, count, d.scratch, d.maxn, d.best, positions); } while(0)
    #define P6(GG, RR) do { if(inshared) P6S(GG, RR, true); else P6S(GG, RR, false); } while(0)
    #define P4(RR) else if(r == RR) { P6(4, RR); }
    if(d.packed && g == 4) { if(false) {} P4(4) P4(8) P4(12) P4(16) P4(20) P4(24) P4(28) P4(32) P4(36) P4(40) P4(44) P4(48) P4(52) P4(56) P4(60) P4(64) }
    else if(d.packed) { if(g == 8) P6(8, 4); else if(g == 16 && r == 4) P6(16, 4); else if(g == 16) P6(16, 6);
        else if(r == 4) P6(32, 4); else if(r == 6) P6(32, 6); else P6(32, 8); }
    else if(tracks == 1 && g == 4) { if(false) {} G4(4) G4(8) G4(12) G4(16) G4(20) G4(24) G4(28) G4(32) G4(36) G4(40) G4(44) G4(48) G4(52) G4(56) G4(60) G4(64) }
    else if(tracks == 1) G2T(1); else if(tracks == 2) G2T(2); else G2T(3);
    #undef P4
    #undef P6
    #undef P6S
    #undef G4
    #undef G2T
    #undef G2
    #undef G2S
    return rank();
}
