/* Compute coarse scores and traceback on the GPU, then fit query coordinates onto targets. */
#include "cucoarse.cuh"
#include "cuscore.cuh"
#include "cuscore_dev.cuh"
#include "libutil/hostledger.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

constexpr int W = 32;

// a > b in the end cell's order: the higher score, then the lower column, then the lower row (SSW keeps the first
// column whose maximum rises to the best, and in it the first row holding the best)
__device__ __forceinline__ bool Ahead(int h, int j, int i, int bh, int bj, int bi)
{
    return h > bh || (h == bh && (j < bj || (j == bj && i < bi)));
}

// One warp a pair: the local alignment's best cell.
template<bool REV, int NT, bool CT>
__global__ void EndKernel(ScoreBatchDev b, const long long* pairs, const int* qendv, const int* tendv,
                          int* outh, int* outi, int* outj, const int* order, int first, int* spill,
                          const long long* spilloff, int count, int binrows)
{
    constexpr int C = 4;
    extern __shared__ int shared[];
    const short* ms[NT] = {};
    int* own = shared;
    int xi = blockIdx.x, lane = threadIdx.x;
    if constexpr(CT) {
        const int bytes = StageMatrices<NT>(b, (short*)shared, ms);
        xi = blockIdx.x * CUSCORE_CT_WARPS + threadIdx.x / 32;
        lane = threadIdx.x & 31;
        own = shared + bytes / 4 + (threadIdx.x / 32) * 2 * binrows;
        if(xi >= count) return;
    }
    const int x = order[first + xi];
    const long long p = pairs[x];
    const int q = b.pair_query[p], Lq = b.qlen[q];
    const int qe = REV? qendv[x]: 0, te = REV? tendv[x]: 0;
    // a pair with no positive cell has no end (its end indices are the sentinel): nothing to reverse
    const bool none = REV && (qe < 0 || qe >= Lq || te < 0 || te >= b.tlen[p]);
    const int rows = none? 0: (REV? qe + 1: Lq), cols = none? 0: (REV? te + 1: b.tlen[p]);
    const Tracks<NT> tk = TracksOf<NT>(b.prof_aa + b.qprofoff[q], b.prof_3di + b.qprofoff[q], b, b.tseqoff[p]);
    const TracksCT<NT> tc = TracksCTOf<NT>(b.prof_aa + b.qprofoff[q], b, b.tseqoff[p], Lq);
    const int go = b.gap_open, ge = b.gap_extend;
    int* carried = spill? spill + spilloff[x]: own;
    int* Hcol = carried;
    int* Ecol = carried + rows;
    for(int i = lane; i < rows; i += 32) { Hcol[i] = 0; Ecol[i] = 0; }
    int bh = 0, bi = INT_MAX, bj = INT_MAX;
    __syncwarp();
    for(int j0 = 0; j0 < cols; j0 += 32 * C) {
        int Hup[C] = {}, Fup[C] = {}, c[NT][C];
        #pragma unroll
        for(int k = 0; k < C; ++k) {
            const int j = j0 + lane * C + k;
            const int jo = REV? te - j: j;
            #pragma unroll
            for(int t = 0; t < NT; ++t) c[t][k] = CT? (j < cols? tc.t[t][jo] * tc.k[t]: 0): (j < cols? tk.t[t][jo]: 0);
        }
        int Hend = 0, Eend = 0, prevLeft = 0;
        for(int step = 0; step < rows + 31; ++step) {
            const int i = step - lane;
            int Hl = __shfl_up_sync(0xffffffffu, Hend, 1);
            int E = __shfl_up_sync(0xffffffffu, Eend, 1);
            Hend = Eend = 0;
            if(i >= 0 && i < rows && j0 + lane * C < cols) {
                if(lane == 0) { Hl = Hcol[i]; E = Ecol[i]; }
                const int io = REV? qe - i: i;
                int Hd = prevLeft;
                prevLeft = Hl;
                int bias = 0, ql[NT] = {};  // CT: the row's bias and query letters
                if constexpr(CT) {
                    bias = tc.bias[io];
                    #pragma unroll
                    for(int t = 0; t < NT; ++t) ql[t] = tc.q[t][io];
                }
                #pragma unroll
                for(int k = 0; k < C; ++k) {
                    const int j = j0 + lane * C + k;
                    if(j < cols) {
                        E = max(0, max(E - ge, Hl - go));
                        const int F = max(0, max(Fup[k] - ge, Hup[k] - go));
                        int s;
                        if constexpr(CT) {
                            s = bias;
                            #pragma unroll
                            for(int t = 0; t < NT; ++t) s += (int)ms[t][c[t][k] + ql[t]];
                        } else {
                            s = (int)tk.p[0][c[0][k] * Lq + io];
                            #pragma unroll
                            for(int t = 1; t < NT; ++t) s += (int)tk.p[t][c[t][k] * Lq + io];
                        }
                        int H = max(0, Hd + s);
                        H = max(H, max(E, F));
                        Hd = Hup[k]; Hup[k] = H; Fup[k] = F; Hl = H;
                        if(H > 0 && Ahead(H, j, i, bh, bj, bi)) { bh = H; bj = j; bi = i; }
                        if(j == j0 + 32 * C - 1 || j == cols - 1) { Hcol[i] = H; Ecol[i] = E; }
                    }
                }
                Hend = Hl; Eend = E;
            }
        }
        __syncwarp();
    }
    for(int off = 16; off > 0; off >>= 1) {
        const int oh = __shfl_down_sync(0xffffffffu, bh, off);
        const int oj = __shfl_down_sync(0xffffffffu, bj, off);
        const int oi = __shfl_down_sync(0xffffffffu, bi, off);
        if(Ahead(oh, oj, oi, bh, bj, bi)) { bh = oh; bj = oj; bi = oi; }
    }
    if(lane == 0) { outh[x] = bh; outi[x] = bi; outj[x] = bj; }
}

struct Window { int qs, qe, ts, te, score; };

// the positions a row of banded_sw's band holds at band w over a window dlen columns wide
__host__ __device__ __forceinline__ int RowLen(int w, int dlen) { return 2 * w + 1 < dlen? 2 * w + 1: dlen; }

// Within a row F is a max-plus prefix of H without F (exact: gap open >= gap extend, so an F-derived H never opens a
// longer F), then H and the direction codes from the final values.
template<int NT, bool CT>
__device__ int BandedPass(const ScoreBatchDev& b, long long p, const Window& wd, int w, unsigned char* dir, int* rows,
                          const short* const (&ms)[NT])
{
    const int q = b.pair_query[p], Lq = b.qlen[q], go = b.gap_open, ge = b.gap_extend;
    const Tracks<NT> tk = TracksOf<NT>(b.prof_aa + b.qprofoff[q], b.prof_3di + b.qprofoff[q], b, b.tseqoff[p]);
    const TracksCT<NT> tc = TracksCTOf<NT>(b.prof_aa + b.qprofoff[q], b, b.tseqoff[p], Lq);
    const int qlen = wd.qe - wd.qs + 1, dlen = wd.te - wd.ts + 1;
    const int lane = threadIdx.x & 31, L = RowLen(w, dlen), T = (L + 31) / 32, widthd = 2 * w + 1;
    int* Hp = rows; int* Ep = rows + L; int* Hc = rows + 2 * L; int* Ec = rows + 3 * L;
    for(int c = lane; c < L; c += 32) { Hp[c] = 0; Ep[c] = 0; }
    __syncwarp();
    int best = 0, prevbeg = 0;
    for(int i = 0; i < qlen; i++) {
        const int beg = i - w > 0? i - w: 0, end = i + w < dlen - 1? i + w: dlen - 1, nb = end - beg + 1;
        const int slide = i > 0? beg - prevbeg: 0;
        const int io = wd.qs + i;
        int bias = 0;
        const short* mrow[NT] = {};  // CT: the row's bias, each matrix at the row's query letter
        if constexpr(CT) {
            bias = tc.bias[io];
            #pragma unroll
            for(int t = 0; t < NT; ++t) mrow[t] = ms[t] + tc.q[t][io];
        }
        int carry = -ge;  // the prefix of G_k = Htmp_k + k ge from k = -1 (H 0 before the band)
        int lasth = 0, lastf = 0;  // H and F of the position before the tile (c = -1: 0 and 0)
        for(int t = 0; t < T; ++t) {
            const int c = t * 32 + lane, j = beg + c;
            const bool valid = c < nb;
            const int cu = c + slide, cd = cu - 1;
            const int hup = cu < L? Hp[cu]: 0, eup = cu < L? Ep[cu]: 0;
            const int hdg = (cd >= 0 && cd < L)? Hp[cd]: 0;
            const int t1 = i == 0? -go: hup - go, t2 = i == 0? -ge: eup - ge;
            const int e = t1 > t2? t1: t2, de = t1 > t2? 1: 0;
            const int e1 = e > 0? e: 0;
            const int jo = wd.ts + (valid? j: beg);
            int sub;
            if constexpr(CT) {
                sub = bias;
                #pragma unroll
                for(int t = 0; t < NT; ++t) sub += (int)mrow[t][tc.t[t][jo] * tc.k[t]];
            } else {
                sub = (int)tk.p[0][tk.t[0][jo] * Lq + io];
                #pragma unroll
                for(int t = 1; t < NT; ++t) sub += (int)tk.p[t][tk.t[t][jo] * Lq + io];
            }
            const int diag = hdg + sub;
            const int htmp = e1 > diag? e1: diag;
            // exclusive max-plus prefix of G over the row
            int g = valid? htmp + c * ge: INT_MIN / 2, incl = g;
            #pragma unroll
            for(int off = 1; off < 32; off <<= 1) { const int o = __shfl_up_sync(0xffffffffu, incl, off); if(lane >= off && o > incl) incl = o; }
            int excl = __shfl_up_sync(0xffffffffu, incl, 1);
            if(lane == 0) excl = INT_MIN / 2;
            const int m = excl > carry? excl: carry;
            carry = max(carry, __shfl_sync(0xffffffffu, incl, 31));
            const int fa = m - go - (c - 1) * ge, fb = -(c + 1) * ge;
            const int f = fa > fb? fa: fb, f1 = f > 0? f: 0;
            const int temp1 = e1 > f1? e1: f1;
            const int h = temp1 > diag? temp1: diag;
            const int dh = temp1 <= diag? 0: (e1 > f1? 1: 2);
            // F's code from the position before: (H - go > F - ge), c = 0: 0 - go > 0 - ge, false
            int hl = __shfl_up_sync(0xffffffffu, h, 1), fl = __shfl_up_sync(0xffffffffu, f, 1);
            if(lane == 0) { hl = lasth; fl = lastf; }
            const int df = (c > 0 && hl - go > fl - ge)? 1: 0;
            lasth = __shfl_sync(0xffffffffu, h, 31); lastf = __shfl_sync(0xffffffffu, f, 31);
            if(valid) {
                if(h > best) best = h;
                if(dir) dir[(long long)widthd * i + c] = (unsigned char)(de | (df << 1) | (dh << 2));
            }
            if(c < L) { Hc[c] = valid? h: 0; Ec[c] = valid? e: 0; }
        }
        __syncwarp();
        int* tp = Hp; Hp = Hc; Hc = tp; tp = Ep; Ep = Ec; Ec = tp;
        prevbeg = beg;
    }
    for(int off = 16; off > 0; off >>= 1) best = max(best, __shfl_down_sync(0xffffffffu, best, off));
    return __shfl_sync(0xffffffffu, best, 0);
}

// a direction byte's code for state 0 (E), 1 (F) or 2 (H), as banded_sw stores them
__device__ __forceinline__ int DirCode(unsigned char b, int state)
{
    const int ecode = (b & 1)? 3: 2, fcode = (b & 2)? 5: 4;
    if(state == 0) return ecode;
    if(state == 1) return fcode;
    const int h = b >> 2;
    return h == 0? 1: (h == 1? ecode: fcode);
}

// The traceback's buffers, each pair's at its offsets: direction codes, ops, aligned residues; their counts and runs
struct Trace {
    const long long* diroff = nullptr; unsigned char* dirs = nullptr;
    const long long* opoff = nullptr; char* ops = nullptr;
    const long long* matoff = nullptr; int* mq = nullptr; int* mt = nullptr; int* nmat = nullptr;
    int segcap = 0; int* nseg = nullptr; int* seg = nullptr;
    int* ncol = nullptr;  // optional: the backtrace's columns (its ops and the cell (0, 0)'s M)
};


__device__ void Traceback(const Trace& tr, int x, int w, const Window& wd, int Lq, int Lt)
{
    const unsigned char* dir = tr.dirs + tr.diroff[x];
    char* op = tr.ops + tr.opoff[x];
    int* mq = tr.mq + tr.matoff[x]; int* mt = tr.mt + tr.matoff[x];
    int* seg = tr.seg + (long long)x * tr.segcap * 3;
    const int widthd = 2 * w + 1, qlen = wd.qe - wd.qs + 1, dlen = wd.te - wd.ts + 1;
    // the traceback, ops from the end backwards
    int nop = 0, i = qlen - 1, j = dlen - 1, state = 2;
    bool bad = false;
    while(i > 0 || j > 0) {
        const int x0 = i - w > 0? i - w: 0;
        const int code = DirCode(dir[(long long)widthd * i + (j - x0)], state);
        switch(code) {
            case 1: --i; --j; state = 2; op[nop++] = 'M'; break;
            case 2: --i; state = 0; op[nop++] = 'I'; break;
            case 3: --i; state = 2; op[nop++] = 'I'; break;
            case 4: --j; state = 1; op[nop++] = 'D'; break;
            case 5: --j; state = 2; op[nop++] = 'D'; break;
            default: bad = true; i = j = 0; break;
        }
    }
    if(bad) { tr.nmat[x] = -1; tr.nseg[x] = 0; if(tr.ncol) tr.ncol[x] = -1; return; }
    if(tr.ncol) tr.ncol[x] = nop + 1;
    // the forward string: M (the cell (0, 0)), then the ops reversed; its aligned pairs within the chains
    int m = 0, qi = wd.qs, ti = wd.ts, ns = 0, sq0 = 0, st0 = 0, slen = 0;
    for(int k = -1; k < nop; k++) {
        const char c = k < 0? 'M': op[nop - 1 - k];
        if(c == 'M') {
            if(qi >= 0 && ti >= 0 && qi < Lq && ti < Lt) {
                mq[m] = qi; mt[m] = ti; m++;
                if(slen && qi == sq0 + slen && ti == st0 + slen) slen++;
                else {
                    if(slen) { if(ns < tr.segcap) { seg[ns * 3] = sq0; seg[ns * 3 + 1] = st0; seg[ns * 3 + 2] = slen; } ns++; }
                    sq0 = qi; st0 = ti; slen = 1;
                }
            }
            qi++; ti++;
        } else if(c == 'I') qi++;
        else ti++;
    }
    if(slen) { if(ns < tr.segcap) { seg[ns * 3] = sq0; seg[ns * 3 + 1] = st0; seg[ns * 3 + 2] = slen; } ns++; }
    tr.nmat[x] = m; tr.nseg[x] = ns;
}

// the band positions a launch's shared memory holds for a pass's rows: the narrow launch's (16 bytes a position, no
// cost in occupancy at a warp a thread block) and the wide one's; wider rows go to the global scratch
constexpr int kNarrowL = 256, kWideL = 2048;

// A warp a pair, the rows in shared memory while they fit cap positions, else in the pair's scratch (scroff) when there
// is one.
template<int NT, bool CT>
__global__ void BandKernel(ScoreBatchDev b, const long long* pairs, const Window* win, int n, int lo, int cap,
                           const long long* scroff, int* scratch, int* band, Trace tr, const int* order, int first,
                           int count)
{
    extern __shared__ int sm[];
    const short* ms[NT] = {};
    int* own = sm;
    int xi = (int)blockIdx.x;
    if constexpr(CT) {
        const int bytes = StageMatrices<NT>(b, (short*)sm, ms);
        xi = (int)blockIdx.x * CUSCORE_CT_WARPS + (int)threadIdx.x / 32;
        own = sm + bytes / 4 + (threadIdx.x / 32) * 4 * cap;
        if(xi >= count) return;
    }
    const bool first_lane = CT? (threadIdx.x & 31) == 0: threadIdx.x == 0;
    const int x = order? order[first + xi]: xi;
    if(x >= n) return;
    const long long p = pairs[x];
    const Window wd = win[x];
    const int qlen = wd.qe - wd.qs + 1, dlen = wd.te - wd.ts + 1;
    auto rows = [&](int w) { return RowLen(w, dlen) <= cap? own: (scratch? scratch + scroff[x]: nullptr); };
    if(tr.dirs) {
        const int w = band[x];
        if(RowLen(w, dlen) <= lo || !rows(w)) return;
        BandedPass<NT, CT>(b, p, wd, w, tr.dirs + tr.diroff[x], rows(w), ms);
        __syncwarp();
        if(first_lane) Traceback(tr, x, w, wd, b.qlen[b.pair_query[p]], b.tlen[p]);
        return;
    }
    if(band[x] > 0) return;
    const int top = 2 * (qlen > dlen? qlen: dlen) + 2;
    int w = band[x] < 0? -band[x]: abs(dlen - qlen) + 1;
    for(;;) {
        if(!rows(w)) { w = -w; break; }
        if(BandedPass<NT, CT>(b, p, wd, w, nullptr, rows(w), ms) >= wd.score || w >= top) break;
        w *= 2;
    }
    __syncwarp();  // every lane has read band[x]
    if(first_lane) band[x] = w;
}


__device__ void Jacobi3(double A[9], double w[3], double V[9])
{
    for(int i = 0; i < 9; ++i) V[i] = (i % 4 == 0)? 1.0: 0.0;
    for(int sweep = 0; sweep < 50; ++sweep) {
        const double off = fabs(A[1]) + fabs(A[2]) + fabs(A[5]);
        if(off < 1e-15) break;
        for(int p = 0; p < 3; ++p) for(int q = p + 1; q < 3; ++q) {
            const double apq = A[p * 3 + q];
            if(fabs(apq) < 1e-300) continue;
            const double theta = (A[q * 3 + q] - A[p * 3 + p]) / (2 * apq);
            const double t = (theta >= 0? 1.0: -1.0) / (fabs(theta) + sqrt(theta * theta + 1));
            const double c = 1 / sqrt(t * t + 1), s = t * c;
            for(int k = 0; k < 3; ++k) { const double akp = A[k * 3 + p], akq = A[k * 3 + q]; A[k * 3 + p] = c * akp - s * akq; A[k * 3 + q] = s * akp + c * akq; }
            for(int k = 0; k < 3; ++k) { const double apk = A[p * 3 + k], aqk = A[q * 3 + k]; A[p * 3 + k] = c * apk - s * aqk; A[q * 3 + k] = s * apk + c * aqk; }
            for(int k = 0; k < 3; ++k) { const double vkp = V[k * 3 + p], vkq = V[k * 3 + q]; V[k * 3 + p] = c * vkp - s * vkq; V[k * 3 + q] = s * vkp + c * vkq; }
        }
    }
    for(int i = 0; i < 3; ++i) w[i] = A[i * 3 + i];
}


__device__ bool Fit(const float* qx, const float* qy, const float* qz, const float* tx, const float* ty, const float* tz,
                    const int* mq, const int* mt, int n, double R[9], double t[3])
{
    if(n < 3) return false;
    double pc[3] = {0, 0, 0}, qc[3] = {0, 0, 0};
    for(int i = 0; i < n; ++i) {
        const double P[3] = {qx[mq[i]], qy[mq[i]], qz[mq[i]]}, Q[3] = {tx[mt[i]], ty[mt[i]], tz[mt[i]]};
        for(int k = 0; k < 3; ++k) { pc[k] += P[k]; qc[k] += Q[k]; }
    }
    for(int k = 0; k < 3; ++k) { pc[k] /= n; qc[k] /= n; }
    double H[9] = {0};
    for(int i = 0; i < n; ++i) {
        const double P[3] = {qx[mq[i]], qy[mq[i]], qz[mq[i]]}, Q[3] = {tx[mt[i]], ty[mt[i]], tz[mt[i]]};
        for(int a = 0; a < 3; ++a) for(int b = 0; b < 3; ++b) H[a * 3 + b] += (P[a] - pc[a]) * (Q[b] - qc[b]);
    }
    double HtH[9] = {0};
    for(int a = 0; a < 3; ++a) for(int b = 0; b < 3; ++b) for(int k = 0; k < 3; ++k) HtH[a * 3 + b] += H[k * 3 + a] * H[k * 3 + b];
    double w[3], V[9];
    Jacobi3(HtH, w, V);
    int ord[3] = {0, 1, 2};
    for(int i = 0; i < 3; ++i) for(int j = i + 1; j < 3; ++j) if(w[ord[j]] > w[ord[i]]) { const int s = ord[i]; ord[i] = ord[j]; ord[j] = s; }
    double S[3], Vs[9], U[9];
    for(int c = 0; c < 3; ++c) {
        S[c] = sqrt(fmax(0.0, w[ord[c]]));
        for(int r = 0; r < 3; ++r) Vs[r * 3 + c] = V[r * 3 + ord[c]];
    }
    if(S[1] < 1e-9) return false;
    for(int c = 0; c < 2; ++c)
        for(int r = 0; r < 3; ++r) {
            double v = 0;
            for(int k = 0; k < 3; ++k) v += H[r * 3 + k] * Vs[k * 3 + c];
            U[r * 3 + c] = v / S[c];
        }
    U[0 * 3 + 2] = U[1 * 3 + 0] * U[2 * 3 + 1] - U[2 * 3 + 0] * U[1 * 3 + 1];
    U[1 * 3 + 2] = U[2 * 3 + 0] * U[0 * 3 + 1] - U[0 * 3 + 0] * U[2 * 3 + 1];
    U[2 * 3 + 2] = U[0 * 3 + 0] * U[1 * 3 + 1] - U[1 * 3 + 0] * U[0 * 3 + 1];
    double VUt[9] = {0};
    for(int a = 0; a < 3; ++a) for(int b = 0; b < 3; ++b) for(int k = 0; k < 3; ++k) VUt[a * 3 + b] += Vs[a * 3 + k] * U[b * 3 + k];
    const double det = VUt[0] * (VUt[4] * VUt[8] - VUt[5] * VUt[7]) - VUt[1] * (VUt[3] * VUt[8] - VUt[5] * VUt[6]) + VUt[2] * (VUt[3] * VUt[7] - VUt[4] * VUt[6]);
    const double d = det < 0? -1.0: 1.0;
    for(int a = 0; a < 3; ++a) for(int b = 0; b < 3; ++b) {
        double v = 0;
        for(int k = 0; k < 3; ++k) v += Vs[a * 3 + k] * (k == 2? d: 1.0) * U[b * 3 + k];
        R[a * 3 + b] = v;
    }
    for(int a = 0; a < 3; ++a) { t[a] = qc[a]; for(int k = 0; k < 3; ++k) t[a] -= R[a * 3 + k] * pc[k]; }
    return true;
}

// X: the target's aligned CA, Y: the query's, x, y and z runs of m in turn, in the alignment's order; the superposition
// carries X onto Y as KabschFast does.

__device__ __forceinline__ float FM(float a, float b) { return __fmul_rn(a, b); }
__device__ __forceinline__ float FA(float a, float b) { return __fadd_rn(a, b); }
__device__ __forceinline__ float FS(float a, float b) { return __fsub_rn(a, b); }
__device__ __forceinline__ double DM(double a, double b) { return __dmul_rn(a, b); }
__device__ __forceinline__ double DA(double a, double b) { return __dadd_rn(a, b); }
__device__ __forceinline__ double DS(double a, double b) { return __dsub_rn(a, b); }

__device__ __forceinline__ double WarpSum(double v)
{
    for(int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

// rmatrix<double> (Kabsch.h): the rotation of Theobald's quaternion for eigenvalue ev of the correlation r
__device__ void RMatrix(double ev, const double r[9], double u[9])
{
    double a00 = DA(DA(r[0], r[4]), r[8]), a01 = DS(r[5], r[7]), a02 = DS(r[6], r[2]), a03 = DS(r[1], r[3]);
    double a11 = DS(DS(r[0], r[4]), r[8]), a12 = DA(r[1], r[3]), a13 = DA(r[6], r[2]);
    double a22 = DS(DA(-r[0], r[4]), r[8]), a23 = DA(r[5], r[7]), a33 = DA(DS(-r[0], r[4]), r[8]);
    a00 = DS(a00, ev); a11 = DS(a11, ev); a22 = DS(a22, ev); a33 = DS(a33, ev);
    (void)a00;
    const double a2233_3223 = DS(DM(a22, a33), DM(a23, a23)), a1233_3123 = DS(DM(a12, a33), DM(a13, a23));
    const double a1223_3122 = DS(DM(a12, a23), DM(a13, a22)), a0232_3022 = DS(DM(a02, a23), DM(a03, a22));
    const double a0233_3023 = DS(DM(a02, a33), DM(a03, a23)), a0231_3021 = DS(DM(a02, a13), DM(a03, a12));
    const double q[4] = {
        DA(DS(DM(a11, a2233_3223), DM(a12, a1233_3123)), DM(a13, a1223_3122)),
        DS(DA(DM(-a01, a2233_3223), DM(a12, a0233_3023)), DM(a13, a0232_3022)),
        DA(DS(DM(a01, a1233_3123), DM(a11, a0233_3023)), DM(a13, a0231_3021)),
        DS(DA(DM(-a01, a1223_3122), DM(a11, a0232_3022)), DM(a12, a0231_3021))};
    const double inv = __ddiv_rn(1.0, DA(DA(DA(DM(q[0], q[0]), DM(q[1], q[1])), DM(q[2], q[2])), DM(q[3], q[3])));
    const double aj = DM(DM(q[0], q[0]), inv), xj = DM(DM(q[1], q[1]), inv), yj = DM(DM(q[2], q[2]), inv);
    const double zj = DM(DM(q[3], q[3]), inv), xy = DM(DM(q[1], q[2]), inv), az = DM(DM(q[0], q[3]), inv);
    const double zx = DM(DM(q[3], q[1]), inv), ay = DM(DM(q[0], q[2]), inv), yz = DM(DM(q[2], q[3]), inv);
    const double ax = DM(DM(q[0], q[1]), inv);
    u[0] = DS(DS(DA(aj, xj), yj), zj); u[1] = DM(2.0, DA(xy, az)); u[2] = DM(2.0, DS(zx, ay));
    u[3] = DM(2.0, DS(xy, az)); u[4] = DS(DA(DS(aj, xj), yj), zj); u[5] = DM(2.0, DA(yz, ax));
    u[6] = DM(2.0, DA(zx, ay)); u[7] = DM(2.0, DS(yz, ax)); u[8] = DA(DS(DS(aj, xj), yj), zj);
}

// TM-align's Kabsch (Kabsch.h, mode 2
__device__ void KabschTM(const float* X, const float* Y, int m, const int* pos, int first, int n, float uo[9], float to[3])
{
    double u[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}, a[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}, b[3][3] = {};
    double t[3] = {0, 0, 0};
    auto out = [&]() {
        for(int i = 0; i < 3; i++) { to[i] = (float)t[i]; for(int j = 0; j < 3; j++) uo[i * 3 + j] = (float)u[i][j]; }
    };
    if(n < 1) { out(); return; }
    float s1f[3] = {0, 0, 0}, s2f[3] = {0, 0, 0}, sf[3][3] = {};
    for(int i = 0; i < n; i++) {
        const int k = pos? pos[i]: first + i;
        const float c1[3] = {X[k], X[m + k], X[2 * m + k]}, c2[3] = {Y[k], Y[m + k], Y[2 * m + k]};
        for(int c = 0; c < 3; c++) { s1f[c] = FA(s1f[c], c1[c]); s2f[c] = FA(s2f[c], c2[c]); }
        for(int j = 0; j < 3; j++) for(int c = 0; c < 3; c++) sf[c][j] = FA(sf[c][j], FM(c1[c], c2[j]));
    }
    const double dn = n;
    double s1[3], s2[3], xc[3], yc[3], r[3][3];
    for(int i = 0; i < 3; i++) { s1[i] = s1f[i]; s2[i] = s2f[i]; xc[i] = __ddiv_rn(s1[i], dn); yc[i] = __ddiv_rn(s2[i], dn); }
    for(int j = 0; j < 3; j++)
        for(int c = 0; c < 3; c++) r[j][c] = DS((double)sf[c][j], __ddiv_rn(DM(s1[c], s2[j]), dn));
    double det = DA(DS(DM(r[0][0], DS(DM(r[1][1], r[2][2]), DM(r[1][2], r[2][1]))),
                       DM(r[0][1], DS(DM(r[1][0], r[2][2]), DM(r[1][2], r[2][0])))),
                    DM(r[0][2], DS(DM(r[1][0], r[2][1]), DM(r[1][1], r[2][0]))));
    double rr[6];
    for(int j = 0, q = 0; j < 3; j++)
        for(int i = 0; i <= j; i++, q++) rr[q] = DA(DA(DM(r[0][i], r[0][j]), DM(r[1][i], r[1][j])), DM(r[2][i], r[2][j]));
    const double spur = __ddiv_rn(DA(DA(rr[0], rr[2]), rr[5]), 3.0);
    const double cof = __ddiv_rn(DS(DA(DS(DA(DS(DM(rr[2], rr[5]), DM(rr[4], rr[4])), DM(rr[0], rr[5])), DM(rr[3], rr[3])),
                                       DM(rr[0], rr[2])), DM(rr[1], rr[1])), 3.0);
    det = DM(det, det);
    double e[3] = {spur, spur, spur};
    const double epsilon = 0.00000001, tol = 0.01;
    const int ip[] = {0, 1, 3, 1, 2, 4, 3, 4, 5}, ip2312[] = {1, 2, 0, 1};
    bool afailed = false, bfailed = false;
    if(!(spur > 0)) { out(); return; }
    double d = DM(spur, spur);
    const double h = DS(d, cof);
    const double g = DS(__ddiv_rn(DS(DM(spur, cof), det), 2.0), DM(spur, h));
    if(h > 0) {
        const double sqrth = sqrt(h);
        d = DS(DM(DM(h, h), h), DM(g, g));
        if(d < 0.0) d = 0.0;
        d = __ddiv_rn(atan2(sqrt(d), -g), 3.0);
        const double cth = DM(sqrth, cos(d)), sth = DM(DM(sqrth, 1.73205080756888), sin(d));
        e[0] = DA(DA(spur, cth), cth); e[1] = DA(DS(spur, cth), sth); e[2] = DS(DS(spur, cth), sth);
        for(int l = 0; l < 3; l += 2) {
            d = e[l];
            double ss[6];
            ss[0] = DS(DM(DS(d, rr[2]), DS(d, rr[5])), DM(rr[4], rr[4]));
            ss[1] = DA(DM(DS(d, rr[5]), rr[1]), DM(rr[3], rr[4]));
            ss[2] = DS(DM(DS(d, rr[0]), DS(d, rr[5])), DM(rr[3], rr[3]));
            ss[3] = DA(DM(DS(d, rr[2]), rr[3]), DM(rr[1], rr[4]));
            ss[4] = DA(DM(DS(d, rr[0]), rr[4]), DM(rr[1], rr[3]));
            ss[5] = DS(DM(DS(d, rr[0]), DS(d, rr[2])), DM(rr[1], rr[1]));
            for(int k = 0; k < 6; k++) if(fabsf((float)ss[k]) <= epsilon) ss[k] = 0.0;
            int j;
            if(fabsf((float)ss[0]) >= fabs(ss[2])) j = fabsf((float)ss[0]) < fabs(ss[5])? 2: 0;
            else if(fabsf((float)ss[2]) >= fabsf((float)ss[5])) j = 1;
            else j = 2;
            d = 0.0;
            j = 3 * j;
            for(int i = 0; i < 3; i++) { const int k = ip[i + j]; a[i][l] = ss[k]; d = DA(d, DM(ss[k], ss[k])); }
            d = d > epsilon? __ddiv_rn(1.0, sqrt(d)): 0.0;
            for(int i = 0; i < 3; i++) a[i][l] = DM(a[i][l], d);
        }
        d = DA(DA(DM(a[0][0], a[0][2]), DM(a[1][0], a[1][2])), DM(a[2][0], a[2][2]));
        int m1, mm;
        if(DS(e[0], e[1]) > DS(e[1], e[2])) { m1 = 2; mm = 0; } else { m1 = 0; mm = 2; }
        double p = 0;
        for(int i = 0; i < 3; i++) { a[i][m1] = DS(a[i][m1], DM(d, a[i][mm])); p = DA(p, DM(a[i][m1], a[i][m1])); }
        if(p <= tol) {
            int j = 0;
            p = 1.0;
            for(int i = 0; i < 3; i++) { if(p < fabs(a[i][mm])) continue; p = fabs(a[i][mm]); j = i; }
            const int k = ip2312[j], l = ip2312[j + 1];
            p = sqrt(DA(DM(a[k][mm], a[k][mm]), DM(a[l][mm], a[l][mm])));
            if(p > tol) { a[j][m1] = 0.0; a[k][m1] = __ddiv_rn(-a[l][mm], p); a[l][m1] = __ddiv_rn(a[k][mm], p); }
            else afailed = true;
        } else {
            p = __ddiv_rn(1.0, sqrt(p));
            for(int i = 0; i < 3; i++) a[i][m1] = DM(a[i][m1], p);
        }
        if(!afailed) {
            a[0][1] = DS(DM(a[1][2], a[2][0]), DM(a[1][0], a[2][2]));
            a[1][1] = DS(DM(a[2][2], a[0][0]), DM(a[2][0], a[0][2]));
            a[2][1] = DS(DM(a[0][2], a[1][0]), DM(a[0][0], a[1][2]));
        }
    }
    if(!afailed) {
        for(int l = 0; l < 2; l++) {
            d = 0.0;
            for(int i = 0; i < 3; i++) {
                b[i][l] = DA(DA(DM(r[i][0], a[0][l]), DM(r[i][1], a[1][l])), DM(r[i][2], a[2][l]));
                d = DA(d, DM(b[i][l], b[i][l]));
            }
            d = d > epsilon? __ddiv_rn(1.0, sqrt(d)): 0.0;
            for(int i = 0; i < 3; i++) b[i][l] = DM(b[i][l], d);
        }
        d = DA(DA(DM(b[0][0], b[0][1]), DM(b[1][0], b[1][1])), DM(b[2][0], b[2][1]));
        double p = 0.0;
        for(int i = 0; i < 3; i++) { b[i][1] = DS(b[i][1], DM(d, b[i][0])); p = DA(p, DM(b[i][1], b[i][1])); }
        if(p <= tol) {
            int j = 0;
            p = 1.0;
            for(int i = 0; i < 3; i++) { if(p < fabs(b[i][0])) continue; p = fabs(b[i][0]); j = i; }
            const int k = ip2312[j], l = ip2312[j + 1];
            p = sqrt(DA(DM(b[k][0], b[k][0]), DM(b[l][0], b[l][0])));
            if(p > tol) { b[j][1] = 0.0; b[k][1] = __ddiv_rn(-b[l][0], p); b[l][1] = __ddiv_rn(b[k][0], p); }
            else bfailed = true;
        } else {
            p = __ddiv_rn(1.0, sqrt(p));
            for(int i = 0; i < 3; i++) b[i][1] = DM(b[i][1], p);
        }
        if(!bfailed) {
            b[0][2] = DS(DM(b[1][0], b[2][1]), DM(b[1][1], b[2][0]));
            b[1][2] = DS(DM(b[2][0], b[0][1]), DM(b[2][1], b[0][0]));
            b[2][2] = DS(DM(b[0][0], b[1][1]), DM(b[0][1], b[1][0]));
            for(int i = 0; i < 3; i++)
                for(int j = 0; j < 3; j++)
                    u[i][j] = DA(DA(DM(b[i][0], a[j][0]), DM(b[i][1], a[j][1])), DM(b[i][2], a[j][2]));
        }
        for(int i = 0; i < 3; i++) t[i] = DS(DS(DS(yc[i], DM(u[i][0], xc[0])), DM(u[i][1], xc[1])), DM(u[i][2], xc[2]));
    }
    out();
}

// KabschFast (kabsch_quat_soa_avx's rmsd_uncentered_avx, Kabsch.h) of the n pairs at positions pos[0..n) (or
// first..first+n with pos null) of X onto Y: u row-major and t as KabschFast returns them.
__device__ void KabschFast(const float* X, const float* Y, int m, const int* pos, int first, int n, float u[9], float t[3])
{
    const int lane = threadIdx.x & 31;
    float acc[2] = {0.0f, 0.0f};
    for(int h = 0; h < 2; h++) {
        const int c = lane + 32 * h;
        if(c >= 60) break;
        const int qi = c >> 2, j = c & 3;
        float s = 0.0f;
        for(int p = j; p < n; p += 4) {
            const int k = pos? pos[p]: first + p;
            float v;
            if(qi < 3) v = X[qi * m + k];
            else if(qi < 6) v = Y[(qi - 3) * m + k];
            else v = FM(X[((qi - 6) / 3) * m + k], Y[((qi - 6) % 3) * m + k]);
            s = FA(s, v);
        }
        acc[h] = s;
    }
    float sum[15];
    for(int qi = 0; qi < 15; qi++) {
        float a[4];
        for(int j = 0; j < 4; j++) {
            const int c = 4 * qi + j;
            a[j] = __shfl_sync(0xffffffffu, acc[c >> 5], c & 31);
        }
        sum[qi] = FA(FA(a[0], a[1]), FA(a[2], a[3]));
    }
    // the centres (sums times 1/n) and the centred correlation r[a][b] = sum x_a y_b - (s1_a / n) s2_b
    const float inv = __fdiv_rn(1.0f, (float)n);
    const float c1[3] = {FM(sum[0], inv), FM(sum[1], inv), FM(sum[2], inv)};
    const float c2[3] = {FM(sum[3], inv), FM(sum[4], inv), FM(sum[5], inv)};
    const float* s2 = sum + 3;
    float r[9];
    r[0] = FS(sum[6], FM(c1[0], s2[0])); r[1] = FS(sum[7], FM(c1[0], s2[1])); r[2] = FS(sum[8], FM(c1[0], s2[2]));
    r[3] = FS(sum[9], FM(c1[1], s2[0])); r[4] = FS(sum[10], FM(c1[1], s2[1])); r[5] = FS(sum[11], FM(c2[2], sum[1]));
    r[6] = FS(sum[12], FM(c2[0], sum[2])); r[7] = FS(sum[13], FM(c2[1], sum[2])); r[8] = FS(sum[14], FM(c2[2], sum[2]));
    // r^T r's entries and the determinant, its hadds' order
    const float xx = r[0], xy = r[1], xz = r[2], yx = r[3], yy = r[4], yz = r[5], zx = r[6], zy = r[7], zz = r[8];
    const float d1 = FM(xx, FS(FM(yy, zz), FM(zy, yz))), d2 = FM(xy, FS(FM(yz, zx), FM(zz, yx)));
    const float d3 = FM(xz, FS(FM(yx, zy), FM(zx, yy)));
    const double det = (double)FA(d1, FA(d2, d3));
    const double rr[6] = {(double)FA(FM(xx, xx), FA(FM(xy, xy), FM(xz, xz))),
                          (double)FA(FM(xx, yx), FA(FM(xy, yy), FM(xz, yz))),
                          (double)FA(FM(yx, yx), FA(FM(yy, yy), FM(yz, yz))),
                          (double)FA(FM(xx, zx), FA(FM(xy, zy), FM(xz, zz))),
                          (double)FA(FM(zx, yx), FA(FM(zy, yy), FM(zz, yz))),
                          (double)FA(FM(zx, zx), FA(FM(zy, zy), FM(zz, zz)))};
    const double inv3 = 1.0 / 3.0, detsq = DM(det, det);
    const double spur = DM(DA(DA(rr[0], rr[2]), rr[5]), inv3);
    const double cof = DM(DS(DA(DS(DA(DS(DM(rr[2], rr[5]), DM(rr[4], rr[4])), DM(rr[0], rr[5])), DM(rr[3], rr[3])),
                                DM(rr[0], rr[2])), DM(rr[1], rr[1])), inv3);
    double e[3] = {spur, spur, spur};
    const double h = spur > 0? DS(DM(spur, spur), cof): -1.0;
    if(h > 0) {
        const double g = DS(DM(DS(DM(spur, cof), detsq), 0.5), DM(spur, h));
        const double sqrth = sqrt(h);
        double d = DS(DM(DM(h, h), h), DM(g, g));
        d = d < 0? DM(atan2(0.0, -g), inv3): DM(atan2(sqrt(d), -g), inv3);
        const double cth = DM(sqrth, cos(d)), sth = DM(DM(sqrth, 1.732050807568877), sin(d));
        e[0] = DA(e[0], DA(cth, cth)); e[1] = DA(e[1], DA(-cth, sth)); e[2] = DA(e[2], DS(-cth, sth));
    }
    for(int i = 0; i < 3; i++) e[i] = e[i] < 0? 0: sqrt(e[i]);
    const double ev = det < 0? DS(DA(e[0], e[1]), e[2]): DA(DA(e[0], e[1]), e[2]);
    double mr[9], rot[9];
    for(int i = 0; i < 9; i++) mr[i] = (double)r[i];
    RMatrix(ev, mr, rot);
    bool nan = false;  // KabschFast tests its float rotation for NaN (an infinite entry it keeps)
    for(int i = 0; i < 9; i++) nan = nan || isnan((float)rot[i]);
    if(!nan) {
        // KabschFast's u is rmatrix's transposed; t = c2 - u c1 as R34v4_sse3 sums it
        for(int a = 0; a < 3; a++) for(int b = 0; b < 3; b++) u[a * 3 + b] = (float)rot[b * 3 + a];
        for(int a = 0; a < 3; a++)
            t[a] = FA(FA(FM((float)-rot[a], c1[0]), FM((float)-rot[3 + a], c1[1])), FA(FM((float)-rot[6 + a], c1[2]), c2[a]));
        return;
    }
    KabschTM(X, Y, m, pos, first, n, u, t);
}

// Pair k's squared distance under (u, t): do_rotation's and score_fun8's float arithmetic.
__device__ __forceinline__ float Dist2(const float* X, const float* Y, int m, int k, const float u[9], const float t[3])
{
    const float x = X[k], y = X[m + k], z = X[2 * m + k];
    const float dx = FS(FA(t[0], FA(FA(FM(u[0], x), FM(u[1], y)), FM(u[2], z))), Y[k]);
    const float dy = FS(FA(t[1], FA(FA(FM(u[3], x), FM(u[4], y)), FM(u[5], z))), Y[m + k]);
    const float dz = FS(FA(t[2], FA(FA(FM(u[6], x), FM(u[7], y)), FM(u[8], z))), Y[2 * m + k]);
    return FA(FA(FM(dx, dx), FM(dy, dy)), FM(dz, dz));
}

// score_fun8 under (u, t)
__device__ int ScoreFun8(const float* X, const float* Y, int m, const float u[9], const float t[3], float d, float d8,
                         float d0, int* pos, float* score)
{
    const int lane = threadIdx.x & 31;
    const unsigned below = (1u << lane) - 1;
    const float d02 = FM(d0, d0), d8cut = FM(d8, d8);
    float dcut = FM(d, d);
    double sum = 0;
    int n = 0;
    __syncwarp();  // every lane done reading pos's last contents
    for(int base = 0; base < m; base += 32) {
        const int k = base + lane;
        bool in = false;
        if(k < m) {
            const float di = Dist2(X, Y, m, k, u, t);
            if(di < d8cut) sum += __fdiv_rn(1.0f, FA(1.0f, __fdiv_rn(di, d02)));
            in = di < dcut;
        }
        const unsigned b = __ballot_sync(0xffffffffu, in);
        if(in) pos[n + __popc(b & below)] = k;
        n += __popc(b);
    }
    sum = WarpSum(sum);
    for(int inc = 1; n < 3 && m > 3; inc++) {
        const double dinc = d + inc * 0.5;
        dcut = (float)(dinc * dinc);
        n = 0;
        for(int base = 0; base < m; base += 32) {
            const int k = base + lane;
            const bool in = k < m && Dist2(X, Y, m, k, u, t) < dcut;
            const unsigned b = __ballot_sync(0xffffffffu, in);
            if(in) pos[n + __popc(b & below)] = k;
            n += __popc(b);
        }
    }
    __syncwarp();  // pos written before any lane reads it
    *score = __fdiv_rn((float)sum, (float)m);
    return n;
}

// Its fragments, as (start, length) for a correspondence of m pairs, in its order.
void TmFragments(int m, std::vector<int>& start, std::vector<int>& length)
{
    int Lini[6], ninit = 0, i;
    const int Lmin = m < 4? m: 4;
    for(i = 0; i < 5; i++) {
        ninit++;
        Lini[i] = (int)(m / pow(2.0, (double)i));
        if(Lini[i] <= Lmin) { Lini[i] = Lmin; break; }
    }
    if(i == 5) { ninit++; Lini[i] = Lmin; }
    start.clear(); length.clear();
    for(int f = 0; f < ninit; f++) {
        const int Lf = Lini[f], iLmax = m - Lf;
        for(int s = 0;;) {
            start.push_back(s); length.push_back(Lf);
            if(s < iLmax) { s += 40; if(s > iLmax) s = iLmax; }
            else break;
        }
    }
}

// One trajectory of TMscore8_search_standard (the fragment [s, s + Lf)): its best score (score_fun8's, over m). cur,
// nxt: two position lists of m.
__device__ float Trajectory(const float* X, const float* Y, int m, int s, int Lf, float dsearch, float d8, float d0,
                            int* cur, int* nxt)
{
    float best = -1, u[9], t[3], score;
    KabschFast(X, Y, m, nullptr, s, Lf, u, t);
    int ncut = ScoreFun8(X, Y, m, u, t, FS(dsearch, 1.0f), d8, d0, cur, &score);
    if(score > best) best = score;
    for(int it = 0; it < 20; it++) {
        KabschFast(X, Y, m, cur, 0, ncut, u, t);
        const int nn = ScoreFun8(X, Y, m, u, t, FA(dsearch, 1.0f), d8, d0, nxt, &score);
        if(score > best) best = score;
        bool same = nn == ncut;
        if(same) {
            int differ = 0;
            for(int k = (int)(threadIdx.x & 31); k < nn; k += 32) differ |= cur[k] != nxt[k];
            same = !__any_sync(0xffffffffu, differ);
        }
        int* sw = cur; cur = nxt; nxt = sw;
        ncut = nn;
        if(same) break;
    }
    return best;
}

// The search's parameters for normalisation length L (computeAppoximateTMscore)
void TmParameters(int L, int variant, float* dsearch, float* d8, float* d0)
{
    const float Lnorm = (float)L;
    auto d0of = [Lnorm]() {
        volatile double root = pow(Lnorm * 1.0 - 15, 1.0 / 3);
        volatile double scaled = 1.24 * root;
        return scaled - 1.8;
    };
    volatile double power = pow(Lnorm * 1.0, 0.3);
    volatile double scaled = 1.5 * power;
    *d8 = (float)(scaled + 3.5);
    if(variant == 0) {
        float d = Lnorm > 21? (float)d0of(): 0.5f;
        if(d < 0.5f) d = 0.5f;
        *dsearch = *d0 = d;
        return;
    }
    float d = Lnorm <= 19? 0.168f: (float)d0of();
    d = (float)(d + 0.8);
    float ds = d;
    if(ds > 8) ds = 8;
    if(ds < 4.5f) ds = 4.5f;
    *dsearch = ds; *d0 = d;
}

// A warp a searched pair: its aligned CA gathered into its scratch (X then Y, 6 floats an aligned pair at 6 matoff).
__global__ void TmGatherKernel(ScoreBatchDev b, const long long* pairs, const int* which, int n, const float* qxyz,
                               const long long* qoff, const float* txyz, const long long* toff, Trace tr, float* scratch)
{
    const int y = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x & 31;
    if(y >= n) return;
    const int x = which[y];
    const long long p = pairs[x];
    const int Lq = b.qlen[b.pair_query[p]], Lt = b.tlen[p], m = tr.nmat[x];
    const int* oq = tr.mq + tr.matoff[x]; const int* ot = tr.mt + tr.matoff[x];
    const float* qx = qxyz + qoff[x]; const float* tx = txyz + toff[x];
    float* X = scratch + 6 * tr.matoff[x];
    float* Y = X + 3 * m;
    for(int k = lane; k < m; k += 32)
        for(int c = 0; c < 3; c++) { X[c * m + k] = tx[c * Lt + ot[k]]; Y[c * m + k] = qx[c * Lq + oq[k]]; }
}

// A trajectory a block (a warp), the blocks taking the tasks in turn
struct TmTask { int x, kind, start, length; float dsearch, d8, d0; };
__global__ void TmTaskKernel(Trace tr, const float* scratch, const TmTask* tasks, int ntasks, unsigned* best,
                             int* glists, int listcap)
{
    extern __shared__ int slists[];
    int* lists = glists? glists + 2 * (size_t)listcap * blockIdx.x: slists;
    for(int k = blockIdx.x; k < ntasks; k += gridDim.x) {
        const TmTask task = tasks[k];
        const int x = task.x, m = tr.nmat[x];
        const float* X = scratch + 6 * tr.matoff[x];
        const float* Y = X + 3 * m;
        const float score = Trajectory(X, Y, m, task.start, task.length, task.dsearch, task.d8, task.d0, lists,
                                       lists + m);
        if(threadIdx.x == 0 && score >= 0) atomicMax(best + 4 * x + task.kind, __float_as_uint(score));
    }
}

// The device's opt-in shared memory a block.
int SharedOptin()
{
    int dev = 0, bytes = 0;
    if(cudaGetDevice(&dev) != cudaSuccess ||
       cudaDeviceGetAttribute(&bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
        cudaGetLastError();
        bytes = 48 * 1024;
    }
    return bytes;
}

// The rows a pass keeps in a block's shared memory at most (two ints a row; EndKernel's carried column, TmTaskKernel's
// two lists): the device's opt-in limit. Longer ones go to global memory.
int SharedRows() { return SharedOptin() / (2 * (int)sizeof(int)); }

// The start kernels' blocks on the tracks path (CT)
struct StartLayout { int warps = 1, matbytes = 0, rows = 0, widecap = 0; };
template<int NT, bool CT>
StartLayout StartLayoutOf(const ScoreActive* act)
{
    StartLayout l;
    if(!CT) { l.rows = SharedRows(); l.widecap = kWideL; return l; }
    l.warps = CUSCORE_CT_WARPS;
    l.matbytes = (int)ScoreMatrixBytes(act->d.tsize, NT);
    const int left = std::max(0, SharedOptin() - l.matbytes);
    l.rows = left / (l.warps * 2 * (int)sizeof(int));
    l.widecap = std::min(kWideL, left / (l.warps * 16));
    return l;
}

__device__ double TmD0(int L) { return fmax(0.5, 1.24 * cbrt(L - 15.0) - 1.8); }

// One thread a pair
__global__ void FitKernel(ScoreBatchDev b, const long long* pairs, int n, const float* qxyz, const long long* qoff,
                          const float* txyz, const long long* toff, Trace tr, char* status, float* fit)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    if(x >= n) return;
    const long long p = pairs[x];
    const int L = b.qlen[b.pair_query[p]], Lt = b.tlen[p];
    const float* qx = qxyz + qoff[x]; const float* qy = qx + L; const float* qz = qy + L;
    const float* tx = txyz + toff[x]; const float* ty = tx + Lt; const float* tz = ty + Lt;
    const int m = tr.nmat[x];
    if(m < 0) { status[x] = 1; return; }
    const int* oq = tr.mq + tr.matoff[x]; const int* ot = tr.mt + tr.matoff[x];
    double R[9], t[3];
    if(!Fit(qx, qy, qz, tx, ty, tz, oq, ot, m, R, t)) { status[x] = 3; return; }
    float* f = fit + (long long)x * 15;
    for(int i = 0; i < 9; i++) f[i] = (float)R[i];
    for(int i = 0; i < 3; i++) f[9 + i] = (float)t[i];
    const double d0q = TmD0(L), d0t = TmD0(Lt);
    double ss = 0, sq = 0, st = 0;
    for(int k = 0; k < m; k++) {
        const double Q[3] = {qx[oq[k]], qy[oq[k]], qz[oq[k]]}, P[3] = {tx[ot[k]], ty[ot[k]], tz[ot[k]]};
        double d2 = 0;
        for(int r = 0; r < 3; r++) { const double e = R[r * 3] * Q[0] + R[r * 3 + 1] * Q[1] + R[r * 3 + 2] * Q[2] + t[r] - P[r]; d2 += e * e; }
        ss += d2; sq += 1.0 / (1.0 + d2 / (d0q * d0q)); st += 1.0 / (1.0 + d2 / (d0t * d0t));
    }
    status[x] = 0;
    f[12] = (float)sqrt(ss / m); f[13] = (float)(sq / L); f[14] = (float)(st / Lt);
}

// Device memory freed together, in stream order, when it goes out of scope; ok turns false at the first failure.
struct DeviceMem {
    cudaStream_t s;
    bool ok = true;
    std::vector<void*> held;
    long long bytes = 0;  // what it allocated
    template<typename T> T* Alloc(size_t count)
    {
        void* ptr = nullptr;
        bytes += (long long)(std::max<size_t>(count, 1) * sizeof(T));
        ok = ok && cudaMallocAsync(&ptr, std::max<size_t>(count, 1) * sizeof(T), s) == cudaSuccess;
        if(ptr) held.push_back(ptr);
        return (T*)ptr;
    }
    template<typename T> T* Put(const T* host, size_t count)
    {
        T* ptr = Alloc<T>(count);
        ok = ok && (!count || cudaMemcpyAsync(ptr, host, count * sizeof(T), cudaMemcpyHostToDevice, s) == cudaSuccess);
        return ptr;
    }
    ~DeviceMem() { for(void* ptr: held) cudaFreeAsync(ptr, s); }
};
template<typename T>
bool Get(std::vector<T>& host, const T* dev, cudaStream_t s)
{
    return host.empty() || cudaMemcpyAsync(host.data(), dev, host.size() * sizeof(T), cudaMemcpyDeviceToHost, s) == cudaSuccess;
}


constexpr long long kPoolSlack = 64LL << 20;
inline long long TracePairBytes(int ql, int dl, int segcap)
{
    return 7 * 8 + (ql + dl + 2) + 2 * 4 * ((long long)std::min(ql, dl) + 1) + 2 * 4 + 12LL * segcap + 20 + 4 + 1 + 15 * 4;
}

// A traceback pair's device memory in the TM search beside its traceback (TmSearch)
inline long long TmPairBytes(long long m) { return 24 * m + 16 + 4 + (long long)sizeof(TmTask) * 4 * 6 * (m / 40 + 2); }

// The device's free memory and what its default pool holds unused: what a call may take now
long long DeviceRoom()
{
    size_t freemem = 0, total = 0;
    unsigned long long reserved = 0, used = 0;
    cudaMemPool_t pool; int dev = 0;
    long long room = 0;
    if(cudaMemGetInfo(&freemem, &total) == cudaSuccess) room = (long long)freemem;
    if(cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetDefaultMemPool(&pool, dev) == cudaSuccess &&
       cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &reserved) == cudaSuccess &&
       cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &used) == cudaSuccess)
        room += (long long)(reserved - std::min(reserved, used));
    cudaGetLastError();
    return room;
}

// The TM search of a traceback part's pairs (mm, their keys in the batch at dpairs and hpairs)
bool TmSearch(const ScoreActive* act, cudaStream_t s, const long long* dpairs, const long long* hpairs, int mm,
              const float* dq, const long long* dqoff, const float* dt, const long long* dtoff, const Trace& tr,
              const std::vector<int>& nmat, const std::vector<long long>& matoff, float cover, std::vector<float>& tm,
              std::string* reason, const int* normq = nullptr)
{
    auto fail = [&](const char* what) {
        if(reason) *reason = std::string(what) + ": " + cudaGetErrorString(cudaGetLastError());
        cudaStreamSynchronize(s);
        return false;
    };
    std::vector<int> which, start, length;
    std::vector<TmTask> tasks;
    int maxm = 0;
    for(int k = 0; k < mm; k++) {
        const long long p = hpairs[k];
        const int Lq = act->h_qlen[act->h_pair_query[p]], Lt = act->h_tlen[p], m = nmat[k];
        tm[2 * k] = tm[2 * k + 1] = 0.0f;
        if(m < 1) continue;
        if(m < cover * (Lq > Lt? Lq: Lt)) { tm[2 * k] = tm[2 * k + 1] = -1.0f; continue; }
        which.push_back(k);
        maxm = std::max(maxm, m);
        TmFragments(m, start, length);
        for(int kind = 0; kind < 4; kind++) {
            if(normq && (kind & 1)) continue;
            float dsearch, d8, d0;
            TmParameters((kind & 1)? Lt: normq? normq[k]: Lq, kind >> 1, &dsearch, &d8, &d0);
            for(size_t f = 0; f < start.size(); f++) tasks.push_back({k, kind, start[f], length[f], dsearch, d8, d0});
        }
    }
    if(which.empty()) return true;
    DeviceMem dm{s};
    const int* dwhich = dm.Put(which.data(), which.size());
    const TmTask* dtasks = dm.Put(tasks.data(), tasks.size());
    float* scratch = dm.Alloc<float>(6 * (size_t)matoff[mm]);
    unsigned* best = dm.Alloc<unsigned>(4 * (size_t)mm);
    if(!dm.ok || cudaMemsetAsync(best, 0, 4 * (size_t)mm * sizeof(unsigned), s) != cudaSuccess)
        return fail("allocating the TM search");
    const int ne = (int)which.size(), ntasks = (int)tasks.size();
    TmGatherKernel<<<(ne + 3) / 4, 128, 0, s>>>(act->d, dpairs, dwhich, ne, dq, dqoff, dt, dtoff, tr, scratch);
    // the lists in shared memory while the longest correspondence's fit (a task a block); else in global memory, as
    // many blocks as half the device's free memory holds, each taking tasks in turn
    if(maxm <= SharedRows()) {
        const size_t shared = 2 * (size_t)maxm * sizeof(int);
        if(shared > 48 * 1024) RaiseSharedLimit(TmTaskKernel, shared);
        TmTaskKernel<<<(unsigned)ntasks, W, shared, s>>>(tr, scratch, dtasks, ntasks, best, nullptr, maxm);
    } else {
        const long long listbytes = 2LL * maxm * sizeof(int);
        const int blocks = (int)std::max(1LL, std::min({(long long)ntasks, DeviceRoom() / 2 / listbytes, 4096LL}));
        int* glists = dm.Alloc<int>((size_t)blocks * 2 * maxm);
        if(!dm.ok) return fail("allocating the TM search's lists");
        TmTaskKernel<<<blocks, W, 0, s>>>(tr, scratch, dtasks, ntasks, best, glists, maxm);
    }
    std::vector<unsigned> bits(4 * (size_t)mm);
    if(cudaGetLastError() != cudaSuccess || !Get(bits, best, s) || cudaStreamSynchronize(s) != cudaSuccess)
        return fail("the TM search");
    for(int k: which) {
        const long long p = hpairs[k];
        const int m = nmat[k], len[2] = {normq? normq[k]: act->h_qlen[act->h_pair_query[p]], act->h_tlen[p]};
        for(int norm = 0; norm < (normq? 1: 2); norm++) {
            float standard, detailed;
            std::memcpy(&standard, &bits[4 * (size_t)k + norm], sizeof(float));
            std::memcpy(&detailed, &bits[4 * (size_t)k + 2 + norm], sizeof(float));
            const float Lnorm = (float)len[norm];
            const double a = (double)standard * m / (1.0 * Lnorm);
            const float scaled = detailed * (float)m;
            const double b = (double)(scaled / Lnorm);
            tm[2 * k + norm] = (float)(b > a? b: a);
        }
    }
    return true;
}

// One portion of a range's pairs [c0, c0 + n): every step of the start on the device, the outputs written at the pairs'
// positions in sb.
template<int NT, bool CT>
bool CoarsePart(const ScoreActive* act, CoarseBatch& sb, int c0, int n, const float* dq, const float* dt,
                const std::function<bool(int, int, int, int, int, int)>& coverage, std::string* reason, long long dirmax,
                long long room)
{
    cudaStream_t s = act->stream;
    auto fail = [&](const char* what) {
        if(reason) *reason = std::string(what) + ": " + cudaGetErrorString(cudaGetLastError());
        cudaStreamSynchronize(s);
        return false;
    };
    DeviceMem dm{s};
    const long long* dpairs = dm.Put(sb.pair + c0, n);
    int* dcells = dm.Alloc<int>(6 * (size_t)n);  // the end cells' score, row and column, then the start cells'
    int* dorder = dm.Alloc<int>(2 * (size_t)n);   // the two passes' launch orders (RowBins)
    if(!dm.ok) return fail("allocating the coarse fits' device memory");
    // the end cell, then the start
    const StartLayout lay = StartLayoutOf<NT, CT>(act);
    const int sharedrows = lay.rows, warps = lay.warps;
    auto endlaunch = [&](const RowBin& bin, bool global, size_t& shared) {
        shared = lay.matbytes + (global? 0: (size_t)warps * 2 * bin.rows * sizeof(int));
        return (bin.end - bin.begin + warps - 1) / warps;
    };
    std::vector<int> cells(6 * (size_t)n), fwdorder, revorder;
    DeviceMem spillmem{s};
    auto spilled = [&](const std::vector<RowBin>& bins, const std::vector<int>& order, const std::function<int(int)>& rows,
                       int*& spill, const long long*& spilloff) {
        std::vector<long long> off(n, 0);
        long long total = 0;
        for(const RowBin& bin: bins)
            if(bin.rows > sharedrows)
                for(int k = bin.begin; k < bin.end; k++) { off[order[k]] = total; total += 2LL * rows(order[k]); }
        spill = nullptr; spilloff = nullptr;
        if(!total) return true;
        spill = spillmem.Alloc<int>(total);
        spilloff = spillmem.Put(off.data(), n);
        return spillmem.ok;
    };
    {   auto fwdrows = [act, &sb, c0](int x) { return act->h_qlen[act->h_pair_query[sb.pair[c0 + x]]]; };
        const std::vector<RowBin> bins = RowBins(EndKernel<false, NT, CT>, n, fwdrows, fwdorder, 2 * sizeof(int), warps,
                                                 lay.matbytes);
        if(cudaMemcpyAsync(dorder, fwdorder.data(), n * sizeof(int), cudaMemcpyHostToDevice, s) != cudaSuccess)
            return fail("the end cells' order");
        int* spill; const long long* spilloff;
        if(!spilled(bins, fwdorder, fwdrows, spill, spilloff)) return fail("the end pass's carried columns");
        for(const RowBin& bin: bins) {
            const bool global = bin.rows > sharedrows;
            size_t shared = 0;
            const int blocks = endlaunch(bin, global, shared);
            EndKernel<false, NT, CT><<<blocks, W * warps, shared, s>>>(
                act->d, dpairs, nullptr, nullptr, dcells, dcells + n, dcells + 2 * n, dorder, bin.begin,
                global? spill: nullptr, spilloff, bin.end - bin.begin, global? 0: bin.rows);
        }
        std::vector<int> ends(3 * (size_t)n);
        if(cudaGetLastError() != cudaSuccess || !Get(ends, dcells, s) || cudaStreamSynchronize(s) != cudaSuccess)
            return fail("the end cells");
        // the reversed pass's rows: the end cell's row + 1, none without an end (EndKernel<true>'s own test)
        const int *qe = ends.data() + n, *te = ends.data() + 2 * n;
        auto revrows = [&](int x) {
            const long long p = sb.pair[c0 + x];
            const int Lq = act->h_qlen[act->h_pair_query[p]];
            return (qe[x] < 0 || qe[x] >= Lq || te[x] < 0 || te[x] >= act->h_tlen[p])? 0: qe[x] + 1;
        };
        const std::vector<RowBin> rbins = RowBins(EndKernel<true, NT, CT>, n, revrows, revorder, 2 * sizeof(int), warps,
                                                  lay.matbytes);
        if(cudaMemcpyAsync(dorder + n, revorder.data(), n * sizeof(int), cudaMemcpyHostToDevice, s) != cudaSuccess)
            return fail("the start cells' order");
        if(!spilled(rbins, revorder, revrows, spill, spilloff)) return fail("the start pass's carried columns");
        for(const RowBin& bin: rbins) {
            const bool global = bin.rows > sharedrows;
            size_t shared = 0;
            const int blocks = endlaunch(bin, global, shared);
            EndKernel<true, NT, CT><<<blocks, W * warps, shared, s>>>(
                act->d, dpairs, dcells + n, dcells + 2 * n, dcells + 3 * n, dcells + 4 * n, dcells + 5 * n, dorder + n,
                bin.begin, global? spill: nullptr, spilloff, bin.end - bin.begin, global? 0: bin.rows);
        }
    }
    if(cudaGetLastError() != cudaSuccess || !Get(cells, dcells, s) || cudaStreamSynchronize(s) != cudaSuccess)
        return fail("the end and start cells");
    const int *score = cells.data(), *qend = score + n, *tend = qend + n, *sc2 = tend + n, *k2 = sc2 + n, *t2 = k2 + n;
    // the coverage test; the pairs that pass go on to the traceback
    std::vector<int> idx;
    std::vector<Window> win;
    std::vector<long long> tpairs;
    for(int x = 0; x < n; x++) {
        sb.status[c0 + x] = 1;
        // the sequence alignment: a pair with a positive cell always has its start (the passes' scores agree)
        if(sb.window && score[x] > 0 && sc2[x] != score[x]) {
            if(reason) *reason = "a pair's reversed pass missed its score (" + std::to_string(sc2[x]) + " of " +
                                 std::to_string(score[x]) + ")";
            cudaStreamSynchronize(s);
            return false;
        }
        if(score[x] <= 0 || sc2[x] != score[x]) continue;  // SSW stops on a forward/reverse mismatch
        const long long p = sb.pair[c0 + x];
        const int L = act->h_qlen[act->h_pair_query[p]], Lt = act->h_tlen[p];
        const int qs = qend[x] - k2[x], ts = tend[x] - t2[x];
        if(!coverage(qs, qend[x], L, ts, tend[x], Lt)) continue;
        idx.push_back(x);
        win.push_back({qs, qend[x], ts, tend[x], score[x]});
        tpairs.push_back(p);
    }
    const int m = (int)idx.size(), T = 128;
    // scratch for the band rows wider than kWideL: four rows, none longer than the window's target length
    std::vector<long long> scroff(m + 1, 0);
    for(int k = 0; k < m; k++) scroff[k + 1] = scroff[k] + 4LL * (win[k].te - win[k].ts + 1);
    const long long* dtp = dm.Put(tpairs.data(), m);
    const Window* dwin = dm.Put(win.data(), m);
    const long long* dscr = dm.Put(scroff.data(), m);
    int* dscratch = dm.Alloc<int>(scroff[m]);
    int* dband = dm.Alloc<int>(m);
    if(!dm.ok || cudaMemsetAsync(dband, 0, m * sizeof(int), s) != cudaSuccess) return fail("allocating the band pass");
    // a launch of count pairs, cap band positions a warp: its blocks and shared memory
    auto bandblocks = [warps](int count) { return (count + warps - 1) / warps; };
    auto bandshared = [&lay, warps](int cap) { return lay.matbytes + (size_t)warps * 16 * cap; };
    if(m) {
        BandKernel<NT, CT><<<bandblocks(m), W * warps, bandshared(kNarrowL), s>>>(act->d, dtp, dwin, m, 0, kNarrowL, dscr,
            nullptr, dband, Trace{}, nullptr, 0, m);
        BandKernel<NT, CT><<<bandblocks(m), W * warps, bandshared(lay.widecap), s>>>(act->d, dtp, dwin, m, 0, lay.widecap,
            dscr, dscratch, dband, Trace{}, nullptr, 0, m);
    }
    std::vector<int> band(m);
    if(cudaGetLastError() != cudaSuccess || !Get(band, dband, s) || cudaStreamSynchronize(s) != cudaSuccess)
        return fail("the band pass");
    // the traceback and the fit in parts (see above): the room less what the portion holds
    const long long avail = room > 0? room - dm.bytes - std::min(kPoolSlack, room / 8): -1;
    int cap = m;  // the most pairs a part, halved when a part's memory cannot be had
    for(int k0 = 0; k0 < m;) {
        int k1 = k0;
        long long bytes = 0, all = 0;
        std::vector<long long> diroff(1, 0), opoff(1, 0), matoff(1, 0), scr, qoff, toff;
        while(k1 < m && k1 - k0 < cap) {
            const int ql = win[k1].qe - win[k1].qs + 1, dl = win[k1].te - win[k1].ts + 1;
            const long long d = (long long)(2 * band[k1] + 1) * ql, pair = d + TracePairBytes(ql, dl, sb.segcap) +
                (sb.tmsearch? TmPairBytes(std::min(ql, dl) + 1): 0);
            if(k1 > k0 && all + pair > avail && bytes + d > dirmax) break;
            bytes += d;
            all += pair;
            diroff.push_back(diroff.back() + d);
            opoff.push_back(opoff.back() + ql + dl + 2);
            matoff.push_back(matoff.back() + std::min(ql, dl) + 1);
            scr.push_back(scroff[k1]);
            qoff.push_back(sb.qxyzoff[c0 + idx[k1]]);
            toff.push_back(sb.txyzoff[c0 + idx[k1]]);
            k1++;
        }
        const int mm = k1 - k0;
        DeviceMem pm{s};
        Trace tr;
        tr.diroff = pm.Put(diroff.data(), mm); tr.dirs = pm.Alloc<unsigned char>(diroff[mm]);
        tr.opoff = pm.Put(opoff.data(), mm); tr.ops = pm.Alloc<char>(opoff[mm]);
        tr.matoff = pm.Put(matoff.data(), mm); tr.mq = pm.Alloc<int>(matoff[mm]); tr.mt = pm.Alloc<int>(matoff[mm]);
        tr.nmat = pm.Alloc<int>(mm); tr.segcap = sb.segcap; tr.nseg = pm.Alloc<int>(mm);
        tr.seg = pm.Alloc<int>((size_t)mm * sb.segcap * 3);
        const long long* dlp = pm.Put(tpairs.data() + k0, mm);
        const Window* dwin2 = pm.Put(win.data() + k0, mm);
        int* dband2 = pm.Put(band.data() + k0, mm);
        const long long* dscr2 = pm.Put(scr.data(), mm);
        const long long* dqoff = pm.Put(qoff.data(), mm);
        const long long* dtoff = pm.Put(toff.data(), mm);
        char* dst = pm.Alloc<char>(mm);
        float* dfit = pm.Alloc<float>((size_t)mm * 15);
        // the sequence alignment's: the backtraces' columns
        if(sb.alnlen) tr.ncol = pm.Alloc<int>(mm);
        // the wide pass's pairs (band rows over kNarrowL) by their rows, each bin launched with its longest row's
        // shared memory as its cap; rows over kWideL go to the scratch as before, at no shared memory
        std::vector<int> wide, wideorder;
        for(int k = 0; k < mm; k++) {
            const int L = RowLen(band[k0 + k], win[k0 + k].te - win[k0 + k].ts + 1);
            if(L > kNarrowL) wide.push_back(k);
        }
        const std::vector<RowBin> wbins = RowBins(BandKernel<NT, CT>, (int)wide.size(), [&](int i) {
            const int k = wide[i], L = RowLen(band[k0 + k], win[k0 + k].te - win[k0 + k].ts + 1);
            return L <= lay.widecap? L: 0;
        }, wideorder, 16, warps, lay.matbytes);
        for(int& i: wideorder) i = wide[i];
        int* dwide = pm.Put(wideorder.data(), wideorder.size());
        if(!pm.ok) {
            // a part sized to the old dirmax can exceed what is free once the build's word index has grown beside the
            // pool: the part halved (its pairs' arithmetic does not depend on the parts), its memory freed by pm
            if(mm > 1) {
                cudaGetLastError();
                cap = mm / 2;
                fprintf(stderr, "DEVMEM coarse traceback: a part of %d pairs not allocated, parts of %d from here\n", mm, cap);
                continue;
            }
            return fail("allocating the traceback");
        }
        BandKernel<NT, CT><<<bandblocks(mm), W * warps, bandshared(kNarrowL), s>>>(act->d, dlp, dwin2, mm, 0, kNarrowL,
            dscr2, nullptr, dband2, tr, nullptr, 0, mm);
        for(const RowBin& bin: wbins)
            BandKernel<NT, CT><<<bandblocks(bin.end - bin.begin), W * warps, bandshared(bin.rows), s>>>(act->d, dlp, dwin2,
                mm, kNarrowL, bin.rows, dscr2, dscratch, dband2, tr, dwide, bin.begin, bin.end - bin.begin);
        FitKernel<<<(mm + T - 1) / T, T, 0, s>>>(act->d, dlp, mm, dq, dqoff, dt, dtoff, tr, dst, dfit);
        std::vector<char> st(mm);
        std::vector<int> nmat(mm), nseg(mm), seg((size_t)mm * sb.segcap * 3), ncol(sb.alnlen? mm: 0);
        std::vector<float> fit((size_t)mm * 15), tm(sb.tmsearch? 2 * (size_t)mm: 0);
        if(cudaGetLastError() != cudaSuccess || !Get(st, dst, s) || !Get(nmat, tr.nmat, s) || !Get(nseg, tr.nseg, s) ||
           !Get(seg, tr.seg, s) || !Get(fit, dfit, s) || (sb.alnlen && !Get(ncol, tr.ncol, s)) ||
           cudaStreamSynchronize(s) != cudaSuccess)
            return fail("the traceback and fit");
        std::vector<int> alnlen;  // sb.tmalign: each pair's alignment length, the first TM-score's normaliser
        if(sb.tmalign)
            for(int k = 0; k < mm; k++) {
                const Window& wd = win[k0 + k];
                alnlen.push_back(std::min(wd.qe - wd.qs, wd.te - wd.ts));
            }
        if(sb.tmsearch && !TmSearch(act, s, dlp, tpairs.data() + k0, mm, dq, dqoff, dt, dtoff, tr, nmat, matoff,
                                    sb.tmcover, tm, reason, sb.tmalign? alnlen.data(): nullptr))
            return false;
        for(int k = 0; k < mm; k++) {
            const int y = c0 + idx[k0 + k];
            const float* f = fit.data() + (size_t)k * 15;
            if(sb.window && nmat[k] < 0) {
                // a traceback leaves its band only on an error of the passes (banded_sw's band holds the score)
                if(reason) *reason = "a pair's traceback left its band (window " + std::to_string(win[k0 + k].qs) + "-" +
                                     std::to_string(win[k0 + k].qe) + " x " + std::to_string(win[k0 + k].ts) + "-" +
                                     std::to_string(win[k0 + k].te) + ")";
                cudaStreamSynchronize(s);
                return false;
            }
            if(sb.window) {
                // the sequence alignment: every traced pair, its fit or none
                const Window& wd = win[k0 + k];
                int* w = sb.window + (size_t)y * 5;
                w[0] = wd.score; w[1] = wd.qs; w[2] = wd.qe; w[3] = wd.ts; w[4] = wd.te;
                if(sb.alnlen) sb.alnlen[y] = ncol[k];
                sb.status[y] = 0;
                sb.n[y] = nmat[k];
                sb.nseg[y] = nseg[k];
                std::copy(seg.begin() + (size_t)k * sb.segcap * 3, seg.begin() + (size_t)(k + 1) * sb.segcap * 3,
                          sb.seg + (size_t)y * sb.segcap * 3);
                if(sb.tmsearch) { sb.tmq[y] = tm[2 * k]; sb.tmt[y] = tm[2 * k + 1]; }
                if(st[k] == 0) { std::copy(f, f + 12, sb.tfm + (size_t)y * 12); sb.rmsd[y] = f[12]; }
                continue;
            }
            sb.status[y] = st[k];
            if(st[k] != 0) continue;
            std::copy(f, f + 12, sb.tfm + (size_t)y * 12);
            sb.n[y] = nmat[k]; sb.rmsd[y] = f[12]; sb.tmq[y] = f[13]; sb.tmt[y] = f[14];
            sb.nseg[y] = nseg[k];
            std::copy(seg.begin() + (size_t)k * sb.segcap * 3, seg.begin() + (size_t)(k + 1) * sb.segcap * 3,
                      sb.seg + (size_t)y * sb.segcap * 3);
        }
        k0 = k1;
    }
    if(cudaStreamSynchronize(s) != cudaSuccess) { if(reason) *reason = "the coarse fits"; return false; }
    return true;
}

// One range of pairs whose CA tables and working memory fit: the tables uploaded, the pairs in portions. budget (> 0):
// the memory the range may use, of which its portions get what the tables leave (CoarsePart's room).
template<int NT, bool CT>
bool CoarseRange(const ScoreActive* act, CoarseBatch& sb, const std::function<bool(int, int, int, int, int, int)>& coverage,
                 std::string* reason, long long dirmax, long long budget = 0)
{
    bool ok = true;
    {   DeviceMem dm{act->stream};
        const float* dq = dm.Put(sb.qxyz, sb.qxyzn);
        const float* dt = dm.Put(sb.txyz, sb.txyzn);
        if(!dm.ok) {
            ok = false;
            if(reason) *reason = std::string("the CA tables: ") + cudaGetErrorString(cudaGetLastError());
        }
        const long long room = budget > 0? std::max(1LL, budget - dm.bytes): 0;
        for(int c0 = 0; ok && c0 < sb.npairs; c0 += kCoarsePart)
            ok = CoarsePart<NT, CT>(act, sb, c0, std::min(kCoarsePart, sb.npairs - c0), dq, dt, coverage, reason, dirmax, room);
    }
    cudaStreamSynchronize(act->stream);  // the memory freed
    return ok;
}

// The pairs in ranges whose CA tables, band scratch, per-pair arrays and the largest pair's direction codes fit budget
// bytes (bounds from the lengths
template<int NT, bool CT>
bool CoarseRanges(const ScoreActive* act, CoarseBatch& sb, const std::function<bool(int, int, int, int, int, int)>& coverage,
                  std::string* reason, long long budget, int& ranges)
{
    const int sharedrows = StartLayoutOf<NT, CT>(act).rows;
    std::vector<long long> qoff, toff;
    std::unordered_map<long long, long long> qmap, tmap;
    std::vector<float> qbuf, tbuf;
    bool ok = true;
    for(int b0 = 0; ok && b0 < sb.npairs;) {
        qmap.clear(); tmap.clear(); qbuf.clear(); tbuf.clear(); qoff.clear(); toff.clear();
        long long fixed = 0, maxdir = 0;
        int b1 = b0;
        for(; b1 < sb.npairs; b1++) {
            const long long p = sb.pair[b1];
            const long long ql = act->h_qlen[act->h_pair_query[p]], tl = act->h_tlen[p];
            const long long ca = (qmap.count(sb.qxyzoff[b1])? 0: 12 * ql) + (tmap.count(sb.txyzoff[b1])? 0: 12 * tl);
            // band scratch, per-pair arrays, segments; the sequence alignment's TM search and long queries' carried
            // columns
            const long long work = CoarsePairBytes(ql, tl) - 12 * (ql + tl) +
                (sb.tmsearch? TmPairBytes(std::min(ql, tl) + 1) + 32: 0) + (ql > sharedrows? 16 * ql: 0);
            const long long dir = CoarseDirBytes(ql, tl);                      // the pair's direction codes, bounded
            if(b1 > b0 && fixed + ca + work + std::max(maxdir, dir) > budget) break;
            fixed += ca + work;
            maxdir = std::max(maxdir, dir);
            auto q = qmap.find(sb.qxyzoff[b1]);
            if(q == qmap.end()) {
                q = qmap.emplace(sb.qxyzoff[b1], (long long)qbuf.size()).first;
                qbuf.insert(qbuf.end(), sb.qxyz + sb.qxyzoff[b1], sb.qxyz + sb.qxyzoff[b1] + 3 * ql);
            }
            auto t = tmap.find(sb.txyzoff[b1]);
            if(t == tmap.end()) {
                t = tmap.emplace(sb.txyzoff[b1], (long long)tbuf.size()).first;
                tbuf.insert(tbuf.end(), sb.txyz + sb.txyzoff[b1], sb.txyz + sb.txyzoff[b1] + 3 * tl);
            }
            qoff.push_back(q->second);
            toff.push_back(t->second);
        }
        CoarseBatch r = sb;
        r.npairs = b1 - b0;
        r.pair = sb.pair + b0;
        r.qxyz = qbuf.data(); r.qxyzn = (long long)qbuf.size(); r.qxyzoff = qoff.data();
        r.txyz = tbuf.data(); r.txyzn = (long long)tbuf.size(); r.txyzoff = toff.data();
        r.tfm = sb.tfm + (size_t)b0 * 12; r.status = sb.status + b0; r.n = sb.n + b0;
        r.rmsd = sb.rmsd + b0; r.tmq = sb.tmq + b0; r.tmt = sb.tmt + b0; r.nseg = sb.nseg + b0;
        r.seg = sb.seg + (size_t)b0 * sb.segcap * 3;
        r.window = sb.window? sb.window + (size_t)b0 * 5: nullptr; r.alnlen = sb.alnlen? sb.alnlen + b0: nullptr;
        ok = CoarseRange<NT, CT>(act, r, coverage, reason, std::max(maxdir, budget - fixed), budget);
        ranges++;
        if(!ok && reason) *reason += " (range of " + std::to_string(b1 - b0) + " pairs, budget " +
                                     std::to_string(budget >> 20) + " MB)" + DeviceMemoryState();
        b0 = b1;
    }
    return ok;
}

template<int NT, bool CT>
bool CoarseOnDeviceT(CoarseBatch& sb, const std::function<bool(int, int, int, int, int, int)>& coverage,
                     std::string* reason, const ScoreActive* act)
{
    const StartLayout lay = StartLayoutOf<NT, CT>(act);
    const size_t shared = lay.matbytes + (size_t)lay.warps * 2 * std::min(act->maxqlen, CT? lay.rows: act->maxqlen) *
                                         sizeof(int);
    if(shared > 48 * 1024) {
        RaiseSharedLimit(EndKernel<false, NT, CT>, shared);
        RaiseSharedLimit(EndKernel<true, NT, CT>, shared);
    }
    const size_t bandshared = lay.matbytes + (size_t)lay.warps * 16 * std::max(kNarrowL, lay.widecap);
    if(CT && bandshared > 48 * 1024) RaiseSharedLimit(BandKernel<NT, CT>, bandshared);
    constexpr long long kDirBytes = 256LL << 20;  // the parts' direction codes when nothing bounds the range
    if(!sb.budget) {
        const bool ok = CoarseRange<NT, CT>(act, sb, coverage, reason, kDirBytes);
        if(!ok && reason) *reason += DeviceMemoryState();
        return ok;
    }
    // The memory this call may use: its budget, or what the device has free (and the memory pool holds unused) if that
    // is less.
    long long budget = (long long)sb.budget;
    {   size_t freemem = 0, total = 0;
        unsigned long long reserved = 0, used = 0;
        cudaMemPool_t pool; int dev = 0;
        if(cudaMemGetInfo(&freemem, &total) == cudaSuccess && cudaGetDevice(&dev) == cudaSuccess &&
           cudaDeviceGetDefaultMemPool(&pool, dev) == cudaSuccess &&
           cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &reserved) == cudaSuccess &&
           cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &used) == cudaSuccess)
            budget = std::min(budget, (long long)freemem + (long long)(reserved - std::min(reserved, used)));
        cudaGetLastError();
    }
    int ranges = 0;
    const bool ok = CoarseRanges<NT, CT>(act, sb, coverage, reason, budget, ranges);
    HostLedger::Add("seed-gpu-ranges (a count, not seconds)", ranges);
    return ok;
}

}// namespace

bool CoarseOnDevice(CoarseBatch& sb, const std::function<bool(int, int, int, int, int, int)>& coverage, std::string* reason)
{
    const ScoreActive* act = ScoreActiveView();
    if(!act) { if(reason) *reason = "the device coarse fits run inside a scoring call"; return false; }
    if(sb.npairs < 1) return true;
    switch(act->d.ntracks) {
        case 2: return act->d.single? CoarseOnDeviceT<2, true>(sb, coverage, reason, act):
                                      CoarseOnDeviceT<2, false>(sb, coverage, reason, act);
        case 3: if(act->d.single) return CoarseOnDeviceT<3, true>(sb, coverage, reason, act); break;
        case 4: if(act->d.single) return CoarseOnDeviceT<4, true>(sb, coverage, reason, act); break;
    }
    if(reason) *reason = "the coarse fits take 2 to " + std::to_string(CUSCORE_MAX_TRACKS) + " tracks";
    return false;
}

long long SeqAlignDeviceRoom() { return DeviceRoom(); }

long long SeqAlignPoolReserved()
{
    cudaMemPool_t pool; int dev = 0;
    unsigned long long reserved = 0;
    if(cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetDefaultMemPool(&pool, dev) != cudaSuccess ||
       cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &reserved) != cudaSuccess) reserved = 0;
    cudaGetLastError();
    return (long long)reserved;
}

void SeqAlignPoolTrim(long long keep)
{
    cudaMemPool_t pool; int dev = 0;
    if(cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetDefaultMemPool(&pool, dev) == cudaSuccess)
        cudaMemPoolTrimTo(pool, (size_t)std::max(0LL, keep));
    cudaGetLastError();
}

bool SeqAlignOnDevice(SeqAlignBatch& sa, std::string* reason)
{
    if(sa.npairs < 1) return true;
    cudaStream_t s;
    int least = 0;
    if(cudaDeviceGetStreamPriorityRange(&least, nullptr) != cudaSuccess ||
       cudaStreamCreateWithPriority(&s, cudaStreamNonBlocking, least) != cudaSuccess) {
        if(reason) *reason = std::string("a stream: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    bool ok = true;
    {   // the coarse alignment's batch on the device: the amino-acid profile and a 3Di profile of zeros, the targets'
        // letters as both tracks (3Di weight 0); no reversed profiles (no scoring pass)
        DeviceMem dm{s};
        ScoreActive act;
        ScoreBatchDev& d = act.d;
        d.qlen = dm.Put(sa.qlen, sa.nqueries);
        d.qprofoff = dm.Put(sa.qprofoff, sa.nqueries);
        d.prof_aa = dm.Put(sa.prof, sa.profentries);
        short* zero = dm.Alloc<short>(sa.profentries);
        d.prof_3di = zero;
        d.rprof_aa = d.rprof_3di = nullptr;
        d.pair_query = dm.Put(sa.pair_query, sa.npairs);
        d.tseqoff = dm.Put(sa.tseqoff, sa.npairs);
        d.tlen = dm.Put(sa.tlen, sa.npairs);
        d.tseq_aa = d.tseq_3di = dm.Put(sa.tseq, sa.tseqbytes);
        d.gap_open = sa.gap_open; d.gap_extend = sa.gap_extend;
        d.score_fwd = d.score_rev = nullptr;
        act.stream = s; act.maxqlen = sa.maxqlen;
        act.h_pair_query = sa.pair_query; act.h_qlen = sa.qlen; act.h_tlen = sa.tlen;
        ok = dm.ok && (!sa.profentries || cudaMemsetAsync(zero, 0, sa.profentries * sizeof(short), s) == cudaSuccess);
        if(!ok && reason) *reason = std::string("the alignment's batch: ") + cudaGetErrorString(cudaGetLastError());
        const size_t shared = 2 * (size_t)std::min(sa.maxqlen, SharedRows()) * sizeof(int);
        if(ok && shared > 48 * 1024) {
            RaiseSharedLimit(EndKernel<false, 2, false>, shared);
            RaiseSharedLimit(EndKernel<true, 2, false>, shared);
        }
        // the pairs are the batch's own, in order; a pair's query CA at its query's offset
        const int n = sa.npairs;
        std::vector<long long> pair(n), qoff(n);
        for(int x = 0; x < n; x++) { pair[x] = x; qoff[x] = sa.qxyzoff[sa.pair_query[x]]; }
        std::vector<float> tfm((size_t)n * 12), rmsd(n);
        CoarseBatch cb;
        cb.npairs = n; cb.pair = pair.data();
        cb.qxyz = sa.qxyz; cb.qxyzn = sa.qxyzn; cb.qxyzoff = qoff.data();
        cb.txyz = sa.txyz; cb.txyzn = sa.txyzn; cb.txyzoff = sa.txyzoff;
        cb.segcap = sa.segcap;
        cb.tfm = tfm.data(); cb.status = sa.status; cb.n = sa.n; cb.rmsd = rmsd.data();
        cb.tmq = sa.tmq; cb.tmt = sa.tmt; cb.nseg = sa.nseg; cb.seg = sa.seg;
        cb.window = sa.window; cb.alnlen = sa.alnlen; cb.tmsearch = true; cb.tmcover = sa.tmcover;
        // no coverage threshold (align's -c 0): every pair with a positive cell is traced; the pairs in ranges that fit
        // what the device has free now (at most the budget), beside the batch just uploaded
        int ranges = 0;
        const long long room = sa.budget > 0? std::min(DeviceRoom(), sa.budget): DeviceRoom();
        if(ok) ok = CoarseRanges<2, false>(&act, cb, [](int, int, int, int, int, int) { return true; }, reason, room, ranges);
    }
    if(cudaStreamSynchronize(s) != cudaSuccess && ok) {
        ok = false;
        if(reason) *reason = std::string("the alignment: ") + cudaGetErrorString(cudaGetLastError());
    }
    cudaStreamDestroy(s);
    return ok;
}
