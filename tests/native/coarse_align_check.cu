// nvcc -std=c++17 -O3 -arch=sm_80 -Imethod/sgseek/src tests/native/coarse_align_check.cu \
//   method/sgseek/src/libmycu/cuscore/cuscore.cu method/sgseek/src/libmycu/cuscore/cucoarse.cu \
//   method/sgseek/src/libutil/myexception.cpp tests/native/tm_reference.cpp \
//   third_party/foldseek/lib/tmalign/TMalign.cpp third_party/foldseek/lib/tmalign/affineneedlemanwunsch.cpp \
//   -Ithird_party/foldseek/lib/tmalign -Ithird_party/foldseek/lib/mmseqs/lib/simd \
//   -Ithird_party/foldseek/lib/mmseqs/lib/simde -Xcompiler -mavx2,-mfma,-ffp-contract=off -o /tmp/coarse-align-check \
//   && /tmp/coarse-align-check
#include "libmycu/cuscore/cuscore.cuh"
#include "libmycu/cuscore/cucoarse.cuh"
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

// Foldseek's TM-score of a fixed correspondence (tests/native/tm_reference.cpp)
double FoldseekApproxTM(const float* txyz, int Lt, const float* qxyz, int Lq, const int* qpos, const int* tpos, int m,
                        int normLen);

namespace {

// SSW on the CPU as the reference for coarse alignment: a pair's query profile (alphabet × L, P[a * L + i]) and target
struct Pair { int L, Lt; const short *aa, *ss; const unsigned char *ta, *ts; };
constexpr int kGo = 10, kGe = 1;

int Sub(const Pair& p, int i, int j) { return p.aa[p.ta[j] * p.L + i] + p.ss[p.ts[j] * p.L + i]; }

// The local alignment's best cell in the order SSW keeps (the higher score, the lower column, the lower row), over
// the rows i < rows and columns j < cols read through qi(i) and tj(j): the score, its row and column.
template<typename Q, typename T>
void BestCell(const Pair& p, int rows, int cols, Q qi, T tj, int& bh, int& bi, int& bj)
{
    std::vector<int> H(cols + 1, 0), F(cols + 1, 0);
    bh = 0; bi = bj = INT_MAX;
    for(int i = 0; i < rows; i++) {
        int diag = 0, E = 0;
        for(int j = 1; j <= cols; j++) {
            const int up = H[j];
            E = std::max({0, E - kGe, H[j - 1] - kGo});
            F[j] = std::max({0, F[j] - kGe, up - kGo});
            H[j] = std::max({0, diag + Sub(p, qi(i), tj(j - 1)), E, F[j]});
            diag = up;
            const int h = H[j], c = j - 1;
            if(h > 0 && (h > bh || (h == bh && (c < bj || (c == bj && i < bi))))) { bh = h; bi = i; bj = c; }
        }
    }
}

// banded_sw's pass over the window (query qs.., target ts.., qlen × dlen) at band w, as SSW loops (its set_u, its
// zeroed edges): the maximum, and the direction codes (2w + 1 a row) as the device stores them
int BandedSW(const Pair& p, int qs, int ts, int qlen, int dlen, int w, std::vector<unsigned char>* dir)
{
    const int width = 2 * w + 3, widthd = 2 * w + 1;
    std::vector<int> hb(width, 0), eb(width, 0), hc(width, 0);
    if(dir) dir->assign((size_t)widthd * qlen, 0);
    auto U = [w](int i, int j) { const int x = std::max(0, i - w); return j - x + 1; };
    int max = 0;
    for(int i = 0; i < qlen; i++) {
        const int beg = std::max(0, i - w), end = std::min(dlen - 1, i + w), edge = std::min(end + 1, width - 1);
        int f = hb[0] = eb[0] = hb[edge] = eb[edge] = hc[0] = 0, u = 0;
        for(int j = beg; j <= end; j++) {
            u = U(i, j);
            const int e = U(i - 1, j), b = U(i, j - 1), d = U(i - 1, j - 1);
            int t1 = i == 0? -kGo: hb[e] - kGo, t2 = i == 0? -kGe: eb[e] - kGe;
            eb[u] = std::max(t1, t2);
            const int de = t1 > t2;
            t1 = hc[b] - kGo; t2 = f - kGe;
            f = std::max(t1, t2);
            const int df = t1 > t2;
            const int e1 = std::max(eb[u], 0), f1 = std::max(f, 0);
            t1 = std::max(e1, f1);
            t2 = hb[d] + Sub(p, qs + i, ts + j);
            hc[u] = std::max(t1, t2);
            max = std::max(max, hc[u]);
            if(dir) (*dir)[(size_t)widthd * i + j - beg] = (unsigned char)(de | (df << 1) | ((t1 <= t2? 0: (e1 > f1? 1: 2)) << 2));
        }
        for(int j = 1; j <= u; j++) hb[j] = hc[j];
    }
    return max;
}

// a pair's start alignment as SSW computes it: -1 without one (no positive cell, the passes disagree), else its aligned
// residues' count, with its runs (q0, t0, len) in segs and, given window, its score, query start and end, target start
// and end and the backtrace's columns
int Reference(const Pair& p, std::vector<int>& segs, int* window = nullptr)
{
    int score, qe, te, s2, k2, t2;
    BestCell(p, p.L, p.Lt, [](int i) { return i; }, [](int j) { return j; }, score, qe, te);
    if(score <= 0) return -1;
    BestCell(p, qe + 1, te + 1, [qe](int i) { return qe - i; }, [te](int j) { return te - j; }, s2, k2, t2);
    if(s2 != score) return -1;
    const int qs = qe - k2, ts = te - t2, qlen = qe - qs + 1, dlen = te - ts + 1, top = 2 * std::max(qlen, dlen) + 2;
    int w = std::abs(dlen - qlen) + 1;
    while(BandedSW(p, qs, ts, qlen, dlen, w, nullptr) < score && w < top) w *= 2;
    std::vector<unsigned char> dir;
    BandedSW(p, qs, ts, qlen, dlen, w, &dir);
    std::string ops;
    for(int i = qlen - 1, j = dlen - 1, state = 2; i > 0 || j > 0;) {
        const unsigned char b = dir[(size_t)(2 * w + 1) * i + j - std::max(0, i - w)];
        const int ecode = (b & 1)? 3: 2, fcode = (b & 2)? 5: 4;
        const int code = state == 0? ecode: state == 1? fcode: ((b >> 2) == 0? 1: (b >> 2) == 1? ecode: fcode);
        if(code == 1) { --i; --j; state = 2; ops += 'M'; }
        else if(code <= 3) { --i; state = code == 2? 0: 2; ops += 'I'; }
        else { --j; state = code == 4? 1: 2; ops += 'D'; }
    }
    ops += 'M';
    std::reverse(ops.begin(), ops.end());
    if(window) { window[0] = score; window[1] = qs; window[2] = qe; window[3] = ts; window[4] = te; window[5] = (int)ops.size(); }
    int n = 0;
    segs.clear();
    for(int k = 0, qi = qs, ti = ts; k < (int)ops.size(); k++) {
        if(ops[k] == 'M') {
            n++;
            const size_t s = segs.size();
            if(s && segs[s - 3] + segs[s - 1] == qi && segs[s - 2] + segs[s - 1] == ti) segs[s - 1]++;
            else segs.insert(segs.end(), {qi, ti, 1});
            qi++; ti++;
        } else if(ops[k] == 'I') qi++;
        else ti++;
    }
    return n;
}

// The coarse alignments (CoarseOnDevice inside the scoring callback, as the coarse alignment calls it) against SSW's
// loops on the host, pair by pair: whether it starts, its aligned count and its runs. Planted homologues with
// substitutions and indels; lengths times scale. The windows reach the three places a pass keeps its rows: the narrow
// and the wide launch's shared memory and the global scratch past kWideL positions (at scale 1).
void CheckCoarse(std::mt19937& rng, double scale)
{
    constexpr int A = 21;
    auto R = [&](int a, int b) { return a + (int)(rng() % (unsigned)(b - a + 1)); };
    // (query length, target kind) a query: 0 unrelated, 1 substitutions only, 2 short indels, 3 long insertions
    std::vector<std::pair<int, int>> spec;
    for(int k = 0; k < 48; k++) spec.push_back({R(20, 400), R(0, 2)});
    for(int k = 0; k < 8; k++) spec.push_back({R(300, 900), 3});
    for(int k = 0; k < 3; k++) spec.push_back({R(2200, 2600), 3});
    int nq = (int)spec.size(), maxq = 0;
    std::vector<int> qlen(nq), pq, tlen;
    std::vector<long long> qoff(nq), toff;
    std::vector<short> aa, ss;
    std::vector<unsigned char> ta, ts;
    std::vector<std::vector<int>> qa(nq), q3(nq);
    for(int q = 0; q < nq; q++) {
        const int L = std::max(8, (int)(spec[q].first * scale));
        qlen[q] = L; maxq = std::max(maxq, L); qoff[q] = (long long)aa.size();
        for(int i = 0; i < L; i++) { qa[q].push_back(R(0, A - 1)); q3[q].push_back(R(0, A - 1)); }
        aa.resize(aa.size() + A * L); ss.resize(ss.size() + A * L);
        for(int a = 0; a < A; a++) for(int i = 0; i < L; i++) {
            aa[qoff[q] + a * L + i] = a == qa[q][i]? R(3, 7): R(-4, 1);
            ss[qoff[q] + a * L + i] = a == q3[q][i]? R(3, 7): R(-4, 1);
        }
        for(int k = 0; k < 4; k++) {
            const int kind = spec[q].second;
            std::vector<int> a, c;
            auto noise = [&](int n) { for(; n > 0; n--) { a.push_back(R(0, A - 1)); c.push_back(R(0, A - 1)); } };
            if(kind == 0) noise(R(5, L + 20));
            else {
                noise(R(0, 30));
                const int s0 = R(0, L / 3), s1 = R(2 * L / 3, L - 1), indel = kind == 1? 0: (kind == 2? 5: 12);
                for(int i = s0; i <= s1; i++) {
                    if(R(0, 99) < indel) {
                        const int n = R(1, kind == 3? 40: 8);
                        if(kind == 3 || R(0, 1)) noise(n); else { i += n; continue; }
                    }
                    const bool sub = R(0, 99) < 25;
                    a.push_back(sub? R(0, A - 1): qa[q][i]); c.push_back(sub? R(0, A - 1): q3[q][i]);
                }
                noise(R(0, 30));
            }
            pq.push_back(q); tlen.push_back((int)a.size()); toff.push_back((long long)ta.size());
            ta.insert(ta.end(), a.begin(), a.end()); ts.insert(ts.end(), c.begin(), c.end());
        }
    }
    const int np = (int)pq.size();
    std::vector<int> fwd(np), rev(np);
    ScoreBatch b;
    b.nqueries = nq; b.qlen = qlen.data(); b.qprofoff = qoff.data(); b.profentries = (long long)aa.size();
    b.prof_aa = b.rprof_aa = aa.data(); b.prof_3di = b.rprof_3di = ss.data();
    b.npairs = np; b.pair_query = pq.data(); b.tseqoff = toff.data(); b.tlen = tlen.data(); b.tseqbytes = (long long)ta.size();
    b.tseq_aa = ta.data(); b.tseq_3di = ts.data(); b.gap_open = kGo; b.gap_extend = kGe;
    b.maxqlen = maxq; b.score_fwd = fwd.data(); b.score_rev = rev.data();
    // the CA: any coordinates (the fit is not compared); a pair's own query and target runs
    std::vector<float> qxyz, txyz;
    std::vector<long long> pairs(np), qxo(np), txo(np);
    for(int p = 0; p < np; p++) {
        pairs[p] = p;
        qxo[p] = (long long)qxyz.size(); for(int k = 0; k < 3 * qlen[pq[p]]; k++) qxyz.push_back((float)R(-9999, 9999) / 100.0f);
        txo[p] = (long long)txyz.size(); for(int k = 0; k < 3 * tlen[p]; k++) txyz.push_back((float)R(-9999, 9999) / 100.0f);
    }
    CoarseBatch sb;
    std::vector<float> tfm((size_t)np * 12), rmsd(np), tmq(np), tmt(np);
    std::vector<char> status(np, 1);
    std::vector<int> n(np), nseg(np), seg((size_t)np * sb.segcap * 3);
    sb.npairs = np; sb.pair = pairs.data();
    sb.qxyz = qxyz.data(); sb.qxyzn = (long long)qxyz.size(); sb.qxyzoff = qxo.data();
    sb.txyz = txyz.data(); sb.txyzn = (long long)txyz.size(); sb.txyzoff = txo.data();
    sb.tfm = tfm.data(); sb.status = status.data(); sb.n = n.data(); sb.rmsd = rmsd.data(); sb.tmq = tmq.data();
    sb.tmt = tmt.data(); sb.nseg = nseg.data(); sb.seg = seg.data();
    std::string reason;
    bool started = false;
    assert(ScoreOnDevice(b, &reason, [&](int first, int end) {
        if(first != 0 || end != nq) return;  // one launch holds them all
        started = CoarseOnDevice(sb, [](int, int, int, int, int, int) { return true; }, &reason);
    }));
    if(!started) { fprintf(stderr, "%s\n", reason.c_str()); exit(1); }
    int aligned = 0, wide = 0, differ = 0;
    for(int p = 0; p < np; p++) {
        const Pair pr{qlen[pq[p]], tlen[p], aa.data() + qoff[pq[p]], ss.data() + qoff[pq[p]], ta.data() + toff[p], ts.data() + toff[p]};
        std::vector<int> segs;
        const int m = Reference(pr, segs);
        const int ns = (int)segs.size() / 3;
        // status 1: no alignment; 3: an alignment with a degenerate fit (fewer than three residues here), its runs not kept
        const bool same = m < 0? status[p] == 1: status[p] == 3? m < 3:
            status[p] == 0 && n[p] == m && nseg[p] == ns &&
            std::equal(segs.begin(), segs.begin() + 3 * std::min(ns, sb.segcap), seg.begin() + (size_t)p * sb.segcap * 3);
        aligned += m >= 0; wide += std::min(pr.L, pr.Lt) > 2048;
        if(!same && differ++ < 5)
            fprintf(stderr, "coarse pair %d (query %d, %d x %d): status %d, aligned %d/%d, runs %d/%d\n", p, pq[p], pr.L,
                    pr.Lt, status[p], n[p], m, nseg[p], ns);
    }
    printf("coarse alignments: %d pairs, %d aligned, %d longer than 2048 both ways, %d differ from SSW's loops\n", np,
           aligned, wide, differ);
    assert(differ == 0);
}

// The sequence alignment (SeqAlignOnDevice) against SSW's loops with the amino-acid profile alone (score, window, columns,
// aligned pairs, runs) and its TM-scores against Foldseek's TM-align on the same correspondence (tm_reference.cpp).
// With longs, two long homologous pairs as well: a query of 6,500 (beyond the scoring kernel's 6,000, its carried column
// past 48 KB of shared memory; over 5,000 aligned pairs, more than 512 fragment starts) and one of 21,500 (its carried
// column and its TM search's lists past the A100's shared memory: global memory). Chains: a random walk of 3.8 A steps
// for each query; a target's planted residues the query's under a rotation and translation with noise, its inserted
// and unrelated residues a walk of their own. Lengths times scale.
void CheckSeqAlign(std::mt19937& rng, double scale, bool longs)
{
    constexpr int A = 21;
    auto R = [&](int a, int b) { return a + (int)(rng() % (unsigned)(b - a + 1)); };
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    auto walk = [&](std::vector<float>& xyz, int L) {
        std::vector<float> c(3 * L);
        float p[3] = {0, 0, 0};
        for(int i = 0; i < L; i++) {
            float d[3] = {gauss(rng), gauss(rng), gauss(rng)};
            const float len = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) + 1e-6f;
            for(int a = 0; a < 3; a++) { p[a] += 3.8f * d[a] / len; c[a * L + i] = p[a]; }
        }
        xyz = c;
    };
    const int nshort = 24;
    std::vector<int> qlen(nshort), pq, tlen;
    std::vector<long long> qoff(nshort), qxo(nshort), toff, txo;
    std::vector<short> aa;
    std::vector<unsigned char> ta;
    std::vector<float> qxyz, txyz;
    int maxq = 0;
    for(int q = 0; q < nshort; q++) {
        const int L = std::max(8, (int)(R(30, 500) * scale));
        qlen[q] = L; maxq = std::max(maxq, L); qoff[q] = (long long)aa.size();
        std::vector<int> qa(L);
        for(int i = 0; i < L; i++) qa[i] = R(0, A - 1);
        aa.resize(aa.size() + A * L);
        for(int a = 0; a < A; a++) for(int i = 0; i < L; i++) aa[qoff[q] + a * L + i] = a == qa[i]? R(3, 9): R(-4, 1);
        std::vector<float> qc;
        walk(qc, L);
        qxo[q] = (long long)qxyz.size();
        qxyz.insert(qxyz.end(), qc.begin(), qc.end());
        for(int k = 0; k < 5; k++) {
            // the target: planted residues (substituted at 30 %, indels at 5 %, coordinates the query's with noise
            // sigma), flanks and insertions unrelated
            const float sigma = (float)R(0, 40) / 10.0f;
            std::vector<int> a;
            std::vector<std::array<float, 3>> c;
            auto noise = [&](int n) {
                float p[3] = {(float)R(-50, 50), (float)R(-50, 50), (float)R(-50, 50)};
                for(; n > 0; n--) {
                    a.push_back(R(0, A - 1));
                    for(float& v: p) v += 3.8f * gauss(rng) / 1.7f;
                    c.push_back({p[0], p[1], p[2]});
                }
            };
            noise(R(0, 20));
            if(k < 4) {
                const int s0 = R(0, L / 3), s1 = R(2 * L / 3, L - 1);
                for(int i = s0; i <= s1; i++) {
                    if(R(0, 99) < 5) { const int n = R(1, 8); if(R(0, 1)) noise(n); else { i += n; continue; } }
                    a.push_back(R(0, 99) < 30? R(0, A - 1): qa[i]);
                    c.push_back({qc[i] + sigma * gauss(rng) + 7.0f, qc[L + i] + sigma * gauss(rng) - 3.0f,
                                 qc[2 * L + i] + sigma * gauss(rng)});
                }
            } else noise(R(5, std::max(5, L)));
            noise(R(0, 20));
            const int Lt = (int)a.size();
            pq.push_back(q); tlen.push_back(Lt); toff.push_back((long long)ta.size()); txo.push_back((long long)txyz.size());
            for(int j = 0; j < Lt; j++) ta.push_back((unsigned char)a[j]);
            for(int d = 0; d < 3; d++) for(int j = 0; j < Lt; j++) txyz.push_back(c[j][d]);
        }
    }
    // the long pairs: a target the query's with 10 % substitutions and three short indels, its CA the query's moved and
    // with noise 1 A
    for(const int L: longs? std::vector<int>{6500, 21500}: std::vector<int>{}) {
        const int q = (int)qlen.size();
        qlen.push_back(L); maxq = std::max(maxq, L); qoff.push_back((long long)aa.size()); qxo.push_back((long long)qxyz.size());
        std::vector<int> qa(L);
        for(int i = 0; i < L; i++) qa[i] = R(0, A - 1);
        aa.resize(aa.size() + A * (size_t)L);
        for(int a = 0; a < A; a++) for(int i = 0; i < L; i++) aa[qoff[q] + (size_t)a * L + i] = a == qa[i]? R(3, 9): R(-4, 1);
        std::vector<float> qc;
        walk(qc, L);
        qxyz.insert(qxyz.end(), qc.begin(), qc.end());
        std::vector<int> a;
        std::vector<std::array<float, 3>> c;
        const int cuts[3] = {L / 4, L / 2, 3 * L / 4};
        for(int i = 0; i < L; i++) {
            if(i == cuts[0] || i == cuts[2]) { i += 3; continue; }  // deletions
            if(i == cuts[1]) for(int k = 0; k < 4; k++) { a.push_back(R(0, A - 1)); c.push_back({qc[i], qc[L + i], qc[2 * L + i] + 3.8f}); }
            a.push_back(R(0, 99) < 10? R(0, A - 1): qa[i]);
            c.push_back({qc[i] + gauss(rng) + 7.0f, qc[L + i] + gauss(rng) - 3.0f, qc[2 * L + i] + gauss(rng)});
        }
        const int Lt = (int)a.size();
        pq.push_back(q); tlen.push_back(Lt); toff.push_back((long long)ta.size()); txo.push_back((long long)txyz.size());
        for(int j = 0; j < Lt; j++) ta.push_back((unsigned char)a[j]);
        for(int d = 0; d < 3; d++) for(int j = 0; j < Lt; j++) txyz.push_back(c[j][d]);
    }
    const int nq = (int)qlen.size();
    const int np = (int)pq.size(), segcap = 16;
    std::vector<char> status(np, 1);
    std::vector<int> window((size_t)np * 5, -1), alnlen(np), n(np), nseg(np), seg((size_t)np * segcap * 3);
    std::vector<float> tmq(np), tmt(np);
    SeqAlignBatch sb;
    sb.nqueries = nq; sb.qlen = qlen.data(); sb.qprofoff = qoff.data(); sb.profentries = (long long)aa.size();
    sb.prof = aa.data(); sb.qxyz = qxyz.data(); sb.qxyzn = (long long)qxyz.size(); sb.qxyzoff = qxo.data();
    sb.npairs = np; sb.pair_query = pq.data(); sb.tseqoff = toff.data(); sb.tlen = tlen.data();
    sb.tseqbytes = (long long)ta.size(); sb.tseq = ta.data(); sb.txyz = txyz.data(); sb.txyzn = (long long)txyz.size();
    sb.txyzoff = txo.data(); sb.gap_open = kGo; sb.gap_extend = kGe; sb.maxqlen = maxq; sb.segcap = segcap;
    sb.status = status.data(); sb.window = window.data(); sb.alnlen = alnlen.data(); sb.n = n.data();
    sb.tmq = tmq.data(); sb.tmt = tmt.data(); sb.nseg = nseg.data(); sb.seg = seg.data();
    std::string reason;
    if(!SeqAlignOnDevice(sb, &reason)) { fprintf(stderr, "%s\n", reason.c_str()); exit(1); }
    std::vector<short> zero(aa.size(), 0);
    int aligned = 0, differ = 0, tmdiffer = 0, longest = 0;
    double worst = 0, tmsum = 0;
    for(int p = 0; p < np; p++) {
        const int q = pq[p];
        const Pair pr{qlen[q], tlen[p], aa.data() + qoff[q], zero.data() + qoff[q], ta.data() + toff[p], ta.data() + toff[p]};
        std::vector<int> segs;
        int w[6];
        const int m = Reference(pr, segs, w);
        const int ns = (int)segs.size() / 3;
        const int* got = window.data() + (size_t)p * 5;
        const bool same = m < 0? status[p] == 1:
            status[p] == 0 && n[p] == m && nseg[p] == ns && alnlen[p] == w[5] && std::equal(w, w + 5, got) &&
            std::equal(segs.begin(), segs.begin() + 3 * std::min(ns, segcap), seg.begin() + (size_t)p * segcap * 3);
        if(!same && differ++ < 5)
            fprintf(stderr, "sequence pair %d (query %d, %d x %d): status %d, aligned %d/%d, runs %d/%d, score %d/%d\n", p, q,
                    pr.L, pr.Lt, status[p], n[p], m, nseg[p], ns, got[0], m < 0? 0: w[0]);
        if(m < 0) continue;
        aligned++;
        longest = std::max(longest, m);
        // the reference TM-scores on the reference's correspondence
        std::vector<int> qp, tp;
        for(int r = 0; r < ns; r++)
            for(int i = 0; i < segs[3 * r + 2]; i++) { qp.push_back(segs[3 * r] + i); tp.push_back(segs[3 * r + 1] + i); }
        const float* tc = txyz.data() + txo[p], *qc = qxyz.data() + qxo[q];
        const double rq = FoldseekApproxTM(tc, pr.Lt, qc, pr.L, qp.data(), tp.data(), m, pr.L);
        const double rt = FoldseekApproxTM(tc, pr.Lt, qc, pr.L, qp.data(), tp.data(), m, pr.Lt);
        const double dd = std::max(std::fabs(rq - tmq[p]), std::fabs(rt - tmt[p]));
        worst = std::max(worst, dd);
        tmsum += rq;
        if(dd > 1e-4 && tmdiffer++ < 5)
            fprintf(stderr, "sequence pair %d: TM %.5f %.5f, the reference %.5f %.5f\n", p, tmq[p], tmt[p], rq, rt);
    }
    printf("sequence alignments: %d pairs (longest query %d, most aligned pairs %d), %d aligned, %d differ from SSW's "
           "loops; TM-scores (mean %.3f by the query) within %.2g of the reference, %d beyond 1e-4\n", np, maxq, longest,
           aligned, differ, aligned? tmsum / aligned: 0.0, worst, tmdiffer);
    assert(differ == 0 && tmdiffer == 0);
}

// ScoreOnDevice's scores against the scalar DP, both directions: queries of many pairs (blocks of a query's pairs and a
// block's tail), two longer than a block stages, three staged over more than 64 rows, one with profile entries beyond
// int8 (not staged); a quarter of the targets long enough for several strips; lengths times scale.
void CheckScores(double scale)
{
    std::mt19937 rng(20261009);
    constexpr int A = 21;
    auto R = [&](int a, int b) { return a + (int)(rng() % (unsigned)(b - a + 1)); };
    const int nq = 14;
    std::vector<int> qlen(nq), pq, tlen;
    std::vector<long long> qoff(nq), toff;
    std::vector<short> prof[4];
    std::vector<unsigned char> ta, ts;
    int maxq = 0;
    for(int q = 0; q < nq; q++) {
        qlen[q] = std::max(1, (int)((q < 2? R(2100, 2600): q < 5? R(1200, 2000): R(20, 400)) * scale));
        maxq = std::max(maxq, qlen[q]); qoff[q] = (long long)prof[0].size();
        for(auto& v: prof)
            for(int k = 0; k < A * qlen[q]; k++) v.push_back((short)(q == 5 && R(0, 9) == 0? R(-1000, 1000): R(-8, 8)));
        for(int n = R(1, 20); n > 0; n--) {
            const int L = std::max(1, (int)((R(0, 3)? R(5, 700): R(2200, 4000)) * scale));
            pq.push_back(q); tlen.push_back(L); toff.push_back((long long)ta.size());
            for(int j = 0; j < L; j++) { ta.push_back((unsigned char)R(0, A - 1)); ts.push_back((unsigned char)R(0, A - 1)); }
        }
    }
    const int np = (int)pq.size();
    std::vector<int> fwd(np, -1), rev(np, -1);
    ScoreBatch b;
    b.nqueries = nq; b.qlen = qlen.data(); b.qprofoff = qoff.data(); b.profentries = (long long)prof[0].size();
    b.prof_aa = prof[0].data(); b.prof_3di = prof[1].data(); b.rprof_aa = prof[2].data(); b.rprof_3di = prof[3].data();
    b.npairs = np; b.pair_query = pq.data(); b.tseqoff = toff.data(); b.tlen = tlen.data(); b.tseqbytes = (long long)ta.size();
    b.tseq_aa = ta.data(); b.tseq_3di = ts.data(); b.gap_open = kGo; b.gap_extend = kGe;
    b.maxqlen = maxq; b.score_fwd = fwd.data(); b.score_rev = rev.data();
    std::string reason;
    if(!ScoreOnDevice(b, &reason)) { fprintf(stderr, "%s\n", reason.c_str()); exit(1); }
    int differ = 0;
    for(int p = 0; p < np; p++)
        for(int d = 0; d < 2; d++) {
            const int q = pq[p];
            const Pair pr{qlen[q], tlen[p], prof[2 * d].data() + qoff[q], prof[2 * d + 1].data() + qoff[q],
                          ta.data() + toff[p], ts.data() + toff[p]};
            int bh, bi, bj;
            BestCell(pr, pr.L, pr.Lt, [](int i) { return i; }, [](int j) { return j; }, bh, bi, bj);
            if(bh != (d? rev[p]: fwd[p]) && differ++ < 5)
                fprintf(stderr, "pair %d (query %d, %d x %d) direction %d: %d, the scalar DP %d\n", p, q, pr.L, pr.Lt, d,
                        d? rev[p]: fwd[p], bh);
        }
    printf("scores: %d pairs over %d queries (longest %d), %d differ from the scalar DP\n", np, nq, maxq, differ);
    assert(differ == 0);
}

}//namespace

int main(int argc, char** argv)
{
    std::mt19937 rng(20260919);
    // argv[1]: the coarse alignments alone, their lengths scaled (a host emulation runs them small)
    if(argc > 1) { CheckScores(atof(argv[1])); CheckCoarse(rng, atof(argv[1])); CheckSeqAlign(rng, atof(argv[1]), false); return 0; }
    constexpr int alphabet = 21;
    for(int qlen: {1, 31, 32, 33, 127, 582, 6000}) {
        std::vector<short> aa(alphabet * qlen), ss(aa.size()), raa(aa.size()), rss(aa.size());
        for(size_t i = 0; i < aa.size(); ++i) {
            aa[i] = int(rng() % 17) - 8; ss[i] = int(rng() % 17) - 8;
            raa[i] = int(rng() % 17) - 8; rss[i] = int(rng() % 17) - 8;
        }
        for(int rlen: {1, 31, 32, 33, 127, 128, 129, 351}) {
            std::vector<unsigned char> ta(rlen), ts(rlen);
            for(int j = 0; j < rlen; ++j) { ta[j] = rng() % alphabet; ts[j] = rng() % alphabet; }
            int q = 0, fwd = -1, rev = -1;
            long long zero = 0;
            ScoreBatch b;
            b.nqueries = 1; b.qlen = &qlen; b.qprofoff = &zero; b.profentries = aa.size();
            b.prof_aa = aa.data(); b.prof_3di = ss.data(); b.rprof_aa = raa.data(); b.rprof_3di = rss.data();
            b.npairs = 1; b.pair_query = &q; b.tseqoff = &zero; b.tlen = &rlen; b.tseqbytes = rlen;
            b.tseq_aa = ta.data(); b.tseq_3di = ts.data(); b.gap_open = 10; b.gap_extend = 1;
            b.maxqlen = qlen; b.score_fwd = &fwd; b.score_rev = &rev;
            std::string reason;
            if(!ScoreOnDevice(b, &reason)) { fprintf(stderr, "%s\n", reason.c_str()); return 1; }
            for(int direction = 0; direction < 2; ++direction) {
                const auto& a = direction? raa: aa;
                const auto& s = direction? rss: ss;
                std::vector<int> h(rlen + 1), f(rlen + 1);
                int best = 0;
                for(int i = 0; i < qlen; ++i) {
                    int diagonal = 0, e = 0;
                    for(int j = 1; j <= rlen; ++j) {
                        const int above = h[j];
                        e = std::max({0, e - b.gap_extend, h[j-1] - b.gap_open});
                        f[j] = std::max({0, f[j] - b.gap_extend, above - b.gap_open});
                        h[j] = std::max({0, diagonal + a[ta[j-1]*qlen+i] + s[ts[j-1]*qlen+i], e, f[j]});
                        best = std::max(best, h[j]); diagonal = above;
                    }
                }
                assert(best == (direction? rev: fwd));
            }
        }
    }
    // The first query exceeds a launch budget; keep it whole, publish empty queries,
    // and do not expose the following query before its scores have been copied.
    {
        constexpr int count = 70001;
        int qlens[] = {1, 1, 1, 1}; long long qoff[] = {0, 21, 42, 63};
        std::vector<short> forward(84, 1), reverse(84, 2);
        std::vector<int> pq(count, 0), lengths(count, 1), fwd(count, -1), rev(count, -1);
        std::vector<long long> offsets(count, 0);
        pq.back() = 2; unsigned char target = 0;
        ScoreBatch b;
        b.nqueries = 4; b.qlen = qlens; b.qprofoff = qoff; b.profentries = 84;
        b.prof_aa = b.prof_3di = forward.data(); b.rprof_aa = b.rprof_3di = reverse.data();
        b.npairs = count; b.pair_query = pq.data(); b.tseqoff = offsets.data(); b.tlen = lengths.data();
        b.tseqbytes = 1; b.tseq_aa = b.tseq_3di = &target; b.gap_open = 10; b.gap_extend = 1;
        b.maxqlen = 1; b.score_fwd = fwd.data(); b.score_rev = rev.data();
        int next = 0; std::string reason;
        assert(ScoreOnDevice(b, &reason, [&](int first, int end) {
            for(int q = first; q < end; ++q) {
                assert(q == next++);
                if(q < 2) { assert(fwd.front() == 2 && rev.front() == 4); assert(fwd.back() == -1); }
                else assert(fwd.back() == 2 && rev.back() == 4);
            }
        }));
        assert(next == 4);
        for(int i = 0; i < count; ++i) assert(fwd[i] == 2 && rev[i] == 4);
    }
    puts("coarse alignment scores match scalar affine-gap DP, both directions, 56 shapes; streamed query boundaries pass");
    CheckScores(1.0);
    CheckCoarse(rng, 1.0);
    CheckSeqAlign(rng, 1.0, true);
}
