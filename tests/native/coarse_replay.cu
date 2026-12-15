// The coarse alignment's captured device calls (SGSEEK_COARSE_DUMP, method/sgseek/src/coarse/CoarseAlign.cpp) run
// through two builds' cucoarse.cu, every output of CoarseOnDevice compared byte for byte: status, transform, aligned
// pairs, RMSD, TM-scores, runs. The other build's file is compiled beside its own cucoarse.cuh with CoarseOnDevice renamed
// (its CoarseBatch is the current one's prefix: the current one only appends fields):
//   git show REV:method/sgseek/src/libmycu/cuscore/cucoarse.cu > OLD/cucoarse.cu  (and cucoarse.cuh)
//   nvcc -std=c++17 -O3 -arch=sm_80 -Imethod/sgseek/src -Imethod/sgseek/src/libmycu/cuscore \
//     -DCoarseOnDevice=CoarseOnDevice_old -c OLD/cucoarse.cu -o OLD/cucoarse.o
//   nvcc -std=c++17 -O3 -arch=sm_80 -Imethod/sgseek/src tests/native/coarse_replay.cu \
//     method/sgseek/src/libmycu/cuscore/cucoarse.cu OLD/cucoarse.o -o /tmp/coarse-replay
//   /tmp/coarse-replay PREFIX.0.bin PREFIX.1.bin ...
// Exit 1 on a difference.
#include "libmycu/cuscore/cuscore_dev.cuh"
#include "libmycu/cuscore/cucoarse.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

bool CoarseOnDevice_old(CoarseBatch&, const std::function<bool(int, int, int, int, int, int)>&, std::string*);

static ScoreActive g_act;
const ScoreActive* ScoreActiveView() { return &g_act; }
std::string DeviceMemoryState() { return ""; }

namespace {

std::map<std::string, std::vector<char>> Read(const char* path)
{
    std::map<std::string, std::vector<char>> arrays;
    FILE* f = fopen(path, "rb");
    if(!f) { fprintf(stderr, "cannot read %s\n", path); exit(2); }
    uint32_t n;
    while(fread(&n, sizeof n, 1, f) == 1) {
        std::string name(n, '\0');
        uint64_t bytes;
        if(fread(&name[0], 1, n, f) != n || fread(&bytes, sizeof bytes, 1, f) != 1) { fprintf(stderr, "%s: truncated\n", path); exit(2); }
        std::vector<char>& a = arrays[name];
        a.resize(bytes);
        if(bytes && fread(a.data(), 1, bytes, f) != bytes) { fprintf(stderr, "%s: truncated\n", path); exit(2); }
    }
    fclose(f);
    return arrays;
}

template<typename T> T* Upload(const std::vector<char>& a)
{
    void* p = nullptr;
    if(cudaMalloc(&p, a.size() + 1) != cudaSuccess || cudaMemcpy(p, a.data(), a.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
        fprintf(stderr, "upload failed\n"); exit(2);
    }
    return (T*)p;
}

// a run's outputs, initialised as CoarseAlign.cpp initialises them
struct Out {
    std::vector<float> tfm, rmsd, tmq, tmt;
    std::vector<char> status;
    std::vector<int> n, nseg, seg;
    Out(int np, int segcap): tfm((size_t)np * 12, 0.0f), rmsd(np), tmq(np), tmt(np), status(np, 1), n(np, 0), nseg(np, 0),
                             seg((size_t)np * segcap * 3) {
        for(int y = 0; y < np; y++) tfm[y * 12] = tfm[y * 12 + 4] = tfm[y * 12 + 8] = 1.0f;
    }
};

template<typename T> bool Same(const std::vector<T>& a, const std::vector<T>& b)
{
    return a.size() == b.size() && !memcmp(a.data(), b.data(), a.size() * sizeof(T));
}

}//namespace

int main(int argc, char** argv)
{
    long long pairs = 0, differ = 0, counts[4] = {0, 0, 0, 0};
    for(int k = 1; k < argc; k++) {
        auto A = Read(argv[k]);
        const int* sc = (const int*)A["scalars"].data();
        const int nq = sc[0], segcap = sc[4];
        const int npb = (int)(A["pair_query"].size() / sizeof(int));
        ScoreBatchDev& d = g_act.d;
        d.qlen = Upload<int>(A["qlen"]); d.qprofoff = Upload<long long>(A["qprofoff"]);
        d.prof_aa = Upload<short>(A["prof_aa"]); d.prof_3di = Upload<short>(A["prof_3di"]);
        d.rprof_aa = d.rprof_3di = nullptr;
        d.pair_query = Upload<int>(A["pair_query"]); d.tseqoff = Upload<long long>(A["tseqoff"]); d.tlen = Upload<int>(A["tlen"]);
        d.tseq_aa = Upload<unsigned char>(A["tseq_aa"]); d.tseq_3di = Upload<unsigned char>(A["tseq_3di"]);
        d.gap_open = sc[1]; d.gap_extend = sc[2]; d.score_fwd = d.score_rev = nullptr;
        cudaStreamCreate(&g_act.stream);
        g_act.maxqlen = sc[3];
        g_act.h_pair_query = (const int*)A["pair_query"].data(); g_act.h_qlen = (const int*)A["qlen"].data();
        g_act.h_tlen = (const int*)A["tlen"].data();
        (void)nq; (void)npb;
        const int np = (int)(A["pair"].size() / sizeof(long long));
        const float covthr = *(const float*)A["covthr"].data();
        const int covmode = *(const int*)A["covmode"].data();
        // Util::hasCoverage with StructureSmithWaterman::computeCov, as CoarseAlign.cpp's test
        auto cov = [](int s, int e, int len) {
            const unsigned us = s, ue = e, ul = len;
            return (std::min(ul, std::max(us, ue)) - std::min(us, ue) + 1) / (float)ul;
        };
        auto coverage = [&](int qs, int qe, int L, int ts, int te, int Lt) {
            const float q = cov(qs, qe, L), t = cov(ts, te, Lt);
            return covmode == 0? (q >= covthr && t >= covthr): covmode == 1? t >= covthr: covmode == 2? q >= covthr: true;
        };
        Out o(np, segcap), nw(np, segcap);
        for(int which = 0; which < 2; which++) {
            Out& r = which? nw: o;
            CoarseBatch sb;
            sb.npairs = np; sb.pair = (const long long*)A["pair"].data();
            sb.qxyz = (const float*)A["qxyz"].data(); sb.qxyzn = (long long)(A["qxyz"].size() / sizeof(float));
            sb.qxyzoff = (const long long*)A["qxyzoff"].data();
            sb.txyz = (const float*)A["txyz"].data(); sb.txyzn = (long long)(A["txyz"].size() / sizeof(float));
            sb.txyzoff = (const long long*)A["txyzoff"].data();
            sb.segcap = segcap; sb.budget = (size_t)*(const uint64_t*)A["budget"].data();
            sb.tfm = r.tfm.data(); sb.status = r.status.data(); sb.n = r.n.data(); sb.rmsd = r.rmsd.data();
            sb.tmq = r.tmq.data(); sb.tmt = r.tmt.data(); sb.nseg = r.nseg.data(); sb.seg = r.seg.data();
            std::string why;
            const bool ok = which? CoarseOnDevice(sb, coverage, &why): CoarseOnDevice_old(sb, coverage, &why);
            if(!ok) { fprintf(stderr, "%s, %s: %s\n", argv[k], which? "new": "old", why.c_str()); return 2; }
        }
        long long d0 = 0;
        for(int y = 0; y < np; y++) {
            const bool same = o.status[y] == nw.status[y] && o.n[y] == nw.n[y] && o.nseg[y] == nw.nseg[y] &&
                !memcmp(&o.tfm[(size_t)y * 12], &nw.tfm[(size_t)y * 12], 12 * sizeof(float)) &&
                !memcmp(&o.rmsd[y], &nw.rmsd[y], sizeof(float)) && !memcmp(&o.tmq[y], &nw.tmq[y], sizeof(float)) &&
                !memcmp(&o.tmt[y], &nw.tmt[y], sizeof(float)) &&
                !memcmp(&o.seg[(size_t)y * segcap * 3], &nw.seg[(size_t)y * segcap * 3], (size_t)segcap * 3 * sizeof(int));
            d0 += !same;
            counts[std::min(3, (int)nw.status[y])]++;
        }
        const bool all = Same(o.tfm, nw.tfm) && Same(o.status, nw.status) && Same(o.n, nw.n) && Same(o.rmsd, nw.rmsd) &&
                         Same(o.tmq, nw.tmq) && Same(o.tmt, nw.tmt) && Same(o.nseg, nw.nseg) && Same(o.seg, nw.seg);
        printf("%s: %d pairs (budget %zu MB), %lld differ%s\n", argv[k], np,
               (size_t)(*(const uint64_t*)A["budget"].data() >> 20), d0, all? "": " (arrays differ)");
        pairs += np; differ += d0 + (all? 0: 1);
        for(const void* p: {(const void*)d.qlen, (const void*)d.qprofoff, (const void*)d.prof_aa, (const void*)d.prof_3di,
                            (const void*)d.pair_query, (const void*)d.tseqoff, (const void*)d.tlen, (const void*)d.tseq_aa,
                            (const void*)d.tseq_3di}) cudaFree((void*)p);
        cudaStreamDestroy(g_act.stream);
    }
    printf("replayed %lld pairs of %d calls: status 0 %lld, 1 %lld, 2 %lld, 3 %lld; %lld differ between the builds\n", pairs,
           argc - 1, counts[0], counts[1], counts[2], counts[3], differ);
    return differ? 1: 0;
}
