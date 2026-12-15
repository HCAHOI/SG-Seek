// convertalis's TM-score of a fixed correspondence on Foldseek's own TM-align (third_party/foldseek/lib/tmalign, built as
// Foldseek builds it: AVX2, FMA, -ffp-contract=off), the reference for the device's (cucoarse.cu, TmTaskKernel).
// Host code alone, so a .cu check can link it (coarse_align_check.cu); its include paths:
//   -Ithird_party/foldseek/lib/tmalign -Ithird_party/foldseek/lib/mmseqs/lib/simd -Ithird_party/foldseek/lib/mmseqs/lib/simde
#include <algorithm>
#include <cstdlib>
#include <vector>

#include "TMalign.h"

// TMaligner::computeAppoximateTMscore (third_party/foldseek/src/commons/TMaligner.cpp) normalised by normLen: the target's
// CA (x, y and z runs of Lt) superposed onto the query's (Lq) on the m aligned pairs (qpos[k], tpos[k]).
double FoldseekApproxTM(const float* txyz, int Lt, const float* qxyz, int Lq, const int* qpos, const int* tpos, int m,
                        int normLen)
{
    const int maxlen = std::max(Lq, Lt) + 1;
    std::vector<int> invmap(Lq, -1);
    for(int k = 0; k < m; k++) invmap[qpos[k]] = tpos[k];
    std::vector<float> target(3 * (maxlen + 8)), query(3 * (maxlen + 8));
    for(int c = 0; c < 3; c++) {
        std::copy(txyz + c * Lt, txyz + (c + 1) * Lt, target.begin() + c * (maxlen + 8));
        std::copy(qxyz + c * Lq, qxyz + (c + 1) * Lq, query.begin() + c * (maxlen + 8));
    }
    Coordinates targetCa, queryCa;
    targetCa.x = target.data(); targetCa.y = target.data() + (maxlen + 8); targetCa.z = target.data() + 2 * (maxlen + 8);
    queryCa.x = query.data(); queryCa.y = query.data() + (maxlen + 8); queryCa.z = query.data() + 2 * (maxlen + 8);
    Coordinates xtm(maxlen), ytm(maxlen), xt(maxlen), r1(maxlen), r2(maxlen);
    float* mem = (float*)mem_align(ALIGN_FLOAT, 6 * maxlen * 4 * sizeof(float));
    float t[3], u[3][3];
    float D0_MIN, Lnorm, score_d8, d0, d0_search, dcu0;
    float rmsd0 = 0.0;
    int L_ali;
    parameter_set4search(normLen, normLen, D0_MIN, Lnorm, score_d8, d0, d0_search, dcu0);
    double prevD0_MIN = D0_MIN;
    int prevLnorm = Lnorm;
    double prevd0 = d0;
    double local_d0_search = d0_search;
    double TMalnScore = standard_TMscore(r1, r2, xtm, ytm, xt, targetCa, queryCa, Lq, invmap.data(), L_ali, rmsd0, D0_MIN,
                                         Lnorm, d0, score_d8, t, u, mem);
    D0_MIN = prevD0_MIN;
    Lnorm = prevLnorm;
    d0 = prevd0;
    double TM = detailed_search_standard(r1, r2, xtm, ytm, xt, targetCa, queryCa, Lq, invmap.data(), t, u, 40,
                                         local_d0_search, true, Lnorm, score_d8, d0, mem);
    free(mem);
    return std::max(TM, TMalnScore);
}
