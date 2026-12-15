// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2023 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#include "libutil/cnsts.h"
#include "libutil/macros.h"
#include "libgenp/gproc/gproc.h"
#include "libgenp/gdats/PM2DVectorFields.h"

#include "libmycu/cucom/cucommon.h"
#include "libmycu/cucom/warpscan.cuh"
#include "libmycu/cuproc/cuprocconf.h"
#include "libmycu/culayout/cuconstant.cuh"
#include "libmycu/custages/stagecnsts.cuh"
#include "libmycu/custages/covariance.cuh"
#include "libmycu/custages/covariance_plus.cuh"
#include "libmycu/custages/covariance_refn.cuh"
#include "libmycu/custages/covariance_dp_refn.cuh"
#include "libmycu/curefine/covariance_complete.cuh"
#include "libmycu/curefine/covariance_refn_complete.cuh"
#include "covariance_dp_refn_complete.cuh"
#include "fbr_clocks.h"
#include <cstdlib>

// One kernel for the four refinements of a DP alignment's fragments.


__device__ int d_ccnocrd = 0;

#ifdef FBR_PHASE_CLOCKS
__device__ unsigned long long fbrClocks[fbrcKinds][fbrcN];
// the first thread's cycles since the last tick, to phase k
#define FBR_TICK(k) do { if(threadIdx.x == 0) { const long long now = clock64(); fbrAcc[k] += now - fbrLast; fbrLast = now; } } while(0)
#else
#define FBR_TICK(k) do {} while(0)
#endif

// The RMSD of fbrProduction1 CalcRMSD_Complete: thread block calculates RMSD; ccmCache, cache for the cross-covariance
// matrix and reuse; Based on the original Kabsch algorithm (see CalcTfmMatrices_Complete);
__device__ __forceinline__
float CalcRMSD_Complete(float* __restrict__ ccmCache)
{
    __shared__ float rr[6];// rrCache[6];


    float nalnposs = ccmCache[twmvNalnposs];

    if(nalnposs <= 0.0f) return 0.0f;

    // calculate query center vector in advance
    if((twmvCVq_0 <= threadIdx.x && threadIdx.x <= twmvCVq_2) ||
       (twmvCV2q_0 <= threadIdx.x && threadIdx.x <= twmvCV2q_2))
        ccmCache[threadIdx.x] = fdividef(ccmCache[threadIdx.x], nalnposs);

    __syncwarp();

    if(threadIdx.x == 0) CalcRmatrix(ccmCache);

    // calculate reference center vector now
    if((twmvCVr_0 <= threadIdx.x && threadIdx.x <= twmvCVr_2) ||
       (twmvCV2r_0 <= threadIdx.x && threadIdx.x <= twmvCV2r_2))
        ccmCache[threadIdx.x] = fdividef(ccmCache[threadIdx.x], nalnposs);

    __syncwarp();


    // NOTE: scale correlation matrix to enable rotation matrix calculation in single precision without overflow and
    // underflow: ScaleRmatrix(ccmCache);
    float scale = GetRScale(ccmCache);
    if(threadIdx.x < twmvEndOfCCMtx)
        ccmCache[threadIdx.x] = fdividef(ccmCache[threadIdx.x], scale);

    __syncwarp();


    // calculate determinant
    float det = CalcDet(ccmCache);

    // calculate the product transposed(R) * R
    if(threadIdx.x == 0) CalcRTR(ccmCache, rr);

    float E_0;// E_0 in Kabsch's 1978 paper
    if(threadIdx.x == 0)
        E_0 = // two variances
            ccmCache[twmvCV2q_0] - SQRD(ccmCache[twmvCVq_0]) +
            ccmCache[twmvCV2q_1] - SQRD(ccmCache[twmvCVq_1]) +
            ccmCache[twmvCV2q_2] - SQRD(ccmCache[twmvCVq_2]) +
            ccmCache[twmvCV2r_0] - SQRD(ccmCache[twmvCVr_0]) +
            ccmCache[twmvCV2r_1] - SQRD(ccmCache[twmvCVr_1]) +
            ccmCache[twmvCV2r_2] - SQRD(ccmCache[twmvCVr_2]);

    __syncwarp();

    // Kabsch: eigenvalues: form characteristic cubic x**3-3*spur*x**2+3*cof*x-det=0
    float spur = (rr[0] + rr[2] + rr[5]) * oneTHIRDf;
    float cof = (((((rr[2] * rr[5] - SQRD(rr[4])) + rr[0] * rr[5]) -
                SQRD(rr[3])) + rr[0] * rr[2]) -
                SQRD(rr[1])) * oneTHIRDf;

    bool abok = (spur > 0.0f);

    float e0, e1, e2;// polynomial roots (eigenvalues)
    e0 = e1 = e2 = spur;

    if(abok && threadIdx.x == 0)
    {   // Kabsch:
        // reduce cubic to standard form y**3-3hy+2g=0 by putting x=y+spur; Kabsch: solve cubic: roots are
        // e[0],e[1],e[2] in decreasing order Kabsch: handle special case of 3 identical roots
        SolveCubic(det, spur, cof, e0, e1, e2);
    }

    e0 = (e0 <= 0.0f)? 0.0f: sqrtf(e0);
    e1 = (e1 <= 0.0f)? 0.0f: sqrtf(e1);
    e2 = (e2 <= 0.0f)? 0.0f: (sqrtf(e2) * ((det < 0.0f)? -1.0f: 1.0f));

    // write rmsd to E_0: NOTE: scale the eigenvalues to get values for the unscaled RTR;
    E_0 -= __fdividef(2.0f * scale * (e0 + e1 + e2), nalnposs);
    E_0 = (E_0 <= 0.0f)? 0.0f: sqrtf(E_0);

    return E_0;
}


// FragmentBasedDPAlignmentRefinement
template<int KIND, bool WRITEFRAGINFO, bool CONDITIONAL>
__global__
void FragmentBasedDPAlignmentRefinement(
    const PairsetId pairset,
    const bool readlocalconv,
    const int nmaxconvit,
    const Buffer b,
    const uint nmaxsubfrags,
    const uint maxnfragfcts,
    const int sfragstep,
    const int softiters)
{
    constexpr bool PRODUCTION = (KIND == fbrProduction1 || KIND == fbrProduction2);
#ifdef FBR_PHASE_CLOCKS
    unsigned long long fbrAcc[fbrcN] = {};
    long long fbrLast = clock64();
#endif
    const uint dbstrndx = blockIdx.x;// reference serial number
    const uint sfragfctxndx = blockIdx.y;// fragment factor x fragment length index
    // fragment factor, and fragment length index (fbrProduction2 reads it below)
    const uint sfragfct = (KIND == fbrProduction2)? sfragfctxndx: sfragfctxndx / nmaxsubfrags;
    uint sfragndx = sfragfctxndx - sfragfct * nmaxsubfrags;
    const uint qryndx = blockIdx.z;// query serial number
    // cache for the cross-covarinace matrix and related data: no bank conflicts as long as inner-most dim is odd
    enum {neffds = twmvEndOfCCDataExt,// effective number of fields
        smidim = (KIND == fbrProduction1)? twmvEndOfCCDataExtPlus: neffds+1};

    enum {nscratch = (KIND == fbrIterative)? twmvEndOfCCDataExt:
        (KIND == fbrProduction2)? 1 + CUS1_TBINITSP_COMPLETEREFINE_XDIM * (CUSF_DPREFINED_SCORE_LSMIDIM + 1):
        smidim * CUS1_TBINITSP_COMPLETEREFINE_XDIM};
    __shared__ float ccmCache[nscratch + twmvEndOfCCDataExt * 2 + nTTranformMatrix];
    float* ccmLast = ccmCache + nscratch;
    float* tfmCache = ccmLast + twmvEndOfCCDataExt;// twmvEndOfCCDataExt>nTTranformMatrix
    float* tfmBest = tfmCache + twmvEndOfCCDataExt;// of size nTTranformMatrix

    int qrylenorg, dbstrlenorg;// original query and reference lengths
    int qrylen, dbstrlen;// pseudo query and reference length, #matched positions
    // distances in positions to the beginnings of the query and reference structures:
    uint /* qrydst, */dbstrdst;
    enum {qrypos = 0, rfnpos = 0};
    int sfragpos, fraglen;


    if(threadIdx.x == 0) {
        ccmCache[6] = b.wrkmemaux[b.AuxIndex(qryndx, 0, tawmvConverged) + dbstrndx];
        if(KIND == fbrIterative) {
            ccmCache[7] = ccmCache[6];
            if(readlocalconv && sfragfctxndx != 0) ccmCache[7] = b.wrkmemaux[b.AuxIndex(qryndx, sfragfctxndx, tawmvConverged) + dbstrndx];
        }
    }

    __syncthreads();

    if((((int)(ccmCache[6])) & (CONVERGED_LOWTMSC_bitval)) || (KIND == fbrIterative && ccmCache[7]))
        // (NOTE: fbrIterative: any type of convergence applies locally and CONVERGED_LOWTMSC_bitval globally); all
        // threads in the block exit;
        return;

    // NOTE: no sync as long ccmCache cell for convergence is not overwritten;

    // NOTE: pps2DLen and pps2DDist assumed to be adjacent: see PM2DVectorFields.h! reuse ccmCache
    if(threadIdx.x < 2) {
        GetDbStrLenDst(pairset, dbstrndx, (int*)ccmCache);
        if(threadIdx.x == 0) ((int*)ccmCache)[2] = GetQueryLength(pairset, PQ(pairset, qryndx, dbstrndx));
    }
    // the molecule type for the final d0
    if(PRODUCTION && threadIdx.x == 0)
        ((int*)ccmCache)[4] = GetDbStrField<INTYPE,pmv2D_Ins_Ch_Ord>(pairset, GetDbStrDst(pairset, dbstrndx));

    // NOTE: use a different warp for structure-specific-formatted data; NOTE: reuse ccmCache to read values written at
    // sfragfct==0: #matched positions, and for fbrProduction2 the best fragment's position and length
    if(threadIdx.x == tawmvNAlnPoss ||
       (KIND == fbrProduction2 && (threadIdx.x == tawmvSubFragPos || threadIdx.x == tawmvSubFragNdx)))
    {
        ccmCache[threadIdx.x] = b.wrkmemaux[b.AuxIndex(qryndx, 0, 0) + threadIdx.x * b.ndbCstrs + dbstrndx];
    }

    __syncthreads();


    dbstrdst = ((int*)ccmCache)[1];
    qrylen = dbstrlen = ccmCache[tawmvNAlnPoss];
    if(KIND == fbrProduction2) {
        sfragpos = (int)(ccmCache[tawmvSubFragPos]) + ((int)sfragfct - (int)(maxnfragfcts>>1)) * sfragstep;
        sfragndx = (int)(ccmCache[tawmvSubFragNdx]);
        if(sfragndx == 0) sfragndx++;
    } else
        sfragpos = sfragfct * sfragstep;
    dbstrlenorg = ((int*)ccmCache)[0];
    qrylenorg = ((int*)ccmCache)[2];
    [[maybe_unused]] const int type = PRODUCTION? GetMoleculeType(((int*)ccmCache)[4]): 0;

    __syncthreads();


    const bool softly = (KIND != fbrProduction2 && 0 < softiters);
    if(softly) {
        // the soft search's start blockIdx.y: the whole alignment, a half (1, 2) or a quarter (3-6), evenly placed
        const int n = qrylen, k = (int)sfragfctxndx;
        fraglen = n; sfragpos = 0;
        if(1 <= k && k <= 2) { fraglen = n >> 1; sfragpos = (k == 1)? 0: n - fraglen; }
        else if(3 <= k) { fraglen = myhdmin(n, myhdmax(4, n >> 2)); sfragpos = ((n - fraglen) * (k - 3)) / 3; }
        if(fraglen < 3 || FBR_SOFT_STARTS <= k)
            // all threads in the block exit
            return;
    } else {
        fraglen = GetFragLength(qrylen, dbstrlen, qrypos, rfnpos, sfragndx);
        if(fraglen < 1)
            // all threads in the block exit
            return;

        if((KIND == fbrProduction2 && sfragpos < 0) ||
           qrylen + sfragstep <= qrypos + sfragpos + fraglen ||
           dbstrlen + sfragstep <= rfnpos + sfragpos + fraglen)
            // all threads in the block exit
            return;
    }


    // threshold calculated for the original lengths
    const float d0 = PRODUCTION? GetD0fin(qrylenorg, dbstrlenorg, type): GetD0(qrylenorg, dbstrlenorg);
    const float d02 = SQRD(d0);
    const float d82 = GetD82(qrylenorg, dbstrlenorg);
    float dst32 = CP_LARGEDST;
    float best = (KIND == fbrIterative)? 0.0f: -1.0f;// best score obtained
    float proxy = 0.0f;// this candidate's first superposition, before the iterations refined it
    constexpr int CHCKDST = PRODUCTION? CHCKDST_NOCHECK: CHCKDST_CHECK;

    // fbrIterative, a discriminator, not a configuration: declare the cache, never fill it, never read it.
    float* alnCache = nullptr;
    if constexpr(KIND == fbrIterative) {
        __shared__ float alnCacheDeclared[nTDPAlignedPoss];
        alnCache = alnCacheDeclared;
        // never taken; without it an unused __shared__ array is removed and the DEAD arm measures nothing
        if(d_ccnocrd == 0x7fffffff) alnCache[threadIdx.x & 5] = 0.0f;
        __syncthreads();
    }

    // fbrProduction1: the RMSD when the fragment being processed represents the full alignment
    bool fullaln = false;
    if constexpr(KIND == fbrProduction1) {
        if(sfragfctxndx == 0) {// also implies sfragndx == 0
            fullaln = true;
            CalcCCMatrices64_DPRefined_Complete<smidim,neffds,true/* EXT */>(qryndx, b, sfragfctxndx, dbstrdst, fraglen,
                qrylen, dbstrlen, qrypos + sfragpos, rfnpos + sfragpos, ccmCache);
            // synced above; save the original ccm data:
            CopyCCMDataToTFM_Complete(ccmCache, ccmLast);
            __syncwarp();
            float rmsd = CalcRMSD_Complete(ccmCache);
            // write rmsd to gmem
            uint mloc = (qryndx * b.ndbCstrs + dbstrndx) * nTDP2OutputAlnData;
            if(threadIdx.x == 0) b.alndatamem[mloc + dp2oadRMSD] = rmsd;// WRITE
            // restore the original ccm data:
            CopyCCMDataToTFM_Complete(ccmLast, ccmCache);
            __syncwarp();
        }
    }
    if(!fullaln)
        CalcCCMatrices64_DPRefined_Complete<smidim,neffds>(qryndx, b, sfragfctxndx, dbstrdst, fraglen, qrylen,
            dbstrlen, qrypos + sfragpos, rfnpos + sfragpos, ccmCache);

    FBR_TICK(fbrcSetup);
    // the soft search: softiters fixed iterations of the TM objective's minorize-maximize step from the start's
    // superposition, every aligned pair weighted (1 + d²/d0²)^-2; no thresholds and no convergence test
    for(int cit = 0; softly && cit <= softiters; cit++)
    {
        if(0 < cit)
            CalcCCMatrices64_DPSoft_Complete<neffds>(qryndx, b, sfragfctxndx, dbstrdst, qrylen, dbstrlen, qrypos,
                rfnpos, d02, ccmCache);
        if(ccmCache[twmvNalnposs] <= 0.0f) break;
        SaveCCMData_Complete(ccmCache, tfmCache, ccmLast);
        __syncwarp();
        CalcTfmMatrices_Complete<false/* TFM_DINV */>(tfmCache, qrylenorg, dbstrlenorg);
        CalcScoresUnrl_DPRefined_Complete<CHCKDST>(
            READCNST_CALC2,
            qryndx, b.ndbCposs, b.dbxpad, b.maxnsteps, sfragfctxndx, dbstrdst,
            qrylen, dbstrlen, qrypos, rfnpos,  d0, d02, d82,
            b.tmpdpdiagbuffers, b.tmpdpalnpossbuffer, tfmCache, ccmCache+1, alnCache, 0);
        if(KIND == fbrIterative && cit == 0) proxy = ccmCache[1];
        SaveLocalBestScoreAndTM(best, ccmCache[1]/* score */, tfmCache, tfmBest);
        __syncthreads();
    }
    for(int cit = 0; !softly && cit < nmaxconvit + 2; cit++)
    {
#ifdef FBR_PHASE_CLOCKS
        fbrAcc[fbrcIterations]++;
#endif
        if(0 < cit) {
            CalcCCMatrices64_DPRefinedExtended_Complete<smidim,neffds>((cit < 2)? READCNST_CALC: READCNST_CALC2,
                qryndx, b, sfragfctxndx, dbstrdst, qrylen, dbstrlen, qrypos, rfnpos, d0, dst32, ccmCache, alnCache, 0);

            CheckConvergence64Refined_Complete(ccmCache, ccmLast);
            FBR_TICK(fbrcCC);
            if(ccmLast[0]) break;// converged
            __syncthreads();// prevent overwriting ccmLast[0]
        }

        // NOTE: synced above and below before ccmCache gets updated;
        if(ccmCache[twmvNalnposs] < 1.0f) break;

        SaveCCMData_Complete(ccmCache, tfmCache, ccmLast);
        // NOTE: tfmCache updated by the first warp; NOTE: CalcTfmMatrices_Complete uses only the first warp; NOTE:
        // ccmLast not used until the first syncthreads below;
        __syncwarp();

        CalcTfmMatrices_Complete<false/* TFM_DINV */>(tfmCache, qrylenorg, dbstrlenorg);
        // all threads synced and see the tfm
        FBR_TICK(fbrcKabsch);

        CalcScoresUnrl_DPRefined_Complete<CHCKDST>(
            (cit < 1)? READCNST_CALC: READCNST_CALC2,
            qryndx, b.ndbCposs, b.dbxpad, b.maxnsteps, sfragfctxndx, dbstrdst,
            qrylen, dbstrlen, qrypos, rfnpos,  d0, d02, d82,
            b.tmpdpdiagbuffers, b.tmpdpalnpossbuffer, tfmCache, ccmCache+1, alnCache, 0);

        // distance threshold for at least three aligned pairs:
        dst32 = ccmCache[2];

        if(KIND == fbrIterative && cit == 0) proxy = ccmCache[1];// the ranking a cheap pass could have produced

        // NOTE: no sync inside:
        SaveLocalBestScoreAndTM(best, ccmCache[1]/* score */, tfmCache, tfmBest);

        // sync all threads to see dst32 (and prevent overwriting the cache):
        __syncthreads();
        FBR_TICK(fbrcScore);
    }

    if constexpr(PRODUCTION) {
        // calculate the score for the larger structure of the two: threshold calculated for the greater length
        const int greaterlen = myhdmax(qrylenorg, dbstrlenorg);
        const float g0 = GetD0fin(greaterlen, greaterlen, type);
        const float g02 = SQRD(g0);
        float gbest = best;// score calculated for the other structure

        if(qrylenorg != dbstrlenorg) {
            CalcScoresUnrl_DPRefined_Complete<CHCKDST_NOCHECK>(
                READCNST_CALC2,
                qryndx, b.ndbCposs, b.dbxpad, b.maxnsteps, sfragfctxndx, dbstrdst,
                qrylen, dbstrlen, qrypos, rfnpos,  g0, g02, d82,
                b.tmpdpdiagbuffers, b.tmpdpalnpossbuffer, tfmBest, ccmCache+1);
            gbest = ccmCache[1];// score
        }

        // NOTE: synced either after the last cit or convergence check:
        SaveBestScoreAndTM_Complete<WRITEFRAGINFO,CONDITIONAL,true/* QR */>(
            best,  qryndx, dbstrndx, b.ndbCstrs,
            b.maxnsteps, sfragfctxndx, sfragndx, sfragpos,
            tfmBest, b.wrkmemtmibest, b.wrkmemaux, gbest);
    } else {
        // Record the ranking next to the score it produced, so pruning here can be measured the way it was for the
        // fragment search.
        if(KIND == fbrIterative && threadIdx.x == 0 && 0.0f < best) {
            b.wrkmemaux[b.AuxIndex(qryndx, sfragfctxndx, 0) + tawmvFragProxy * b.ndbCstrs + dbstrndx] = proxy;
        }

        // NOTE: synced either after the last cit or convergence check:
        SaveBestScoreAndTM_Complete<WRITEFRAGINFO,CONDITIONAL>(
            best,  qryndx, dbstrndx, b.ndbCstrs,
            b.maxnsteps, sfragfctxndx, sfragndx, sfragpos,
            tfmBest, b.wrkmemtmibest, b.wrkmemaux);
    }
#ifdef FBR_PHASE_CLOCKS
    FBR_TICK(fbrcFinal);
    fbrAcc[fbrcBlocks] = 1;
    if(threadIdx.x == 0)
        for(int k = 0; k < fbrcN; k++) atomicAdd(&fbrClocks[KIND][k], fbrAcc[k]);
#endif
}

#ifdef FBR_PHASE_CLOCKS
void TakeFbrClocks(unsigned long long out[fbrcKinds][fbrcN])
{
    MYCUDACHECK(cudaDeviceSynchronize());
    MYCUDACHECK(cudaMemcpyFromSymbol(out, fbrClocks, sizeof(fbrClocks)));
    static const unsigned long long zeros[fbrcKinds][fbrcN] = {};
    MYCUDACHECK(cudaMemcpyToSymbol(fbrClocks, zeros, sizeof(zeros)));
}
#endif

// Instantiations
#define INSTANTIATE_FragmentBasedDPAlignmentRefinement(tpKIND,tpWRITEFRAGINFO,tpCONDITIONAL) \
    template __global__ void FragmentBasedDPAlignmentRefinement<tpKIND,tpWRITEFRAGINFO,tpCONDITIONAL>( \
        const PairsetId pairset, \
        const bool readlocalconv, \
        const int nmaxconvit, \
        const Buffer b, \
        const uint nmaxsubfrags, \
        const uint maxnfragfcts, \
        const int sfragstep, \
        const int softiters);

INSTANTIATE_FragmentBasedDPAlignmentRefinement(fbrIterative,false/* true */,true);
INSTANTIATE_FragmentBasedDPAlignmentRefinement(fbrIterative,false/* true */,false);
INSTANTIATE_FragmentBasedDPAlignmentRefinement(fbrFinal,true,false);
INSTANTIATE_FragmentBasedDPAlignmentRefinement(fbrProduction1,true,false);
INSTANTIATE_FragmentBasedDPAlignmentRefinement(fbrProduction2,false,false);
