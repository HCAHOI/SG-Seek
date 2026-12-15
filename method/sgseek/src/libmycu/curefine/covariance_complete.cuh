// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2023 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#ifndef __covariance_complete_cuh__
#define __covariance_complete_cuh__

#include "libutil/macros.h"
#include "libgenp/gproc/gproc.h"
#include "libgenp/gdats/PM2DVectorFields.h"
#include "libmycu/cucom/cucommon.h"
#include "libmycu/cuproc/cuprocconf.h"
#include "libmycu/custages/fragment.cuh"
#include "libmycu/custages/stagecnsts.cuh"
#include "libmycu/custages/covariance.cuh"
#include "libmycu/custages/covariance_plus.cuh"
#include "libmycu/custages/scoring.cuh"

// FindGaplessAlignedFragment: search for suboptimal superposition and identify fragments for further refinement;
template<bool TFM_DINV>
__global__
void FindGaplessAlignedFragment(
    const PairsetId pairset,
    const Buffer b,
    const int arg1,
    // n1
    const int arg2,
    // step
    const int arg3,
    const int firstround);

// SaveCCMData_Complete: save cross-covariance data to two additional buffers;
__device__ __forceinline__
void CopyCCMDataToTFM_Complete(
    const float* __restrict__ ccmCache,
    float* __restrict__ tfmCache)
{
    if(threadIdx.x < twmvEndOfCCDataExt)
        tfmCache[threadIdx.x] = ccmCache[threadIdx.x];
}

// CalcTfmMatricesHelper_Complete: thread block calculates a tranformation matrix; ccmCache, cache for the
// cross-covariance matrix and reuse; NOTE: Based on the original Kabsch algorithm:
/* c CALCULATES A BEST ROTATION & TRANSLATION BETWEEN TWO VECTOR SETS c SUCH THAT U*X+T IS THE CLOSEST
 * APPROXIMATION TO Y. */
__device__ __forceinline__
void CalcTfmMatricesHelper_Complete(
    float* __restrict__ ccmCache, float nalnposs)
{
    __shared__ float aCache[twmvEndOfCCMtx];
    __shared__ float rr[6];// rrCache[6];

    // initialize matrix a; NOTE: only valid when indices start from 0
    if(threadIdx.x == 0) RotMtxToIdentity(aCache);

    // calculate query center vector in advance
    if(twmvCVq_0 <= threadIdx.x && threadIdx.x <= twmvCVq_2)
        ccmCache[threadIdx.x] = fdividef(ccmCache[threadIdx.x], nalnposs);

    __syncwarp();

    if(threadIdx.x == 0) CalcRmatrix(ccmCache);

    // calculate reference center vector now
    if(twmvCVr_0 <= threadIdx.x && threadIdx.x <= twmvCVr_2)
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

    __syncwarp();

    // Kabsch: eigenvalues: form characteristic cubic x**3-3*spur*x**2+3*cof*x-det=0
    float spur = (rr[0] + rr[2] + rr[5]) * oneTHIRDf;
    float cof = (((((rr[2] * rr[5] - SQRD(rr[4])) + rr[0] * rr[5]) -
                SQRD(rr[3])) + rr[0] * rr[2]) -
                SQRD(rr[1])) * oneTHIRDf;

    bool abok = (spur > 0.0f);

    if(abok && threadIdx.x == 0)
    {   // Kabsch:
        // reduce cubic to standard form y**3-3hy+2g=0 by putting x=y+spur

        // Kabsch: solve cubic: roots are e[0],e[1],e[2] in decreasing order Kabsch: handle special case of 3 identical
        // roots
        float e0, e1, e2;
        if(SolveCubic(det, spur, cof, e0, e1, e2))
        {
            // Kabsch: eigenvectors almost always this branch gets executed
            CalcPartialA_Reg<0>(e0, rr, aCache);
            CalcPartialA_Reg<2>(e2, rr, aCache);
            abok = CalcCompleteA(e0, e1, e2, aCache);
        }
        if(abok) {
            // Kabsch: rotation matrix
            abok = CalcRotMtx(aCache, ccmCache);
        }
    }

    if(!abok && threadIdx.x == 0) RotMtxToIdentity(ccmCache);

    // Kabsch: translation vector NOTE: scaling translation vector would be needed if the data vectors were scaled
    // previously so that transformation is applied in the original coordinate space
    if(threadIdx.x == 0) CalcTrlVec(ccmCache);
}

// CalcTfmMatrices_Complete
template<bool DOUBLY_INVERTED = false>
__device__ __forceinline__
void CalcTfmMatrices_Complete(
    float* __restrict__ ccmCache, int qrylen, int dbstrlen)
{

    float nalnposs = ccmCache[twmvNalnposs];

    if(nalnposs <= 0.0f)
        return;// all threads exit

    if(DOUBLY_INVERTED && (qrylen < dbstrlen)) {
        TransposeRotMtx(ccmCache);
        myhdswap(ccmCache[twmvCVq_0], ccmCache[twmvCVr_0]);
        myhdswap(ccmCache[twmvCVq_1], ccmCache[twmvCVr_1]);
        myhdswap(ccmCache[twmvCVq_2], ccmCache[twmvCVr_2]);
        __syncthreads();
    }

    CalcTfmMatricesHelper_Complete(ccmCache, nalnposs);
    __syncthreads();

    if(DOUBLY_INVERTED && (qrylen < dbstrlen)) {
        InvertRotMtx(ccmCache);
        InvertTrlVec(ccmCache);
        __syncthreads();
    }
}


// The lane mapping (SGSEEK_LANEMAP).

// CalcCCMatrices64_Lane: the unmasked sweep, one candidate in one lane; the sixteen running sums are the lane's own
// registers and are not reduced;
template<int NEFFDS>
__device__ __forceinline__
void CalcCCMatrices64_Lane(const PairsetId pairset,
    const uint qrydst,
    const uint dbstrdst,
    const float nalnposs,
    int qrylen, int dbstrlen,
    int qrypos, int rfnpos,
    float (&creg)[NEFFDS])
{
    #pragma unroll
    for(int i = 0; i < NEFFDS; i++) creg[i] = 0.0f;

    for(; qrypos < qrylen && rfnpos < dbstrlen; qrypos++, rfnpos++)
        UpdateCCMOneAlnPosReg<NEFFDS>(pairset, qrydst + qrypos, dbstrdst + rfnpos, creg);

    // the count is known in advance here, as in the warp mapping
    creg[twmvNalnposs] = nalnposs;
}


template<int NEFFDS>
__device__ __forceinline__
void CalcCCMatrices64Extended_Lane(const PairsetId pairset,
    const uint qrydst,
    const uint dbstrdst,
    const int qrylen, const int dbstrlen,
    int qrypos, int rfnpos,
    const float dst32,
    const float* __restrict__ tfm,
    float (&creg)[NEFFDS])
{
    #pragma unroll
    for(int i = 0; i < NEFFDS; i++) creg[i] = 0.0f;

    for(; qrypos < qrylen && rfnpos < dbstrlen; qrypos++, rfnpos++)
    {
        float qx = GetQueryCoord<pmv2DX>(pairset, qrydst + qrypos);
        float qy = GetQueryCoord<pmv2DY>(pairset, qrydst + qrypos);
        float qz = GetQueryCoord<pmv2DZ>(pairset, qrydst + qrypos);

        float rx = GetDbStrCoord<pmv2DX>(pairset, dbstrdst + rfnpos);
        float ry = GetDbStrCoord<pmv2DY>(pairset, dbstrdst + rfnpos);
        float rz = GetDbStrCoord<pmv2DZ>(pairset, dbstrdst + rfnpos);

        // NOTE: computed from the raw coordinates, as the scoring sweep does, NOTE: before any bf16 rounding is applied
        // to the covariance inputs
        if(dst32 < transform_and_distance2(tfm, qx, qy, qz,  rx, ry, rz))
            continue;// distant positions do not contribute to cross-covariance

        UpdateCCMCacheExtendedReg<NEFFDS>(creg,  qx, qy, qz,  rx, ry, rz);
    }
}

// CalcTfmMatricesHelper_Lane: CalcTfmMatricesHelper_Complete with every threadIdx.x guard removed and every __syncwarp
// dropped; aCache and rr were shared across the block and are the lane's own here;
__device__ __forceinline__
void CalcTfmMatricesHelper_Lane(
    float* __restrict__ ccmCache, float* __restrict__ aCache, float nalnposs)
{
    float rr[6];

    RotMtxToIdentity(aCache);

    ccmCache[twmvCVq_0] = fdividef(ccmCache[twmvCVq_0], nalnposs);
    ccmCache[twmvCVq_1] = fdividef(ccmCache[twmvCVq_1], nalnposs);
    ccmCache[twmvCVq_2] = fdividef(ccmCache[twmvCVq_2], nalnposs);

    CalcRmatrix(ccmCache);

    ccmCache[twmvCVr_0] = fdividef(ccmCache[twmvCVr_0], nalnposs);
    ccmCache[twmvCVr_1] = fdividef(ccmCache[twmvCVr_1], nalnposs);
    ccmCache[twmvCVr_2] = fdividef(ccmCache[twmvCVr_2], nalnposs);

    // NOTE: scale the correlation matrix so that the rotation matrix can be calculated in single precision without
    // overflow and underflow
    float scale = GetRScale(ccmCache);
    #pragma unroll
    for(int i = 0; i < twmvEndOfCCMtx; i++)
        ccmCache[i] = fdividef(ccmCache[i], scale);

    float det = CalcDet(ccmCache);

    CalcRTR(ccmCache, rr);

    // Kabsch: eigenvalues: form characteristic cubic x**3-3*spur*x**2+3*cof*x-det=0
    float spur = (rr[0] + rr[2] + rr[5]) * oneTHIRDf;
    float cof = (((((rr[2] * rr[5] - SQRD(rr[4])) + rr[0] * rr[5]) -
                SQRD(rr[3])) + rr[0] * rr[2]) -
                SQRD(rr[1])) * oneTHIRDf;

    bool abok = (spur > 0.0f);

    if(abok)
    {
        float e0, e1, e2;
        if(SolveCubic(det, spur, cof, e0, e1, e2))
        {
            CalcPartialA_Reg<0>(e0, rr, aCache);
            CalcPartialA_Reg<2>(e2, rr, aCache);
            abok = CalcCompleteA(e0, e1, e2, aCache);
        }
        if(abok) abok = CalcRotMtx(aCache, ccmCache);
    }

    if(!abok) RotMtxToIdentity(ccmCache);

    CalcTrlVec(ccmCache);
}

// CalcTfmMatrices_Lane: CalcTfmMatrices_Complete without the barriers;
template<bool DOUBLY_INVERTED = false>
__device__ __forceinline__
void CalcTfmMatrices_Lane(
    float* __restrict__ ccmCache, float* __restrict__ aCache,
    int qrylen, int dbstrlen)
{
    float nalnposs = ccmCache[twmvNalnposs];

    if(nalnposs <= 0.0f) return;

    if(DOUBLY_INVERTED && (qrylen < dbstrlen)) {
        TransposeRotMtx(ccmCache);
        myhdswap(ccmCache[twmvCVq_0], ccmCache[twmvCVr_0]);
        myhdswap(ccmCache[twmvCVq_1], ccmCache[twmvCVr_1]);
        myhdswap(ccmCache[twmvCVq_2], ccmCache[twmvCVr_2]);
    }

    CalcTfmMatricesHelper_Lane(ccmCache, aCache, nalnposs);

    if(DOUBLY_INVERTED && (qrylen < dbstrlen)) {
        InvertRotMtx(ccmCache);
        InvertTrlVec(ccmCache);
    }
}


template<int SAVEPOS>
__device__ __forceinline__
float CalcScoresUnrl_Lane(const PairsetId pairset,
    const int READCNST,
    const uint qrydst,
    const uint dbstrdst,
    const float maxnalnposs,
    int qrylen, int dbstrlen,
    int qrypos, int rfnpos,
    const float d0, const float d02,
    const float* __restrict__ tfm,
    float& dst32)
{
    enum {lsmidim = 3};// three minimum distance values
    float scv = 0.0f;
    float dreg[lsmidim];
    #pragma unroll
    for(int i = 0; i < lsmidim; i++) dreg[i] = CP_LARGEDST;

    for(; qrypos < qrylen && rfnpos < dbstrlen; qrypos++, rfnpos++)
    {
        float dst = transform_and_distance2(tfm,
            GetQueryCoord<pmv2DX>(pairset, qrydst + qrypos),
            GetQueryCoord<pmv2DY>(pairset, qrydst + qrypos),
            GetQueryCoord<pmv2DZ>(pairset, qrydst + qrypos),
            GetDbStrCoord<pmv2DX>(pairset, dbstrdst + rfnpos),
            GetDbStrCoord<pmv2DY>(pairset, dbstrdst + rfnpos),
            GetDbStrCoord<pmv2DZ>(pairset, dbstrdst + rfnpos));

        scv += GetPairScore(d02, dst);

        if(SAVEPOS == SAVEPOS_SAVE)
            StoreMinDstReg(dreg, dst);
    }

    // the minimum score that ensures at least three aligned positions
    if(SAVEPOS == SAVEPOS_SAVE) {
        float d02s = GetD02s(d0);
        if(READCNST == READCNST_CALC2) d02s += D02s_PROC_INC;

        float min3 = dreg[2];

        if(CP_LARGEDST_cmp < min3 || min3 < d02s || maxnalnposs <= 3.0f)
            min3 = d02s;
        else// round the 3rd minimum score to the next multiple of 0.5
            min3 = d02s + ceilf((min3 - d02s) * 2.0f) * 0.5f;

        dst32 = min3;
    }

    return scv;
}

// SaveBestScoreAndPositions_Lane
__device__ __forceinline__
void SaveBestScoreAndPositions_Lane(
    float best,
    float proxy,
    const uint qryndx,
    const uint dbstrndx,
    const Buffer& b,
    const uint sfragfct,
    const int qrypos,
    const int rfnpos)
{
    int lane = threadIdx.x & 31;
    int wlane = lane;
    float wbest = best;

    #pragma unroll
    for(int s = 16; s >= 1; s >>= 1) {
        float obest = __shfl_down_sync(0xffffffffu, wbest, s);
        int olane = __shfl_down_sync(0xffffffffu, wlane, s);
        if(wbest < obest) { wbest = obest; wlane = olane; }
    }

    wlane = __shfl_sync(0xffffffffu, wlane, 0);

    if(lane != wlane) return;

    if(best <= 0.0f) return;

    const uint mloc = ((qryndx * b.maxnsteps + sfragfct) * nTAuxWorkingMemoryVars) * b.ndbCstrs;
    float currentbest = b.wrkmemaux[mloc + tawmvBestScore * b.ndbCstrs + dbstrndx];
    if(currentbest < best) {
        b.wrkmemaux[mloc + tawmvBestScore * b.ndbCstrs + dbstrndx] = best;
        b.wrkmemaux[mloc + tawmvQRYpos * b.ndbCstrs + dbstrndx] = qrypos;
        b.wrkmemaux[mloc + tawmvRFNpos * b.ndbCstrs + dbstrndx] = rfnpos;
        b.wrkmemaux[mloc + tawmvFragProxy * b.ndbCstrs + dbstrndx] = proxy;
    }
}


#endif// __covariance_complete_cuh__
