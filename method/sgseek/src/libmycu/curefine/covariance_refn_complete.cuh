// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2023 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#ifndef __covariance_refn_complete_cuh__
#define __covariance_refn_complete_cuh__

#include "libutil/macros.h"
#include "libgenp/gproc/gproc.h"
#include "libgenp/gdats/PM2DVectorFields.h"
#include "libmycu/cucom/cucommon.h"
#include "libmycu/cuproc/cuprocconf.h"
#include "libmycu/custages/fragment.cuh"
#include "libmycu/custages/stagecnsts.cuh"
#include "libmycu/custages/covariance.cuh"
#include "libmycu/custages/covariance_plus.cuh"
#include "libmycu/custages/covariance_refn.cuh"
#include "libmycu/custages/covariance_dp_refn.cuh"
#include "libmycu/custages/transform.cuh"
#include "libmycu/custages/scoring.cuh"

// FragmentBasedAlignmentRefinement: refine alignment and its boundaries within the single kernel's actions to obtain
// favorable superposition;
template<bool WRITEFRAGINFO, bool TFM_DINV>
__global__
void FragmentBasedAlignmentRefinement(
    const PairsetId pairset,
    const int nmaxconvit,
    const Buffer b,
    const uint nmaxsubfrags,
    const int sfragstep,
    const int maxalnmax);

// SaveCCMData_Complete: save cross-covariance data to two additional buffers;
__device__ __forceinline__
void SaveCCMData_Complete(
    const float* __restrict__ ccmCache,
    float* __restrict__ tfmCache,
    float* __restrict__ ccmLast)
{
    if(threadIdx.x < twmvEndOfCCDataExt) tfmCache[threadIdx.x] = ccmCache[threadIdx.x];
    // use a different warp
    if(threadIdx.x < twmvEndOfCCDataExt)
        ccmLast[threadIdx.x] = ccmCache[threadIdx.x];
}

// CheckConvergence64Refined_Complete
__device__ __forceinline__
void CheckConvergence64Refined_Complete(
    const float* __restrict__ ccmCache,
    float* __restrict__ ccmLast)
{
    // effective number of fields (16):
    enum {neffds = twmvEndOfCCDataExt};
    int fldval = 0;

    if(threadIdx.x < neffds) {
        float dat1 = ccmCache[threadIdx.x];
        float dat2 = ccmLast[threadIdx.x];
        // convergence criterion for all fields: |a-b| / min{|a|,|b|} < epsilon
        if(fabsf(dat1-dat2) < myhdmin(fabsf(dat1), fabsf(dat2)) * RM_CONVEPSILON)
            fldval = 1;
    }

    // NOTE: warp reduction within each section of neffds values in the warp!!
    fldval += __shfl_down_sync(0xffffffff, fldval, 8, neffds);
    fldval += __shfl_down_sync(0xffffffff, fldval, 4, neffds);
    fldval += __shfl_down_sync(0xffffffff, fldval, 2, neffds);
    fldval += __shfl_down_sync(0xffffffff, fldval, 1, neffds);

    // write the convergence flag back to ccmLast:
    if(threadIdx.x == 0) {
        ccmLast[0] = 0.0f;
        if(neffds <= fldval) ccmLast[0] = 1.0f;
    }

    // make all threads in the block see the convergence flag:
    __syncthreads();
}

// CalcCCMatrices64Refined_Complete: calculate cross-covariance matrix between the query and reference structures for
// refinement, i.e.
template<int SMIDIM, int NEFFDS>
__device__ __forceinline__
void CalcCCMatrices64Refined_Complete(const PairsetId pairset,
    const uint qrydst,
    const uint dbstrdst,
    const int fraglen,
    int qrylen, int dbstrlen,
    int qrypos, int rfnpos,
    float* __restrict__  ccmCache)
{
    // update positions and assign virtual query and reference lengths:
    UpdateLengths(qrylen, dbstrlen, qrypos, rfnpos, fraglen);

    // Accumulate in registers.
    float creg[NEFFDS];
    #pragma unroll
    for(int i = 0; i < NEFFDS; i++) creg[i] = 0.0f;

    // no sync as long as each thread works in its own memory space


    // manually unroll along data blocks:
    for(qrypos += threadIdx.x, rfnpos += threadIdx.x;
        qrypos < qrylen && rfnpos < dbstrlen;
        qrypos += blockDim.x, rfnpos += blockDim.x)
    {
        UpdateCCMOneAlnPosReg<NEFFDS>(pairset, // no sync.
            qrydst + qrypos, dbstrdst + rfnpos,
            creg
        );
    }

    // one warp a block: reduce the registers directly, same values in the same order
    #pragma unroll
    for(int i = 0; i < twmvEndOfCCData; i++) {
        float sum = mywarpreducesum(creg[i]);
        // write to the first SMEM data field
        if(threadIdx.x == 0) ccmCache[i] = sum;
    }

    // one thread writes nalnposs
    if(threadIdx.x == 0)
        ccmCache[twmvNalnposs] = fraglen;

    // make all threads in the block see the changes
    __syncthreads();
}

// CalcScoresUnrlRefined_Complete
__device__ __forceinline__
void CalcScoresUnrlRefined_Complete(
    const PairsetId pairset,
    const int READCNST,
    const uint qryndx,
    const Buffer& b,
    const uint sfragfctxndx,
    const uint qrydst,
    const uint dbstrdst,
    int qrylen,
    int dbstrlen,
    const int qrypos,
    const int rfnpos,
    const float d0,
    const float d02,
    const float d82,
    const float* __restrict__ tfmCache,
    float* __restrict__  scvCache)
{
    enum {lsmidim = 3};// three minimum distance values
    // NOTE: scvCache assumed to have space for blockDim.x*(lsmidim+1) entries
    float* dstCache = scvCache + blockDim.x;

    // initialize cache
    scvCache[threadIdx.x] = 0.0f;

    // initialize cache of distances:
    #pragma unroll
    for(int i = 0; i < lsmidim; i++)
        dstCache[threadIdx.x * lsmidim + i] = CP_LARGEDST;

    __syncthreads();

    const gtoff_t mloc = ((gtoff_t)qryndx * b.maxnsteps + sfragfctxndx) * b.ndbCposs;

    // manually unroll along data blocks: pos0, position index starting from 0
    for(int pos0 = threadIdx.x; qrypos + pos0 < qrylen && rfnpos + pos0 < dbstrlen;
        pos0 += blockDim.x)
    {
        // calculated distance is written to to gmem: SAVEPOS_SAVE
        float dst =
        UpdateOneAlnPosScore<SAVEPOS_SAVE,CHCKDST_CHECK>(pairset, // no sync;
            d02, d82,
            qrydst + qrypos + pos0,// query position
            dbstrdst + rfnpos + pos0,// reference position
            mloc + dbstrdst + pos0,// position for scores
            tfmCache,// tfm. mtx.
            scvCache,// score cache
            b.tmpdpdiagbuffers// scores/dsts written to gmem
        );
        // store three min distance values
        if(READCNST == READCNST_CALC)
            StoreMinDst(dstCache + threadIdx.x * lsmidim, dst);
    }

    // sync now:
    __syncthreads();

    // unroll until reaching warpSize for(int xdim = (blockDim.x>>1); xdim >= 32; xdim >>= 1) {
    for(int xdim = (CUS1_TBINITSP_COMPLETEREFINE_XDIM>>1); xdim >= 32; xdim >>= 1) {
        int tfield = threadIdx.x * lsmidim;
        if(threadIdx.x < xdim) {
            scvCache[threadIdx.x] += scvCache[threadIdx.x + xdim];
            StoreMinDstSrc(dstCache + tfield, dstCache + tfield + xdim * lsmidim);
        }
        __syncthreads();
    }

    // unroll warp for the score
    if(threadIdx.x < 32/* warpSize */) {
        float sum = scvCache[threadIdx.x];
        sum = mywarpreducesum(sum);
        // write to the first SMEM data field
        if(threadIdx.x == 0) scvCache[0] = sum;
    }

    // unroll warp for min distances
    if(READCNST == READCNST_CALC)
    if(threadIdx.x < 32/* warpSize */) {
        for(int xdim = (32>>1); xdim >= 1; xdim >>= 1) {
            int tfield = threadIdx.x * lsmidim;
            if(threadIdx.x < xdim)
                StoreMinDstSrc(dstCache + tfield, dstCache + tfield + xdim * lsmidim);
            __syncwarp();
        }
    }

    // write the minimum score that ensures at least 3 aligned positions: NOTE: process onced synced (above):
    if(READCNST == READCNST_CALC)
    if(threadIdx.x == 2) {
        float d0s = GetD0s(d0) + ((READCNST == READCNST_CALC2)? 1.0f: -1.0f);
        float d02s = SQRD(d0s);

        float min3 = dstCache[threadIdx.x];

        if(CP_LARGEDST_cmp < min3 || min3 < d02s ||
           GetGplAlnLength(qrylen, dbstrlen, qrypos, rfnpos) <= 3)
            // max number of alignment positions (GetGplAlnLength) <3; use the dfault threshold
            min3 = d02s;
        else {// round the 3rd minimum score according to the below:
            // obtained from (d0s + k*0.5)^2 >= min3 (squared distance)
            min3 = d0s + ceilf((sqrtf(min3) - d0s) * 2.0f) * 0.5f;
            min3 = SQRD(min3);
        }

        // write min3 to scvCache[1] as scvCache[0] is reserved for the score:
        scvCache[1] = min3;
    }

    // make the block's all threads see the reduced score scvCache[0] and distance scvCache[1]:
    __syncthreads();
}

// SaveLocalBestScoreAndTM
__device__ __forceinline__
void SaveLocalBestScoreAndTM(
    float& best,
    const float score,
    const float* __restrict__ tfmCache,
    float* __restrict__ tfmBest)
{
    const bool bwrite = (best < score);

    if(bwrite) best = score;

    // save transformation matrix
    if(bwrite && threadIdx.x < nTTranformMatrix)
        tfmBest[threadIdx.x] = tfmCache[threadIdx.x];
}

// CalcCCMatrices64RefinedExtended_Complete
template<int SMIDIM, int NEFFDS>
__device__ __forceinline__
void CalcCCMatrices64RefinedExtended_Complete(
    const PairsetId pairset,
    const int READCNST,
    const uint qryndx,
    const Buffer& b,
    const uint sfragfctxndx,
    const uint qrydst,
    const uint dbstrdst,
    const int qrylen,
    const int dbstrlen,
    const int qrypos,
    const int rfnpos,
    const float d0,
    const float dst32,
    float* __restrict__  ccmCache)
{
    // accumulate in registers; see the note in the scan above
    float creg[NEFFDS];
    #pragma unroll
    for(int i = 0; i < NEFFDS; i++) creg[i] = 0.0f;

    // no sync as long as each thread works in its own memory space

    float d02s = dst32;

    if(READCNST != READCNST_CALC) {
        float d0s = GetD0s(d0) + 1.0f;
        d02s = SQRD(d0s);
    }

    const gtoff_t mloc = ((gtoff_t)qryndx * b.maxnsteps + sfragfctxndx) * b.ndbCposs;

    // manually unroll along data blocks: pos0, position index starting from 0
    for(int pos0 = threadIdx.x; qrypos + pos0 < qrylen && rfnpos + pos0 < dbstrlen;
        pos0 += blockDim.x)
    {
        UpdateCCMOneAlnPosExtendedReg<NEFFDS>(pairset, // no sync;
            d02s,
            qrydst + qrypos + pos0,// query position
            dbstrdst + rfnpos + pos0,// reference position
            mloc + dbstrdst + pos0,// position for scores
            b.tmpdpdiagbuffers,// scores/dsts
            creg// reduction output, in registers
        );
    }

    // one warp a block: reduce the registers directly, same values in the same order
    #pragma unroll
    for(int i = 0; i < NEFFDS; i++) {
        float sum = mywarpreducesum(creg[i]);
        // write to the first SMEM data field
        if(threadIdx.x == 0) ccmCache[i] = sum;
    }

    // make all threads in the block see the changes
    __syncthreads();
}


template<bool WRITEFRAGINFO, bool CONDITIONAL, bool QR = false>
__device__ __forceinline__
void SaveBestScoreAndTM_Complete(
    float best,
    const uint qryndx,
    const uint dbstrndx,
    const uint ndbCstrs,
    const uint maxnsteps,
    const uint sfragfctxndx,
    const uint sfragndx,
    const int sfragpos,
    const float* __restrict__ tfmCache,
    float* __restrict__ wrkmemtmibest,
    float* __restrict__ wrkmemaux,
    const float gbest = 0.0f)
{
    if(!QR && best <= 0.0f) return;

    float currentbest = QR? -1.0f: 0.0f;

    // save best score
    if(threadIdx.x == 0)
    {
        const uint mloc = ((qryndx * maxnsteps + sfragfctxndx) * nTAuxWorkingMemoryVars) * ndbCstrs;

        if(CONDITIONAL)
            currentbest = wrkmemaux[mloc + tawmvBestScore * ndbCstrs + dbstrndx];

        if(currentbest < best) {
            wrkmemaux[mloc + tawmvBestScore * ndbCstrs + dbstrndx] = best;
            // reuse the tawmvBest0 field, which has been used only in DP-based refinement
            if(QR) wrkmemaux[mloc + tawmvBest0 * ndbCstrs + dbstrndx] = gbest;
            if(WRITEFRAGINFO) {
                wrkmemaux[mloc + tawmvSubFragNdxCurrent * ndbCstrs + dbstrndx] = sfragndx;
                wrkmemaux[mloc + tawmvSubFragPosCurrent * ndbCstrs + dbstrndx] = sfragpos;
            }
        }
    }

    currentbest = __shfl_sync(0xffffffff, currentbest, 0/* srcLane */);

    // save transformation matrix
    if(currentbest < best && threadIdx.x < nTTranformMatrix) {
        const uint mloc = ((qryndx * maxnsteps + sfragfctxndx) * ndbCstrs + dbstrndx) * nTTranformMatrix;
        wrkmemtmibest[mloc + threadIdx.x] = tfmCache[threadIdx.x];
    }
}


#endif// __covariance_refn_complete_cuh__
