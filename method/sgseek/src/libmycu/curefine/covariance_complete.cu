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
#include "covariance_complete.cuh"


__device__ unsigned long long d_fragblocks_ = 0;
__device__ unsigned long long d_fragposs_ = 0;

// FindGaplessAlignedFragment
#ifndef SGSEEK_FRAGCUT
#   define SGSEEK_FRAGCUT 9
#endif

// SGSEEK_LANEMAP gives one candidate to one lane instead of one candidate to one warp.

// arg3 carries nlocsteps, the number of fragment factors this launch covers, so that the tail lanes of the last y-block
// can be predicated off; the three position functors all ignore their arg3.
template<bool TFM_DINV>
__global__ __launch_bounds__(CUS1_TBINITSP_FRAGLANE_XDIM)
void FindGaplessAlignedFragment(const PairsetId pairset,
    const Buffer b,
    const int arg1,// n1
    const int arg2,// step
    const int arg3,// nlocsteps
    const int /* firstround */)
{
    const uint dbstrndx = blockIdx.x;// reference serial number
    const uint qryndx = blockIdx.z;// query serial number
    const uint sfragfct = blockIdx.y * blockDim.x + threadIdx.x;// fragment factor

    enum {neffds = twmvEndOfCCDataExt};

    // the only shared memory and the only barrier in the kernel
    __shared__ int lenCache[4];
    __shared__ float cnvCache;

    if(threadIdx.x == 0) {
        cnvCache = b.wrkmemaux[b.AuxIndex(qryndx, 0, tawmvConverged) + dbstrndx];
    }

    if(threadIdx.x < 2) {
        GetDbStrLenDst(pairset, dbstrndx, lenCache);
        GetQueryLenDst(pairset, PQ(pairset, qryndx, dbstrndx), lenCache + 2);
    }

    __syncthreads();

    if(((int)(cnvCache)) & (CONVERGED_LOWTMSC_bitval))
        // (NOTE:convergence CONVERGED_LOWTMSC_bitval applies globally); block-uniform: all threads in the block exit
        // together
        return;

    // NOTE: not const: PositionsOutofBounds takes the lengths by non-const NOTE: reference, though it does not modify
    // them
    int dbstrlen = lenCache[0];  const uint dbstrdst = (uint)lenCache[1];
    int qrylen = lenCache[2];    const uint qrydst = (uint)lenCache[3];

    float ccm[neffds];// the accumulators, the lane's own
    float tfm[neffds];// the transformation matrix, the lane's own
    float aCache[twmvEndOfCCMtx];

    float best = 0.0f;// best score obtained
    float proxy = 0.0f;// the windowed ranking of this candidate
    int qrypos = 0, rfnpos = 0;

    // NOTE: every early exit below is a per-lane predicate that breaks out of the NOTE: iteration, never a return: the
    // warp reduction in the save needs all 32
    for(;;)
    {
        if((int)sfragfct >= arg3) break;// past the end of this launch's step range

        GetQryRfnPos(qrypos, rfnpos,  qrylen, dbstrlen, sfragfct, arg1, arg2, arg3);

        if(qrylen <= qrypos || dbstrlen <= rfnpos) break;

        if(PositionsOutofBounds(qrylen, dbstrlen, qrypos, rfnpos, arg1, arg2, arg3)) break;

        const float nalnposs = (float)GetNAlnPoss(qrylen, dbstrlen, qrypos, rfnpos, arg1, arg2, arg3);

        // threshold calculated for the original lengths
        const float d0 = GetD0(qrylen, dbstrlen);
        const float d02 = SQRD(d0);
        float dst32 = CP_LARGEDST;

        CalcCCMatrices64_Lane<neffds>(pairset,
            qrydst, dbstrdst, nalnposs,
            qrylen, dbstrlen, qrypos, rfnpos, ccm);

        if(ccm[twmvNalnposs] < 1.0f) break;

        #pragma unroll
        for(int i = 0; i < neffds; i++) tfm[i] = ccm[i];

        CalcTfmMatrices_Lane<TFM_DINV>(tfm, aCache, qrylen, dbstrlen);

        {
            float score = CalcScoresUnrl_Lane<SAVEPOS_SAVE>(pairset,
                READCNST_CALC,  qrydst, dbstrdst,
                nalnposs, qrylen, dbstrlen, qrypos, rfnpos,  d0, d02,
                tfm, dst32);
            proxy = score;// the first superposition's score, before any refinement
            if(best < score) best = score;
        }

        // the masked sweep recomputes each distance from tfm rather than reading back what a previous sweep stored, so
        // nothing is written to gmem
        CalcCCMatrices64Extended_Lane<neffds>(pairset,
            qrydst, dbstrdst, qrylen, dbstrlen, qrypos, rfnpos, dst32, tfm, ccm);

        if(ccm[twmvNalnposs] < 1.0f) break;
        // NOTE: exact equality on a count, as in the warp mapping; a lane's NOTE: serial accumulation of 1.0f
        // increments is exact
        if(ccm[twmvNalnposs] == nalnposs) break;

        #pragma unroll
        for(int i = 0; i < neffds; i++) tfm[i] = ccm[i];

        CalcTfmMatrices_Lane<TFM_DINV>(tfm, aCache, qrylen, dbstrlen);

        {
            float score = CalcScoresUnrl_Lane<SAVEPOS_SAVE>(pairset,
                READCNST_CALC2,  qrydst, dbstrdst,
                nalnposs, qrylen, dbstrlen, qrypos, rfnpos,  d0, d02,
                tfm, dst32);
            if(best < score) best = score;
        }

        CalcCCMatrices64Extended_Lane<neffds>(pairset,
            qrydst, dbstrdst, qrylen, dbstrlen, qrypos, rfnpos, dst32, tfm, ccm);

        if(ccm[twmvNalnposs] < 1.0f) break;
        if(ccm[twmvNalnposs] == nalnposs) break;

        #pragma unroll
        for(int i = 0; i < neffds; i++) tfm[i] = ccm[i];

        CalcTfmMatrices_Lane<TFM_DINV>(tfm, aCache, qrylen, dbstrlen);

        {
            float score = CalcScoresUnrl_Lane<SAVEPOS_NOSAVE>(pairset,
                READCNST_CALC2,  qrydst, dbstrdst,
                nalnposs, qrylen, dbstrlen, qrypos, rfnpos,  d0, d02,
                tfm, dst32);
            if(best < score) best = score;
        }
        break;
    }

    SaveBestScoreAndPositions_Lane(best, proxy, qryndx, dbstrndx, b, sfragfct, qrypos, rfnpos);
}

// Instantiations
#define INSTANTIATE_FindGaplessAlignedFragment(tpTFM_DINV) \
    template __global__ void FindGaplessAlignedFragment<tpTFM_DINV>( \
        const PairsetId pairset, \
        const Buffer b, \
        const int arg1/* n1 */, \
        const int arg2/* step */, \
        const int arg3, \
        const int firstround);

INSTANTIATE_FindGaplessAlignedFragment(false);
