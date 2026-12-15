// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2023 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#ifndef __covariance_dp_refn_complete_cuh__
#define __covariance_dp_refn_complete_cuh__

#include "libutil/macros.h"
#include "libutil/CLOptions.h"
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

// How much scratch CalcScoresUnrl_DPRefined_Complete needs from the pointer it is handed
#define CUSF_DPREFINED_SCORE_LSMIDIM 3

// FragmentBasedDPAlignmentRefinement: refine a DP alignment's fragments within one kernel to obtain a favorable
// superposition; a thread block takes one fragment (blockIdx.y) of one pair.
enum {
    fbrIterative,// the DP iterations of the superposition search and the refinement
    fbrFinal,// the final pass's first refinement (was FinalFragmentBasedDPAlignmentRefinementPhase1)
    // the output refinement: scores for both lengths, and the whole alignment's RMSD (was
    // ProductionFragmentBasedDPAlignmentRefinementPhase1), then around its best fragment (Phase2)
    fbrProduction1,
    fbrProduction2
};
// readlocalconv, fbrIterative: also stop on the fragment's own convergence flag; maxnfragfcts, fbrProduction2: fragment
// positions around the best one; alndatamem, fbrProduction1: where the RMSD goes; softiters, all but fbrProduction2:
// when positive, the soft search (--soft-starts starts, softiters fixed iterations: --soft-refinement; fbrProduction1
// then skips fbrProduction2)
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
    const int softiters = 0);

// The soft search's starts: the whole alignment, its two halves and four quarters (quantization log 39)
#define FBR_SOFT_STARTS 7

// How many of them a launch takes (the first ones; --soft-starts)
inline int FbrSoftStarts()
{
    const int n = CLOptions::GetC_SOFTSTARTS();
    return n < 1? 1: (FBR_SOFT_STARTS < n? FBR_SOFT_STARTS: n);
}


template<int SMIDIM, int NEFFDS, bool EXT = false>
__device__ __forceinline__
void CalcCCMatrices64_DPRefined_Complete(
    const uint qryndx,
    const Buffer& b,
    const uint /* sfragfctxndx */,
    const uint dbstrdst,
    const int fraglen,
    int qrylen,
    int dbstrlen,
    int qrypos,
    int rfnpos,
    float* __restrict__  ccmCache)
{
    // qrylen == dbstrlen; reuse qrylen for original alignment length; update positions and assign virtual query and
    // reference lengths:
    UpdateLengths(dbstrlen/* qrylen */, dbstrlen, qrypos, rfnpos, fraglen);

    // Accumulate in registers; see UpdateCCMOneAlnPos_DPRefinedReg.
    constexpr int NREG = EXT? twmvEndOfCCDataExtPlus: NEFFDS;
    float creg[NREG];
    #pragma unroll
    for(int i = 0; i < NREG; i++) creg[i] = 0.0f;

    // no sync as long as each thread works in its own memory space


    const int dblen = b.ndbCposs + b.dbxpad;
    // offset to the beginning of the data along the y axis wrt query qryndx:
    const gtoff_t yofff = ((gtoff_t)qryndx * b.maxnsteps + 0/* sfragfctxndx */) * dblen * nTDPAlignedPoss;

    // manually unroll along data blocks:
    for(int relpos = rfnpos + threadIdx.x; relpos < dbstrlen; relpos += blockDim.x)
    {
        // starting position in tmpdpalnpossbuffer for a pair: NOTE: qrypos == rfnpos as well as lengths: use qrylen as
        // the NOTE: original alignment length here; NOTE: alignment written in reverse order:
        gtoff_t pos = yofff + dbstrdst + qrylen-1 - (relpos);
        if constexpr(EXT) {
            float qx, qy, qz, rx, ry, rz;
            ReadAlnCoords(b.tmpdpalnpossbuffer, pos, dblen,  qx, qy, qz, rx, ry, rz);
            UpdateCCMCacheExtendedReg<NREG>(creg,  qx, qy, qz,  rx, ry, rz);
            creg[twmvCV2q_0] += SQRD(qx); creg[twmvCV2q_1] += SQRD(qy); creg[twmvCV2q_2] += SQRD(qz);
            creg[twmvCV2r_0] += SQRD(rx); creg[twmvCV2r_1] += SQRD(ry); creg[twmvCV2r_2] += SQRD(rz);
        } else
            UpdateCCMOneAlnPos_DPRefinedReg<NEFFDS>(// no sync.
                pos, dblen,
                b.tmpdpalnpossbuffer,
                creg
            );
    }

    // Reduce the registers directly. Same values in the same order, and the per-thread slices of ccmCache are then
    // unreferenced.
    #pragma unroll
    for(int i = 0; i < NREG; i++) {
        if(twmvEndOfCCData <= i && i < twmvCV2q_0) continue;// the position count is written below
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

// CalcScoresUnrl_DPRefined
template<int CHCKDST = CHCKDST_CHECK, int ALNCACHEMAX = 0>
__device__ __forceinline__
void CalcScoresUnrl_DPRefined_Complete(
    const int READCNST,
    const uint qryndx,
    const uint ndbCposs,
    const uint dbxpad,
    const uint maxnsteps,
    const uint sfragfctxndx,
    const uint dbstrdst,
    int qrylen, int dbstrlen,
    const int qrypos, const int rfnpos,
    const float d0, const float d02, const float d82,
    float* __restrict__ tmpdpdiagbuffers,
    const float* __restrict__ tmpdpalnpossbuffer,
    const float* __restrict__ tfmCache,
    float* __restrict__  scvCache,
    const float* __restrict__ alnCache = nullptr,
    int ncached = 0)
{
    enum {lsmidim = CUSF_DPREFINED_SCORE_LSMIDIM};// three minimum distance values
    // The score and the three minimum distances are per-thread quantities: no other lane reads them until the reduction
    // at the end.
    float* dstCache = scvCache + 2;

    float scv = 0.0f;
    float dreg[lsmidim];
    #pragma unroll
    for(int i = 0; i < lsmidim; i++) dreg[i] = CP_LARGEDST;

    // the initialization above needs no barrier now that it is all in registers, but this one is kept: it is also what
    // orders the caller's writes to tfmCache against the reads below.
    __syncthreads();

    const int dblen = ndbCposs + dbxpad;
    // offset to the beginning of the data along the y axis wrt query qryndx:
    const gtoff_t yofff = ((gtoff_t)qryndx * maxnsteps + 0/* sfragfctxndx */) * dblen * nTDPAlignedPoss;
    const gtoff_t mloc = ((gtoff_t)qryndx * maxnsteps + sfragfctxndx) * ndbCposs;

    // manually unroll along data blocks: pos0, position index starting from 0
    for(int pos0 = threadIdx.x; qrypos + pos0 < qrylen && rfnpos + pos0 < dbstrlen;
        pos0 += blockDim.x)
    {
        // starting position in tmpdpalnpossbuffer for a pair: NOTE: aligned coordinates in tmpdpalnpossbuffer are in
        // the reverse order! NOTE: qrypos == rfnpos as well as qrylen == dbstrlen here
        gtoff_t dppos = yofff + dbstrdst + dbstrlen-1 - (rfnpos + pos0);
        // calculated distance is written to to gmem: SAVEPOS_SAVE
        float dst =
        UpdateOneAlnPosScore_DPRefinedReg<SAVEPOS_SAVE,CHCKDST,ALNCACHEMAX>(// no sync;
            d02, d82,
            dppos, dblen,
            mloc + dbstrdst + pos0,// position for scores
            tmpdpalnpossbuffer,// coordinates
            tfmCache,// tfm. mtx.
            scv,// running score in a register
            tmpdpdiagbuffers,// scores/dsts written to gmem
            pos0, alnCache, ncached// the same coordinates, cached in shared memory
        );
        // store three min distance values
        if(READCNST == READCNST_CALC)
            StoreMinDstReg(dreg, dst);
    }

    // The block is one warp (CUS1_TBINITSP_COMPLETEREFINE_XDIM is 32), so the block-level loop this replaces --
    // for(xdim = XDIM>>1; xdim >= 32; xdim >>= 1) -- never executed a single iteration.
    scv = mywarpreducesum(scv);
    if(threadIdx.x == 0) scvCache[0] = scv;

    // and the triples merge by shuffling, not through shared memory; every lane takes part and lane 0 ends up holding
    // the block's three minima.
    if(READCNST == READCNST_CALC)
    {
        #pragma unroll
        for(int xdim = (32>>1); xdim >= 1; xdim >>= 1) {
            float o0 = __shfl_down_sync(0xffffffffu, dreg[0], xdim);
            float o1 = __shfl_down_sync(0xffffffffu, dreg[1], xdim);
            float o2 = __shfl_down_sync(0xffffffffu, dreg[2], xdim);
            StoreMinDstReg(dreg, o0);
            StoreMinDstReg(dreg, o1);
            StoreMinDstReg(dreg, o2);
        }
        // publish for the thread that turns the third minimum into the threshold below
        if(threadIdx.x == 0) {
            dstCache[0] = dreg[0]; dstCache[1] = dreg[1]; dstCache[2] = dreg[2];
        }
        __syncwarp();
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

        // write min3 to scvCache[1] as scvCache[1] is reserved for the score:
        scvCache[1] = min3;
    }

    // make the block's all threads see the reduced score scvCache[0] and distance scvCache[1]:
    __syncthreads();
}

// CalcCCMatrices64_DPSoft_Complete: the cross-covariance of every aligned pair weighted by (1 + d²/d0²)^-2 under the
// last superposition (the distances CalcScoresUnrl_DPRefined_Complete saved): the TM objective's minorize-maximize
// step; twmvNalnposs holds the weights' sum
template<int NEFFDS>
__device__ __forceinline__
void CalcCCMatrices64_DPSoft_Complete(
    const uint qryndx,
    const Buffer& b,
    const uint sfragfctxndx,
    const uint dbstrdst,
    const int qrylen,
    const int dbstrlen,
    const int qrypos,
    const int rfnpos,
    const float d02,
    float* __restrict__  ccmCache)
{
    float c[NEFFDS];
    #pragma unroll
    for(int i = 0; i < NEFFDS; i++) c[i] = 0.0f;

    const int dblen = b.ndbCposs + b.dbxpad;
    const gtoff_t yofff = ((gtoff_t)qryndx * b.maxnsteps + 0/* sfragfctxndx */) * dblen * nTDPAlignedPoss;
    const gtoff_t mloc = ((gtoff_t)qryndx * b.maxnsteps + sfragfctxndx) * b.ndbCposs;

    for(int pos0 = threadIdx.x; qrypos + pos0 < qrylen && rfnpos + pos0 < dbstrlen; pos0 += blockDim.x)
    {
        gtoff_t dppos = yofff + dbstrdst + dbstrlen-1 - (rfnpos + pos0);
        const float dst = b.tmpdpdiagbuffers[mloc + dbstrdst + pos0];
        float w = 1.0f / (1.0f + dst / d02);
        w *= w;
        float qx, qy, qz, rx, ry, rz;
        ReadAlnCoords(b.tmpdpalnpossbuffer, dppos, dblen,  qx, qy, qz, rx, ry, rz);
        const float wqx = w * qx, wqy = w * qy, wqz = w * qz;
        c[twmvCCM_0_0] += wqx * rx;  c[twmvCCM_0_1] += wqx * ry;  c[twmvCCM_0_2] += wqx * rz;
        c[twmvCCM_1_0] += wqy * rx;  c[twmvCCM_1_1] += wqy * ry;  c[twmvCCM_1_2] += wqy * rz;
        c[twmvCCM_2_0] += wqz * rx;  c[twmvCCM_2_1] += wqz * ry;  c[twmvCCM_2_2] += wqz * rz;
        c[twmvCVq_0] += wqx;  c[twmvCVq_1] += wqy;  c[twmvCVq_2] += wqz;
        c[twmvCVr_0] += w * rx;  c[twmvCVr_1] += w * ry;  c[twmvCVr_2] += w * rz;
        c[twmvNalnposs] += w;
    }

    #pragma unroll
    for(int i = 0; i < NEFFDS; i++) {
        float sum = mywarpreducesum(c[i]);
        if(threadIdx.x == 0) ccmCache[i] = sum;
    }

    __syncthreads();
}

// CalcCCMatrices64_DPRefinedExtended_Complete
template<int SMIDIM, int NEFFDS, int ALNCACHEMAX = 0>
__device__ __forceinline__
void CalcCCMatrices64_DPRefinedExtended_Complete(
    const int READCNST,
    const uint qryndx,
    const Buffer& b,
    const uint sfragfctxndx,
    const uint dbstrdst,
    const int qrylen,
    const int dbstrlen,
    const int qrypos,
    const int rfnpos,
    const float d0,
    const float dst32,
    float* __restrict__  ccmCache,
    const float* __restrict__ alnCache = nullptr,
    int ncached = 0)
{
    // Accumulate in registers, not in this thread's slice of ccmCache.
    float creg[NEFFDS];
    #pragma unroll
    for(int i = 0; i < NEFFDS; i++) creg[i] = 0.0f;

    // no sync as long as each thread works in its own memory space

    float d02s = dst32;

    if(READCNST != READCNST_CALC) {
        float d0s = GetD0s(d0) + 1.0f;
        d02s = SQRD(d0s);
    }


    const int dblen = b.ndbCposs + b.dbxpad;
    // offset to the beginning of the data along the y axis wrt query qryndx:
    const gtoff_t yofff = ((gtoff_t)qryndx * b.maxnsteps + 0/* sfragfctxndx */) * dblen * nTDPAlignedPoss;
    const gtoff_t mloc = ((gtoff_t)qryndx * b.maxnsteps + sfragfctxndx) * b.ndbCposs;

    // manually unroll along data blocks: pos0, position index starting from 0
    for(int pos0 = threadIdx.x; qrypos + pos0 < qrylen && rfnpos + pos0 < dbstrlen;
        pos0 += blockDim.x)
    {
        // starting position in tmpdpalnpossbuffer for a pair: NOTE: aligned coordinates in tmpdpalnpossbuffer are in
        // the reverse order! NOTE: qrypos == rfnpos as well as qrylen == dbstrlen here
        gtoff_t dppos = yofff + dbstrdst + dbstrlen-1 - (rfnpos + pos0);
        UpdateCCMOneAlnPos_DPExtendedReg<NEFFDS,ALNCACHEMAX>(// no sync;
            d02s,
            dppos, dblen,
            mloc + dbstrdst + pos0,// position for scores
            pos0,
            b.tmpdpalnpossbuffer,// coordinates
            b.tmpdpdiagbuffers,// scores/dsts
            alnCache, ncached,// the same coordinates, cached in shared memory
            creg// reduction output, in registers
        );
    }

    // As in the initial scan: one warp a block, so the block-level reduction never ran and the per-thread slices only
    // fed mywarpreducesum. Reduce the registers directly.
    #pragma unroll
    for(int i = 0; i < NEFFDS; i++) {
        float sum = mywarpreducesum(creg[i]);
        // write to the first SMEM data field
        if(threadIdx.x == 0) ccmCache[i] = sum;
    }

    // make all threads in the block see the changes
    __syncthreads();
}


#endif// __covariance_dp_refn_complete_cuh__
