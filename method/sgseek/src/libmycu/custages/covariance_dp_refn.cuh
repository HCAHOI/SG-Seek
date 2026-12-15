// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2023 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#ifndef __covariance_dp_refn_cuh__
#define __covariance_dp_refn_cuh__

#include <cuda_fp16.h>
#include "libutil/macros.h"
#include "libgenp/gproc/gproc.h"
#include "libgenp/gdats/PM2DVectorFields.h"
#include "libmycu/cucom/cucommon.h"
#include "libmycu/cuproc/cuprocconf.h"
#include "libmycu/custages/covariance.cuh"
#include "libmycu/custages/covariance_plus.cuh"
#include "libmycu/custages/scoring.cuh"


// UpdateCCMOneAlnPos_DPRefinedReg: the same, accumulating into a thread's own registers instead of its slice of shared
// memory.
template<int NEFFDS>
__device__ __forceinline__
void UpdateCCMOneAlnPos_DPRefinedReg(
    gtoff_t pos, int dblen,
    const float* __restrict__ tmpdpalnpossbuffer,
    float (&c)[NEFFDS])
{
    float qx, qy, qz, rx, ry, rz;
    ReadAlnCoords(tmpdpalnpossbuffer, pos, dblen,  qx, qy, qz, rx, ry, rz);


    UpdateCCMCacheExtendedReg<NEFFDS>(c,  qx, qy, qz,  rx, ry, rz);
}


// UpdateCCMOneAlnPos_DPExtendedReg: the same, accumulating into a thread's own registers instead of into its slice of
// shared memory.
template<int NEFFDS, int ALNCACHEMAX>
__device__ __forceinline__
void UpdateCCMOneAlnPos_DPExtendedReg(
    float d02s,
    gtoff_t pos,
    int dblen,
    gtoff_t scrpos,
    int pos0,
    const float* __restrict__ tmpdpalnpossbuffer,
    const float* __restrict__ tmpdpdiagbuffers,
    const float* __restrict__ alnCache,
    int ncached,
    float (&c)[NEFFDS])
{
    float dst = tmpdpdiagbuffers[scrpos];

    if(d02s < dst)
        // distant positions do not contribute to cross-covariance
        return;

    float qx, qy, qz, rx, ry, rz;

    if(0 < ALNCACHEMAX && pos0 < ncached) {
        qx = alnCache[dpapsQRYx * ALNCACHEMAX + pos0];
        qy = alnCache[dpapsQRYy * ALNCACHEMAX + pos0];
        qz = alnCache[dpapsQRYz * ALNCACHEMAX + pos0];
        rx = alnCache[dpapsRFNx * ALNCACHEMAX + pos0];
        ry = alnCache[dpapsRFNy * ALNCACHEMAX + pos0];
        rz = alnCache[dpapsRFNz * ALNCACHEMAX + pos0];
    } else {
        ReadAlnCoords(tmpdpalnpossbuffer, pos, dblen,  qx, qy, qz, rx, ry, rz);
    }


    UpdateCCMCacheExtendedReg<NEFFDS>(c,  qx, qy, qz,  rx, ry, rz);
}


// UpdateOneAlnPosScore_DPRefinedReg: UpdateOneAlnPosScore_DPRefined with the running score in a register instead of the
// caller's shared-memory field.
template<int SAVEPOS, int CHCKDST, int ALNCACHEMAX = 0>
__device__ __forceinline__
float UpdateOneAlnPosScore_DPRefinedReg(
    float d02, float d82,
    gtoff_t pos, int dblen, gtoff_t scrpos,
    const float* __restrict__ tmpdpalnpossbuffer,
    const float* __restrict__ tfm,
    float& scv,
    float* __restrict__ tmpdpdiagbuffers,
    int pos0 = 0,
    const float* __restrict__ alnCache = nullptr,
    int ncached = 0)
{
    float qx, qy, qz, rx, ry, rz;

    if(0 < ALNCACHEMAX && pos0 < ncached) {
        qx = alnCache[dpapsQRYx * ALNCACHEMAX + pos0];
        qy = alnCache[dpapsQRYy * ALNCACHEMAX + pos0];
        qz = alnCache[dpapsQRYz * ALNCACHEMAX + pos0];
        rx = alnCache[dpapsRFNx * ALNCACHEMAX + pos0];
        ry = alnCache[dpapsRFNy * ALNCACHEMAX + pos0];
        rz = alnCache[dpapsRFNz * ALNCACHEMAX + pos0];
    } else {
    ReadAlnCoords(tmpdpalnpossbuffer, pos, dblen,  qx, qy, qz, rx, ry, rz);
    }


    float dst = transform_and_distance2(tfm, qx, qy, qz,  rx, ry, rz);

    constexpr int reduce = (CHCKDST == CHCKDST_CHECK)? 0: 1;

    if(reduce || dst <= d82)
        // calculate score
        scv += GetPairScore(d02, dst);

    if(SAVEPOS == SAVEPOS_SAVE)
        tmpdpdiagbuffers[scrpos] = dst;

    return dst;
}


#endif// __covariance_dp_refn_cuh__
