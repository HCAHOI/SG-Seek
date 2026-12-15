// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2023 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#ifndef __covariance_plus_h__
#define __covariance_plus_h__

// #include "libutil/macros.h" #include "libgenp/gproc/gproc.h" #include "libgenp/gdats/PM2DVectorFields.h" #include
// "libmycu/cucom/cucommon.h" #include "libmycu/culayout/cuconstant.cuh"
#include "covariance.cuh"
#include "transform.cuh"
#include "scoring.cuh"

#ifndef SGSEEK_MASKPROBE
#   define SGSEEK_MASKPROBE 0
#endif


// template constants for kernel CalcScoresUnrl: do not check the number of positions in the alignment:
#define CHCKALNLEN_NOCHECK 0
// check the number of positions in the alignment:
#define CHCKALNLEN_CHECK 1


// StoreMinDst: store minimum distances in three cache buffers
__device__ __forceinline__
void StoreMinDst(
    float* __restrict__ dstChe,
    float dst)
{
    if(dst < dstChe[0]) {
        dstChe[2] = dstChe[1];
        dstChe[1] = dstChe[0];
        dstChe[0] = dst;
    } else if(dst < dstChe[1]) {
        dstChe[2] = dstChe[1];
        dstChe[1] = dst;
    } else if(dst < dstChe[2])
        dstChe[2] = dst;
}

// StoreMinDstReg: the same three-minimum merge over registers. The caller's triple is private to a thread, so it does
// not belong in shared memory; the indices are constants, which keeps the array in registers.
__device__ __forceinline__
void StoreMinDstReg(float (&d)[3], float dst)
{
    if(dst < d[0]) { d[2] = d[1]; d[1] = d[0]; d[0] = dst; }
    else if(dst < d[1]) { d[2] = d[1]; d[1] = dst; }
    else if(dst < d[2]) d[2] = dst;
}

// StoreMinDstSrc: store minimum distances from source in three cache buffers
__device__ __forceinline__
void StoreMinDstSrc(
    float* __restrict__ dstChe,
    const float* __restrict__ dstSrc)
{
    StoreMinDst(dstChe, dstSrc[0]);
    StoreMinDst(dstChe, dstSrc[1]);
    StoreMinDst(dstChe, dstSrc[2]);
}

// UpdateCCMCacheExtended: update cross-covariance cache data given query and reference coordinates, respectively;
template<int SMIDIM>
__device__ __forceinline__
void UpdateCCMCacheExtended(
    float* __restrict__ ccmCache,
    float qx, float qy, float qz,
    float rx, float ry, float rz)
{
    int tfield = threadIdx.x * SMIDIM;

    ccmCache[tfield + twmvCCM_0_0] += qx * rx;
    ccmCache[tfield + twmvCCM_0_1] += qx * ry;
    ccmCache[tfield + twmvCCM_0_2] += qx * rz;

    ccmCache[tfield + twmvCCM_1_0] += qy * rx;
    ccmCache[tfield + twmvCCM_1_1] += qy * ry;
    ccmCache[tfield + twmvCCM_1_2] += qy * rz;

    ccmCache[tfield + twmvCCM_2_0] += qz * rx;
    ccmCache[tfield + twmvCCM_2_1] += qz * ry;
    ccmCache[tfield + twmvCCM_2_2] += qz * rz;

    ccmCache[tfield + twmvCVq_0] += qx;
    ccmCache[tfield + twmvCVq_1] += qy;
    ccmCache[tfield + twmvCVq_2] += qz;

    ccmCache[tfield + twmvCVr_0] += rx;
    ccmCache[tfield + twmvCVr_1] += ry;
    ccmCache[tfield + twmvCVr_2] += rz;

    // update the number of positions
    ccmCache[tfield + twmvNalnposs] += 1.0f;
}

// UpdateCCMCacheExtendedReg / UpdateCCMOneAlnPosExtendedReg: the same accumulation with the thread's sixteen running
// sums in registers.
template<int NEFFDS>
__device__ __forceinline__
void UpdateCCMCacheExtendedReg(
    float (&c)[NEFFDS],
    float qx, float qy, float qz,
    float rx, float ry, float rz)
{
    c[twmvCCM_0_0] += qx * rx;  c[twmvCCM_0_1] += qx * ry;  c[twmvCCM_0_2] += qx * rz;
    c[twmvCCM_1_0] += qy * rx;  c[twmvCCM_1_1] += qy * ry;  c[twmvCCM_1_2] += qy * rz;
    c[twmvCCM_2_0] += qz * rx;  c[twmvCCM_2_1] += qz * ry;  c[twmvCCM_2_2] += qz * rz;
    c[twmvCVq_0] += qx;  c[twmvCVq_1] += qy;  c[twmvCVq_2] += qz;
    c[twmvCVr_0] += rx;  c[twmvCVr_1] += ry;  c[twmvCVr_2] += rz;
    c[twmvNalnposs] += 1.0f;
}

template<int NEFFDS>
__device__ __forceinline__
void UpdateCCMOneAlnPosExtendedReg(const PairsetId pairset,
    float d02s,
    int qrypos,
    int rfnpos,
    gtoff_t scrpos,
    const float* __restrict__ tmpdpdiagbuffers,
    float (&c)[NEFFDS])
{
    // SGSEEK_MASKPROBE separates why a masked sweep costs more than an unmasked one although it does less arithmetic:
    // 1 drops the dependent global load, 2 keeps it and drops the branch.
    float dst = tmpdpdiagbuffers[scrpos];

    if(d02s < dst)
        // distant positions do not contribute to cross-covariance
        return;

    float qx = GetQueryCoord<pmv2DX>(pairset, qrypos);
    float qy = GetQueryCoord<pmv2DY>(pairset, qrypos);
    float qz = GetQueryCoord<pmv2DZ>(pairset, qrypos);

    float rx = GetDbStrCoord<pmv2DX>(pairset, rfnpos);
    float ry = GetDbStrCoord<pmv2DY>(pairset, rfnpos);
    float rz = GetDbStrCoord<pmv2DZ>(pairset, rfnpos);

    UpdateCCMCacheExtendedReg<NEFFDS>(c,  qx, qy, qz,  rx, ry, rz);
}

// UpdateCCMOneAlnPosReg: the unmasked counterpart of the above, for the first sweep over a gapless fragment, where
// every position contributes and there is no distance to read back.
template<int NEFFDS>
__device__ __forceinline__
void UpdateCCMOneAlnPosReg(const PairsetId pairset,
    int qrypos,
    int rfnpos,
    float (&c)[NEFFDS])
{
    float qx = GetQueryCoord<pmv2DX>(pairset, qrypos);
    float qy = GetQueryCoord<pmv2DY>(pairset, qrypos);
    float qz = GetQueryCoord<pmv2DZ>(pairset, qrypos);

    float rx = GetDbStrCoord<pmv2DX>(pairset, rfnpos);
    float ry = GetDbStrCoord<pmv2DY>(pairset, rfnpos);
    float rz = GetDbStrCoord<pmv2DZ>(pairset, rfnpos);

    UpdateCCMCacheExtendedReg<NEFFDS>(c,  qx, qy, qz,  rx, ry, rz);
}

// InitCCMCache: initialize cache;
template<int SMIDIM, int ndxFROM, int ndxTO>
__device__ __forceinline__
void InitCCMCacheExtended(float* __restrict__ ccmCache)
{
    int tfield = threadIdx.x * SMIDIM;

    #pragma unroll
    for(int i = ndxFROM; i < ndxTO; i++)
        ccmCache[tfield + i] = 0.0f;
}

#endif// __covariance_plus_h__
