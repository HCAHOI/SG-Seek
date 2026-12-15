// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2023 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#ifndef __covariance_swift_scan_cuh__
#define __covariance_swift_scan_cuh__

#include "libutil/macros.h"
#include "libgenp/gproc/gproc.h"
#include "libgenp/gdats/PM2DVectorFields.h"
#include "libmycu/cucom/cucommon.h"
#include "libmycu/cucom/warpscan.cuh"
#include "libmycu/cuproc/cuprocconf.h"
#include "libmycu/custages/stagecnsts.cuh"
#include "libmycu/custages/covariance.cuh"
#include "libmycu/custages/covariance_plus.cuh"
#include "libmycu/custages/scoring.cuh"


// CopyCCDataToWrkMem2_DPRefined: copy cross-covariance matrices to section-2 memory to enable efficient Kabsch
// algorithm application for multiple structures simultaneously;
template<int READNPOS>
__global__
void CopyCCDataToWrkMem2_SWFTscan(
    const Buffer b);

// cross-covariance calculation for massive alignments
__global__
void CalcCCMatrices64_SWFTscan(
    const PairsetId pairset,
    const Buffer b);


// One warp, one complete alignment portion.
__global__ void CalcScoresSWFTWarp(
    const PairsetId pairset,
    const Buffer b);

// CalcScoresUnrl_SWFTscanProgressive
template<int SAVEPOS, int CHCKALNLEN>
__global__
void CalcScoresUnrl_SWFTscanProgressive(
    const PairsetId pairset,
    const Buffer b);

// UpdateCCMOneAlnPos_SWFTRefined
template<int SMIDIM>
__device__ __forceinline__
void UpdateCCMOneAlnPos_SWFTRefined(
    gtoff_t pos, int dblen,
    const float* __restrict__ tmpdpalnpossbuffer,
    float* __restrict__ ccmCache)
{
    float qx, qy, qz, rx, ry, rz;
    ReadAlnCoords(tmpdpalnpossbuffer, pos, dblen,  qx, qy, qz, rx, ry, rz);

    // compare only the first coordinates:
    if(qx < SCNTS_COORD_MASK_cmp && rx < SCNTS_COORD_MASK_cmp)
        UpdateCCMCacheExtended<SMIDIM>(ccmCache,  qx, qy, qz,  rx, ry, rz);
}


// CacheAlnPosScore_SWFTProgressive
template<int SAVEPOS>
__device__ __forceinline__
void CacheAlnPosScore_SWFTProgressive(
    float d02,
    gtoff_t pos,
    int dblen,
    gtoff_t scrpos,
    const Buffer& b,
    const float* __restrict__ tfm,
    float* __restrict__ scvCache,
    float* __restrict__ qnxWrkch)
{
    float qx = b.tmpdpalnpossbuffer[pos + dpapsQRYx * dblen];
    float rx = b.tmpdpalnpossbuffer[pos + dpapsRFNx * dblen];

    float dst = CP_LARGEDST;
    float sco = 0.0f;
    float qnx = -1.0f;

    // compare only the first coordinates:
    bool validpair = (qx < SCNTS_COORD_MASK_cmp && rx < SCNTS_COORD_MASK_cmp);

    if(validpair) {
        float qy = b.tmpdpalnpossbuffer[pos + dpapsQRYy * dblen];
        float qz = b.tmpdpalnpossbuffer[pos + dpapsQRYz * dblen];
        float ry = b.tmpdpalnpossbuffer[pos + dpapsRFNy * dblen];
        float rz = b.tmpdpalnpossbuffer[pos + dpapsRFNz * dblen];

        // read query position:
        qnx = b.tmpdpdiagbuffers[scrpos + dblen];

        dst = transform_and_distance2(tfm, qx, qy, qz,  rx, ry, rz);
        sco = GetPairScore(d02, dst);
    }

    scvCache[threadIdx.x] = sco;
    qnxWrkch[threadIdx.x] = qnx;

    if(SAVEPOS == SAVEPOS_SAVE)
        b.tmpdpdiagbuffers[scrpos] = dst;
}

// version for using registers instead of smem:
__device__ __forceinline__
void CacheAlnPosScore_SWFTProgressive_Reg(
    float d02,
    gtoff_t pos, int dblen, gtoff_t scrpos,
    const float* __restrict__ tmpdpalnpossbuffer,
    const float* __restrict__ tfm,
    float* __restrict__ sco,
    float* __restrict__ qnx,
    const float* __restrict__ tmpdpdiagbuffers)
{
    float qx = tmpdpalnpossbuffer[pos + dpapsQRYx * dblen];
    float rx = tmpdpalnpossbuffer[pos + dpapsRFNx * dblen];
    float dst = CP_LARGEDST;

    // compare only the first coordinates:
    bool validpair = (qx < SCNTS_COORD_MASK_cmp && rx < SCNTS_COORD_MASK_cmp);

    if(validpair) {
        float qy = tmpdpalnpossbuffer[pos + dpapsQRYy * dblen];
        float qz = tmpdpalnpossbuffer[pos + dpapsQRYz * dblen];
        float ry = tmpdpalnpossbuffer[pos + dpapsRFNy * dblen];
        float rz = tmpdpalnpossbuffer[pos + dpapsRFNz * dblen];

        // read query position:
        *qnx = tmpdpdiagbuffers[scrpos + dblen];

        dst = transform_and_distance2(tfm, qx, qy, qz,  rx, ry, rz);
        *sco = GetPairScore(d02, dst);
    }
}

// FindMax_SWFTProgressive: find in the cache max score up to a given query position qnx; UNCND, template parameter,
// unconditionally find max;
template<int pad, int xdim, int szqnxch, int nwrpsdim, bool UNCND>
__device__ __forceinline__
float FindMax_SWFTProgressive(
    float qnx,
    const float* __restrict__ qnxCache,
    const float* __restrict__ maxCache,
    float* __restrict__ tmpSMbuf)
{
    float max = 0.0f;

    // save max in a block thread
    for(int c = threadIdx.x; c < szqnxch; c += xdim) {
        if(max < maxCache[pad+c] && (UNCND || qnxCache[pad+c] < qnx))
            max = maxCache[pad+c];
    }

    // per-warp-reduce for max (for tid:tid%32==0):
    max = mywarpreducemax(max);
    if((threadIdx.x & 31) == 0) tmpSMbuf[threadIdx.x>>llog2warpsize] = max;
    __syncthreads();

    // NOTE: assuming nwrpsdim<=32! NOTE: (1024 is currently max for the thread block; NOTE: works otherwise but
    // inconsistently)
    if(threadIdx.x < nwrpsdim) max = tmpSMbuf[threadIdx.x];
    max = mywarpreducemax(max);

    return max;
}

// version for a single warp:
template<int xdim, int szqnxch, bool UNCND>
__device__ __forceinline__
float FindMax_SWFTProgressive_Warp(
    float qnx,
    const float* __restrict__ qnxCache,
    const float* __restrict__ maxCache)
{
    float max = 0.0f;

    // save max in a block thread
    for(int c = threadIdx.x; c < szqnxch; c += xdim) {
        if(max < maxCache[c] && (UNCND || qnxCache[c] < qnx))
            max = maxCache[c];
    }

    // warp-reduce for max:
    max = mywarpreducemax(max);

    return max;
}


#endif// __covariance_swift_scan_cuh__
