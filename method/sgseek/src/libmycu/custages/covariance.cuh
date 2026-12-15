// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2026 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#ifndef __covariance_h__
#define __covariance_h__

#include "libutil/cnsts.h"
#include "libutil/macros.h"
#include "libutil/CLOptions.h"
#include "libgenp/gproc/gproc.h"
#include "libgenp/gdats/PM2DVectorFields.h"
#include "libmympbase/mpstages/covariancebase.h"
#include "libmycu/cucom/cutemplates.h"
#include "libmycu/custages/fields.cuh"


// do not check convergence of finding optimal rotation matrix and data processing:
#define CHCKCONV_NOCHECK 0
// check convergence:
#define CHCKCONV_CHECK 1


// memory initialization
template<int CHCKCONV>
__global__ void InitCCData(
    const Buffer b);


// CalcCCMatrices64LocallyAligned64: calculate cross-covariance matrix between query and reference based on local
// structural alignment;
__global__ void CalcCCMatrices64LocallyAligned64(
    const PairsetId pairset,
    int startapproachstruct,
    const float trigger,
    const Buffer b,
    int qryfragfct,
    int rfnfragfct,
    const char* __restrict__ dpscoremtx);


#define READNPOS_NOREAD 0
#define READNPOS_READ 1

// CopyCCDataToWrkMem2_frg2: CopyCCDataToWrkMem2_frg2: includes determining the out-of-bounds condition when the
// fragment length and position depends on structure lengths; more extensive parallelization;
template<int READNPOS>
__global__ void CopyCCDataToWrkMem2_frg2(
    const PairsetId pairset,
    const int startapproachstruct,
    const Buffer b,
    int qryfragfct,
    int rfnfragfct,
    int fragndx);


// formatting transformation matrices in original format
__global__ void CopyTfmMtsFromWrkMem2(
    const uint ndbCstrs,
    const uint maxnsteps,
    const float* __restrict__ wrkmem2,
    float* __restrict__ tfmmem
);


__device__ __forceinline__
void GetQryRfnPos(
    int& qrypos, int& rfnpos,
    int /* qrylen */, int /* dbstrlen */,
    uint sfragfct, int arg1, int arg2, int /* arg3 */, int /* dummy */ = 0)
{
    arg1/* n1 */ += sfragfct * arg2/* step */;
    qrypos = myhdmax(0,arg1/* n1 */);
    rfnpos = myhdmax(-arg1/* n1 */,0);
}

// PositionsOutofBounds: return true if the positions given for query and reference imply out-of-bounds condition
__device__ __forceinline__
bool PositionsOutofBounds(
    int& qrylen, int& dbstrlen,
    int qrypos, int rfnpos,
    int /* arg1 */, int /* arg2 */, int /* arg3 */, int /* dummy */ = 0)
{
    int minlen = myhdmin(qrylen, dbstrlen);
    minlen = myhdmax(minlen >> 1, 5);

    if(qrylen - qrypos < minlen ||
       dbstrlen - rfnpos < minlen)
        return true;

    return false;
}

// GetNAlnPoss: return the maximum number of alignment positions given the lengths and start positions of the query and
// reference structures;
__device__ __forceinline__
int GetNAlnPoss(
    int qrylen, int dbstrlen,
    int qrypos, int rfnpos,
    int /* arg1 */, int /* arg2 */, int /* arg3 */, int /* dummy */ = 0)
{
    return myhdmin(qrylen-qrypos, dbstrlen-rfnpos);
}


// GetQryRfnPos_frg2
__device__ __forceinline__
void GetQryRfnPos_frg2(
    int& qrypos, int& rfnpos,
    int qrylen, int dbstrlen,
    uint sfragfct, int /* arg1 */, int arg2, int /* arg3 */,
    const int startapproachstruct = 0)
{
    const int stepmult = startapproachstruct? 0: 1;
    const int qrystepsz = GetFragStepSize_frg_medium(qrylen);
    const int rfnstepsz = GetFragStepSize_frg_medium(dbstrlen);
    // number of fragments along the reference structure:
    int nrfnfrgs = myhdmax(1, dbstrlen / rfnstepsz);
    // fragment factor for query:
    int qryfragfct = (arg2 + (sfragfct >> stepmult)) / nrfnfrgs;
    int rfnfragfct = (arg2 + (sfragfct >> stepmult)) - qryfragfct * nrfnfrgs;
    // NOTE: previous version with different qryfragfct and rfnfragfct journaling: qrypos = (arg1 + qryfragfct) *
    // qrystepsz;
    qrypos = (qryfragfct) * qrystepsz;
    rfnpos = (rfnfragfct) * rfnstepsz;
}

// PositionsOutofBounds_frg
__device__ __forceinline__
bool PositionsOutofBounds_frg(
    int& qrylen, int& dbstrlen,
    int qrypos, int rfnpos,
    int arg1, int arg2, int arg3,
    const int startapproachstruct = 0)
{
    int fraglen = GetNAlnPoss_frg(
            qrylen, dbstrlen, qrypos, rfnpos, arg1, arg2, arg3,
            startapproachstruct);

    if(qrylen - qrypos < fraglen ||
       dbstrlen - rfnpos < fraglen)
        return true;

    if(startapproachstruct == 0) {
        qrylen = qrypos + fraglen;
        dbstrlen = rfnpos + fraglen;
    }

    return false;
}


// UpdateCCMCache: update cross-covariance cache data given query and reference coordinates, respectively;
template<int SMIDIM = twmvEndOfCCData, int UPDATENPOS = 0>
__device__ __forceinline__
void UpdateCCMCache(
    FPTYPE* __restrict__ ccmCache,
    float qx, float qy, float qz,
    float rx, float ry, float rz)
{
    ccmCache[threadIdx.x * SMIDIM + twmvCCM_0_0] += qx * rx;
    ccmCache[threadIdx.x * SMIDIM + twmvCCM_0_1] += qx * ry;
    ccmCache[threadIdx.x * SMIDIM + twmvCCM_0_2] += qx * rz;

    ccmCache[threadIdx.x * SMIDIM + twmvCCM_1_0] += qy * rx;
    ccmCache[threadIdx.x * SMIDIM + twmvCCM_1_1] += qy * ry;
    ccmCache[threadIdx.x * SMIDIM + twmvCCM_1_2] += qy * rz;

    ccmCache[threadIdx.x * SMIDIM + twmvCCM_2_0] += qz * rx;
    ccmCache[threadIdx.x * SMIDIM + twmvCCM_2_1] += qz * ry;
    ccmCache[threadIdx.x * SMIDIM + twmvCCM_2_2] += qz * rz;

    ccmCache[threadIdx.x * SMIDIM + twmvCVq_0] += qx;
    ccmCache[threadIdx.x * SMIDIM + twmvCVq_1] += qy;
    ccmCache[threadIdx.x * SMIDIM + twmvCVq_2] += qz;

    ccmCache[threadIdx.x * SMIDIM + twmvCVr_0] += rx;
    ccmCache[threadIdx.x * SMIDIM + twmvCVr_1] += ry;
    ccmCache[threadIdx.x * SMIDIM + twmvCVr_2] += rz;

    // update the number of positions
    if(SMIDIM == twmvEndOfCCDataExt && UPDATENPOS == 1)
        ccmCache[threadIdx.x * SMIDIM + twmvNalnposs] += 1.0f;
}


// UpdateCCMOneAlnPos: update one position contributing to the cross-covariance matrix between the query and reference
// structures
template<int SMIDIM = twmvEndOfCCData, int UPDATENPOS = 0>
__device__ __forceinline__
void UpdateCCMOneAlnPos(const PairsetId pairset,
    int qrypos,
    int rfnpos,
    FPTYPE* __restrict__ ccmCache)
{
    float qx = GetQueryCoord<pmv2DX>(pairset, qrypos);
    float qy = GetQueryCoord<pmv2DY>(pairset, qrypos);
    float qz = GetQueryCoord<pmv2DZ>(pairset, qrypos);

    float rx = GetDbStrCoord<pmv2DX>(pairset, rfnpos);
    float ry = GetDbStrCoord<pmv2DY>(pairset, rfnpos);
    float rz = GetDbStrCoord<pmv2DZ>(pairset, rfnpos);

    UpdateCCMCache<SMIDIM,UPDATENPOS>(ccmCache,  qx, qy, qz,  rx, ry, rz);
}

#endif// __covariance_h__
