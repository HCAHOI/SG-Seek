// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2023 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#ifndef __transform_h__
#define __transform_h__

#include "libutil/cnsts.h"
#include "libutil/macros.h"
#include "libgenp/gproc/gproc.h"
#include "libmympbase/mpstages/transformbase.h"
#include "libmycu/cucom/cutemplates.h"

// memory initialization for final transformation matrices and data
__global__ void InitGTfmMatricesAndAData(
    const Buffer b);

// memory initialization for transformation matrices
__global__ void InitTfmMatrices(
    const PairsetId pairset,
    const Buffer b,
    const int sfragstep,
    const bool checkfragos);


// CalcTfmMatrices_DynamicOrientation: calculate tranformation matrices wrt query or reference structure, whichever is
// longer;
__global__ void CalcTfmMatrices_DynamicOrientation(
    const PairsetId pairset,
    const Buffer b);

#define TFMTX_REVERSE_FALSE false

// apply the Kabsch algorithm to pairs of structures
template<bool REVERSE = TFMTX_REVERSE_FALSE, bool TFM_DINV = false>
__global__
void CalcTfmMatrices(
    const PairsetId pairset,
    const Buffer b);


// CalcTfmMatricesHelper
/* c CALCULATES A BEST ROTATION & TRANSLATION BETWEEN TWO VECTOR SETS c SUCH THAT U*X+T IS THE CLOSEST
 * APPROXIMATION TO Y. */
template<bool REVERSE, bool REVERT_BACK = false>
__device__ __forceinline__
void CalcTfmMatricesHelper(
    const Buffer& b)
{
    // blockIdx.x is the reference serial number; blockIdx.y is the query serial number (index in the portion);
    // blockIdx.z is the fragment factor;

    // cache for cross-covarinace matrices and reuse: bank conflicts resolved as long as twmvEndOfCCData is odd
    __shared__ float ccmCache[CUS1_TBSP_TFM_N][twmvEndOfCCData];
    __shared__ float aCache[CUS1_TBSP_TFM_N][twmvEndOfCCMtx];
    __shared__ float rrCache[CUS1_TBSP_TFM_N][6];
    float* rr = rrCache[threadIdx.x];

    // blockIdx.x * CUS1_TBSP_TFM_N is the index of the first structure to start with in the thread block (blockIdx.x,
    // refn. number; (unrolling by a factor of CUS1_TBSP_TFM_N):
    int absndx = blockIdx.x * CUS1_TBSP_TFM_N + threadIdx.x;
    int qryndx = blockIdx.y;// query index in the portion
    int sfragfct = blockIdx.z;// fragment factor

    if(b.ndbCstrs <= absndx)
        // no sync below: each thread runs independently: exit
        return;

    uint mloc = ((qryndx * b.maxnsteps + sfragfct) * nTWorkingMemoryVars) * b.ndbCstrs;

    float nalnposs = b.wrkmem2[mloc + twmvNalnposs * b.ndbCstrs + absndx];

    if(nalnposs <= 0.0f)
        // no sync below: each thread runs independently: exit
        return;

    // read: coalesced in the block
    if(REVERSE == false) {
        #pragma unroll
        for(int i = 0; i < twmvEndOfCCData; i++)
            ccmCache[threadIdx.x][i] = b.wrkmem2[mloc + i * b.ndbCstrs + absndx];
    } else {
        // change places: query <-> reference
        ccmCache[threadIdx.x][twmvCCM_0_0] = b.wrkmem2[mloc + twmvCCM_0_0 * b.ndbCstrs + absndx];
        ccmCache[threadIdx.x][twmvCCM_0_1] = b.wrkmem2[mloc + twmvCCM_1_0 * b.ndbCstrs + absndx];
        ccmCache[threadIdx.x][twmvCCM_0_2] = b.wrkmem2[mloc + twmvCCM_2_0 * b.ndbCstrs + absndx];
        ccmCache[threadIdx.x][twmvCCM_1_0] = b.wrkmem2[mloc + twmvCCM_0_1 * b.ndbCstrs + absndx];
        ccmCache[threadIdx.x][twmvCCM_1_1] = b.wrkmem2[mloc + twmvCCM_1_1 * b.ndbCstrs + absndx];
        ccmCache[threadIdx.x][twmvCCM_1_2] = b.wrkmem2[mloc + twmvCCM_2_1 * b.ndbCstrs + absndx];
        ccmCache[threadIdx.x][twmvCCM_2_0] = b.wrkmem2[mloc + twmvCCM_0_2 * b.ndbCstrs + absndx];
        ccmCache[threadIdx.x][twmvCCM_2_1] = b.wrkmem2[mloc + twmvCCM_1_2 * b.ndbCstrs + absndx];
        ccmCache[threadIdx.x][twmvCCM_2_2] = b.wrkmem2[mloc + twmvCCM_2_2 * b.ndbCstrs + absndx];
        ccmCache[threadIdx.x][twmvCVr_0] = b.wrkmem2[mloc + twmvCVq_0 * b.ndbCstrs + absndx];
        ccmCache[threadIdx.x][twmvCVr_1] = b.wrkmem2[mloc + twmvCVq_1 * b.ndbCstrs + absndx];
        ccmCache[threadIdx.x][twmvCVr_2] = b.wrkmem2[mloc + twmvCVq_2 * b.ndbCstrs + absndx];
        ccmCache[threadIdx.x][twmvCVq_0] = b.wrkmem2[mloc + twmvCVr_0 * b.ndbCstrs + absndx];
        ccmCache[threadIdx.x][twmvCVq_1] = b.wrkmem2[mloc + twmvCVr_1 * b.ndbCstrs + absndx];
        ccmCache[threadIdx.x][twmvCVq_2] = b.wrkmem2[mloc + twmvCVr_2 * b.ndbCstrs + absndx];
    }

    // initialize matrix a NOTE: only valid when indices start from 0
    RotMtxToIdentity(aCache[threadIdx.x]);

// //NOTE


    // calculate query center vector in advance
    #pragma unroll
    for(int i = twmvCVq_0; i <= twmvCVq_2; i++)
        ccmCache[threadIdx.x][i] = fdividef(ccmCache[threadIdx.x][i], nalnposs);

    CalcRmatrix(ccmCache[threadIdx.x]);

    // calculate reference center vector now
    #pragma unroll
    for(int i = twmvCVr_0; i <= twmvCVr_2; i++)
        ccmCache[threadIdx.x][i] = fdividef(ccmCache[threadIdx.x][i], nalnposs);


    // NOTE: scale correlation matrix to enable rotation matrix calculation in single-precision without overflow and
    // underflow
    ScaleRmatrix(ccmCache[threadIdx.x]);


    // calculate determinant
    float det = CalcDet(ccmCache[threadIdx.x]);

    // calculate the product transposed(R) * R
    CalcRTR(ccmCache[threadIdx.x], rr);

    // Kabsch: eigenvalues: form characteristic cubic x**3-3*spur*x**2+3*cof*x-det=0
    float spur = (rr[0] + rr[2] + rr[5]) * oneTHIRDf;
    float cof = (((((rr[2] * rr[5] - SQRD(rr[4])) + rr[0] * rr[5]) -
                SQRD(rr[3])) + rr[0] * rr[2]) -
                SQRD(rr[1])) * oneTHIRDf;

    bool abok = (spur > 0.0f);

    if(abok)
    {   // Kabsch:
        // reduce cubic to standard form y**3-3hy+2g=0 by putting x=y+spur

        // Kabsch: solve cubic: roots are e[0],e[1],e[2] in decreasing order Kabsch: handle special case of 3 identical
        // roots
        float e0, e1, e2;
        if(SolveCubic(det, spur, cof, e0, e1, e2))
        {
            // Kabsch: eigenvectors almost always this branch gets executed
            CalcPartialA_Reg<0>(e0, rr, aCache[threadIdx.x]);
            CalcPartialA_Reg<2>(e2, rr, aCache[threadIdx.x]);
            abok = CalcCompleteA(e0, e1, e2, aCache[threadIdx.x]);
        }
        if(abok) {
            // Kabsch: rotation matrix
            abok = CalcRotMtx(aCache[threadIdx.x], ccmCache[threadIdx.x]);
        }
    }

    if(!abok) RotMtxToIdentity(ccmCache[threadIdx.x]);

    // Kabsch: translation vector NOTE: scaling translation vector would be needed if the data vectors were scaled
    // previously so that transformation is applied in the original coordinate space
    CalcTrlVec(ccmCache[threadIdx.x]);

    if(REVERT_BACK) {
        InvertRotMtx(ccmCache[threadIdx.x]);
        InvertTrlVec(ccmCache[threadIdx.x]);
    }

    // write calculated transformation matrices back to the same area of memory: (coalesced in the block); no sync:
    // thread writes its own data
    #pragma unroll
    for(int i = 0; i < twmvEndOfTFMData; i++)
        b.wrkmem2[mloc + i * b.ndbCstrs + absndx] = ccmCache[threadIdx.x][i];
}

#endif// __transform_h__
