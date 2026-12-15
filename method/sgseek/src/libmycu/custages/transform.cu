// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2023 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#include "libutil/cnsts.h"
#include "libutil/macros.h"
#include "libgenp/gproc/gproc.h"

#include "libmycu/cucom/cucommon.h"
#include "libmycu/cucom/warpscan.cuh"
#include "libmycu/cuproc/cuprocconf.h"
#include "libmycu/custages/fragment.cuh"
#include "libmycu/custages/fields.cuh"
#include "transform.cuh"


// InitGTfmMatrices
__device__ __forceinline__
void InitGTfmMatrices(
    const Buffer& b)
{
    // index of the first structure to start with (blockIdx.x, refn. serial number):
    uint dbstrndx = blockIdx.x * CUS1_TBINITSP_TFMINIT_XFCT;
    uint qryndx = blockIdx.y;// query serial number
    uint ndx = 0;// relative reference index < CUS1_TBINITSP_TFMINIT_XFCT

    #pragma unroll
    for(int i = 1; i < CUS1_TBINITSP_TFMINIT_XFCT; i++)
        if(i * nTTranformMatrix <= threadIdx.x) ndx = i;

    if(b.ndbCstrs <= dbstrndx + ndx)
        // no sync below: exit
        return;

    if(threadIdx.x < nTTranformMatrix * (ndx+1))
        b.tfmmem[
            (qryndx * b.ndbCstrs + dbstrndx + ndx) * nTTranformMatrix +
            threadIdx.x - nTTranformMatrix * ndx] = 0.0f;

    // assign the diagonal of ration matrix to 1s
    if(threadIdx.x == tfmmRot_0_0 + nTTranformMatrix * ndx ||
       threadIdx.x == tfmmRot_1_1 + nTTranformMatrix * ndx ||
       threadIdx.x == tfmmRot_2_2 + nTTranformMatrix * ndx)
        b.tfmmem[
            (qryndx * b.ndbCstrs + dbstrndx + ndx) * nTTranformMatrix +
            threadIdx.x - nTTranformMatrix * ndx] = 1.0f;
}

// InitAlnData: device code for initializing alignment data for query and reference pairs; ndbCstrs, total number of
// reference structures in the portion; NOTE: memory pointers should be aligned!
__device__ __forceinline__
void InitAlnData(
    const Buffer& b)
{
    // index of the first structure to start with (blockIdx.x, refn. serial number):
    uint dbstrndx = blockIdx.x * CUS1_TBINITSP_TFMINIT_XFCT;
    uint qryndx = blockIdx.y;// query serial number
    uint ndx = 0;// relative reference index < CUS1_TBINITSP_TFMINIT_XFCT

    #pragma unroll
    for(int i = 1; i < CUS1_TBINITSP_TFMINIT_XFCT; i++)
        if(i * nTDP2OutputAlnData <= threadIdx.x) ndx = i;

    if(b.ndbCstrs <= dbstrndx + ndx)
        // no sync below: exit
        return;

    if(threadIdx.x < nTDP2OutputAlnData * (ndx+1))
        b.alndatamem[
            (qryndx * b.ndbCstrs + dbstrndx) * nTDP2OutputAlnData +
            threadIdx.x] = 0.0f;

    // assign the fields outside the (nTDP2OutputAlnData * CUS1_TBINITSP_TFMINIT_XFCT) boundaries
    if(threadIdx.x + nTDP2OutputAlnData >= nTDP2OutputAlnData * (CUS1_TBINITSP_TFMINIT_XFCT-1) &&
       threadIdx.x + nTDP2OutputAlnData < nTDP2OutputAlnData * CUS1_TBINITSP_TFMINIT_XFCT)
        b.alndatamem[
            (qryndx * b.ndbCstrs + dbstrndx) * nTDP2OutputAlnData +
            threadIdx.x + nTDP2OutputAlnData] = 0.0f;

    // assign large values to RMSDs
    if(threadIdx.x == dp2oadRMSD + nTDP2OutputAlnData * ndx)
        b.alndatamem[
            (qryndx * b.ndbCstrs + dbstrndx) * nTDP2OutputAlnData +
            threadIdx.x] = 9999.9f;

    // assign outside the (nTDP2OutputAlnData * CUS1_TBINITSP_TFMINIT_XFCT) boundaries:
    if(threadIdx.x + nTDP2OutputAlnData == dp2oadRMSD + nTDP2OutputAlnData * (CUS1_TBINITSP_TFMINIT_XFCT-1))
        b.alndatamem[
            (qryndx * b.ndbCstrs + dbstrndx) * nTDP2OutputAlnData +
            threadIdx.x + nTDP2OutputAlnData] = 9999.9f;
}

// InitGTfmMatricesAndAData
__global__ void InitGTfmMatricesAndAData(
    const Buffer b)
{
    InitGTfmMatrices(b);
    InitAlnData(b);
}


// InitTfmMatrices
__global__ void InitTfmMatrices(
    const PairsetId pairset,
    const Buffer b,
    const int sfragstep,
    const bool checkfragos)
{
    // index of the first structure to start with (blockIdx.x, refn. serial number):
    uint dbstrndx = blockIdx.x * CUS1_TBINITSP_TFMINIT_XFCT;
    uint qryndx = blockIdx.y;// query serial number
    uint sfragfct = blockIdx.z;// fragment factor
    __shared__ int wrtCache[CUS1_TBINITSP_TFMINIT_XFCT+1];
    uint ndx = 0;// relative reference index < CUS1_TBINITSP_TFMINIT_XFCT

    if(threadIdx.x < CUS1_TBINITSP_TFMINIT_XFCT) {
        wrtCache[threadIdx.x] =
            ((dbstrndx + threadIdx.x < b.ndbCstrs) && (checkfragos == false));
    }

    #pragma unroll
    for(int i = 1; i < CUS1_TBINITSP_TFMINIT_XFCT; i++)
        if(i * nTTranformMatrix <= threadIdx.x) ndx = i;

    if(checkfragos) {
        uint sfragpos = sfragfct * sfragstep;// fragment position

        if(threadIdx.x < CUS1_TBINITSP_TFMINIT_XFCT && dbstrndx + threadIdx.x < b.ndbCstrs) {
            wrtCache[threadIdx.x] = GetDbStrLength(pairset, dbstrndx+threadIdx.x);
        }

        __syncthreads();

        if(threadIdx.x < CUS1_TBINITSP_TFMINIT_XFCT && dbstrndx + threadIdx.x < b.ndbCstrs) {
            // the query of this reference (its field's under packed dispatch)
            const int qrylen = GetQueryLength(pairset, PQ(pairset, qryndx, dbstrndx + threadIdx.x));
            uint maxalnlen = myhdmin(wrtCache[threadIdx.x], qrylen);
            wrtCache[threadIdx.x] = FragPosWithinAlnBoundaries(maxalnlen, sfragstep, sfragpos, b.minfraglen);
        }
    }

    __syncthreads();

    if(wrtCache[ndx] && threadIdx.x < nTTranformMatrix * (ndx+1)) {
        uint memloc = ((qryndx * b.maxnsteps + sfragfct) * b.ndbCstrs + dbstrndx) * nTTranformMatrix;
        b.wrkmemtmibest[memloc + threadIdx.x] = 0.0f;
    }

    // assign the diagonal of ration matrix to 1s
    if(wrtCache[ndx] && (
       threadIdx.x == tfmmRot_0_0 + nTTranformMatrix * ndx ||
       threadIdx.x == tfmmRot_1_1 + nTTranformMatrix * ndx ||
       threadIdx.x == tfmmRot_2_2 + nTTranformMatrix * ndx)) {
        uint memloc = ((qryndx * b.maxnsteps + sfragfct) * b.ndbCstrs + dbstrndx) * nTTranformMatrix;
        b.wrkmemtmibest[memloc + threadIdx.x] = 1.0f;
    }
}


// CalcTfmMatrices_DynamicOrientation
__global__
void CalcTfmMatrices_DynamicOrientation(
    const PairsetId pairset,
    const Buffer b)
{
    // blockIdx.x is the reference serial number; blockIdx.y is the query serial number (index in the portion);
    // blockIdx.z is the fragment factor;
    int absndx = blockIdx.x * CUS1_TBSP_TFM_N + threadIdx.x;
    int qryndx = blockIdx.y;// query index in the portion
    // int sfragfct = blockIdx.z;//fragment factor
    int qrylen, dbstrlen;// query and reference length

    if(b.ndbCstrs <= absndx)
        // no sync below: each thread runs independently: exit
        return;

    // each thread its own reference's query: one per block, or one per field under packed dispatch
    qrylen = GetQueryLength(pairset, PQ(pairset, qryndx, absndx));
    dbstrlen = GetDbStrLength(pairset, absndx);

    // stable and symmetric:
    if(qrylen < dbstrlen)
        // original
        CalcTfmMatricesHelper<false/* REVERSE */>(b);
    else
        CalcTfmMatricesHelper<true/* REVERSE */>(b);
}

// CalcTfmMatrices
template<bool REVERSE, bool TFM_DINV>
__global__
void CalcTfmMatrices(
    const PairsetId pairset,
    const Buffer b)
{
    if(! TFM_DINV) {
        CalcTfmMatricesHelper<REVERSE>(b);
        return;
    }

    // blockIdx.x is the reference serial number; blockIdx.y is the query serial number (index in the portion);
    // blockIdx.z is the fragment factor;
    int absndx = blockIdx.x * CUS1_TBSP_TFM_N + threadIdx.x;
    int qryndx = blockIdx.y;// query index in the portion
    // int sfragfct = blockIdx.z;//fragment factor
    int qrylen, dbstrlen;// query and reference length

    if(b.ndbCstrs <= absndx)
        // no sync below: each thread runs independently: exit
        return;

    // each thread its own reference's query: one per block, or one per field under packed dispatch
    qrylen = GetQueryLength(pairset, PQ(pairset, qryndx, absndx));
    dbstrlen = GetDbStrLength(pairset, absndx);

    // stable and symmetric:
    if(qrylen < dbstrlen)
        CalcTfmMatricesHelper<!REVERSE, true/* REVERT_BACK */>(b);
    else
        CalcTfmMatricesHelper<REVERSE>(b);
}

// Instantiations:
#define INSTANTIATE_CalcTfmMatrices(tpREVERSE,tpTFM_DINV) \
    template __global__ void CalcTfmMatrices<tpREVERSE,tpTFM_DINV>( \
        const PairsetId pairset, \
        const Buffer b);

INSTANTIATE_CalcTfmMatrices(TFMTX_REVERSE_FALSE,false);
