// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2026 Mindaugas Margelevicius                       *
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
#include "libmycu/custages/fields.cuh"
#include "ssk.cuh"

// #define CUSS_SECSTR_TESTPRINT 0

// CalcSecStrs
template<int STRUCTS>
__global__
void CalcSecStrs(const PairsetId pairset)
{
    // blockIdx.x is the block index of positions; blockIdx.y is the serial number of query or reference structure;
    const int strndx = blockIdx.y;
    enum{   nMRG0 = 2,// margin from one end
            nMRG2 = 4,// total margin: two from both ends
            nMAXPOS = CUSS_CALCSTR_XDIM + nMRG2// #max positions in the cache
    };
    // cache for coordinates:
    __shared__ float strCoords[nMAXPOS][pmv2DNoElems];
    // cache for distances along str. positions: two, three, four residues apart no bank conflicts as long as inner-most
    // dimension is appropriately odd
    __shared__ float dstCache[nMAXPOS][cssTotal];
    // relative position index:
    const int ndx0 = blockIdx.x * blockDim.x;
    const int ndx = ndx0 + threadIdx.x;
    int strlen;// structure length
    int strdst;// distance in positions to the beginning of structures

    // NOTE: pps2DLen and pps2DDist assumed to be adjacent: see PM2DVectorFields.h! reuse ccmCache
    if(threadIdx.x == 0) {
        if(STRUCTS == SSK_STRUCTS_QRIES)
                ((int*)(strCoords[0]))[0] =  GetQueryLength(pairset, strndx);
        else    ((int*)(strCoords[0]))[0] =  GetDbStrLength(pairset, strndx);
    }

    if(threadIdx.x == 32) {// next warp
        int strdst0;
        if(STRUCTS == SSK_STRUCTS_QRIES) {
            ((int*)(strCoords[0]))[1] = strdst0 = GetQueryDst(pairset, strndx);
            ((int*)(strCoords[0]))[2] = GetQueryStrField<INTYPE,pmv2D_Ins_Ch_Ord>(pairset, strdst0);
        } else {
            ((int*)(strCoords[0]))[1] = strdst0 = GetDbStrDst(pairset, strndx);
            ((int*)(strCoords[0]))[2] = GetDbStrField<INTYPE,pmv2D_Ins_Ch_Ord>(pairset, strdst0);
        }
    }

    __syncthreads();

    // NOTE: no bank conflict when two threads from the same warp access the same address;
    strlen = ((int*)(strCoords[0]))[0];
    strdst = ((int*)(strCoords[0]))[1];

    {
        int type = ((int*)(strCoords[0]))[2];
        if(GetMoleculeType(type) != gtmtProtein) return;
    }

    __syncthreads();

    // all threads in the block exit if thread 0 is out of bounds
    if(strlen <= ndx0) return;

    bool cond = // condition of whether the first margin is valid for calculation
        (threadIdx.x < nMRG0 &&
        0 <= ndx0-(int)threadIdx.x-1 && ndx0-(int)threadIdx.x-1 < strlen);


    // cache coordinates
    if(ndx < strlen)
        SSKCacheCoords<STRUCTS>(pairset,
            strCoords, threadIdx.x + nMRG0/* dstpos */, strdst + ndx/* strpos */);

    // cache additional coordinates for two positions at both ends
    if(cond)
        SSKCacheCoords<STRUCTS>(pairset,
            strCoords, nMRG0-threadIdx.x-1/* dstpos */, strdst + ndx0-threadIdx.x-1);

    if(CUSS_CALCSTR_XDIM <= threadIdx.x+nMRG0 && ndx0+threadIdx.x+nMRG0 < strlen)
        SSKCacheCoords<STRUCTS>(pairset,
            strCoords, nMRG0+threadIdx.x+nMRG0/* dstpos */, strdst + ndx0+threadIdx.x+nMRG0);

    __syncthreads();

    // calculate distances
    if(ndx < strlen)
        SSKCalcDistances<nMAXPOS>(dstCache, strCoords, threadIdx.x + nMRG0/* dstpos */);

    // calculate distances at one of the boundaries (beginning)
    if(cond)
        SSKCalcDistances<nMAXPOS>(dstCache, strCoords, nMRG0-threadIdx.x-1/* dstpos */);

    __syncthreads();

    // assign secondary structure
    char ss = pmvLOOP;// loop/coil

    cond = (ndx0+threadIdx.x+nMRG0 < strlen) && ((threadIdx.x < nMRG0)? cond: 1);

    if(cond) ss = SSKAassignSecStr<nMRG0>(dstCache, threadIdx.x);

    // write secondary structure to gmem
    if(ndx < strlen) {
        if(STRUCTS == SSK_STRUCTS_QRIES)
                SetQuerySecStr(pairset, strdst + ndx, ss);
        else    SetDbStrSecStr(pairset, strdst + ndx, ss);
    }

}

// Instantiations
#define INSTANTIATE_CalcSecStrs(tpSTRUCTS) \
    template \
    __global__ void CalcSecStrs<tpSTRUCTS>(const PairsetId pairset);

INSTANTIATE_CalcSecStrs(SSK_STRUCTS_QRIES);
INSTANTIATE_CalcSecStrs(SSK_STRUCTS_REFNS);
