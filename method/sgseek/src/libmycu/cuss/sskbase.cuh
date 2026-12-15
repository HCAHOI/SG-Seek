// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2024 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#ifndef __sskbase_cuh__
#define __sskbase_cuh__

#include "libgenp/gdats/PM2DVectorFields.h"
#include "libmycu/custages/transform.cuh"
#include "libmycu/custages/fields.cuh"

// template parameter values of kernel CalcSecStrs: query and reference structures
#define SSK_STRUCTS_QRIES 0
#define SSK_STRUCTS_REFNS 1

// SSKCacheCoords: cache coordinates at structure position strpos to destination position dstpos of strCoords; dstpos,
// destination position of strCoords; strpos, structure position to read the coordinates at;
template<int STRUCTS>
__device__ __forceinline__
void SSKCacheCoords(const PairsetId pairset,
    float (*__restrict__ strCoords)[pmv2DNoElems],
    int dstpos, int strpos)
{
    if(STRUCTS == SSK_STRUCTS_QRIES) {
        strCoords[dstpos][pmv2DX] = GetQueryCoord<pmv2DX>(pairset, strpos);
        strCoords[dstpos][pmv2DY] = GetQueryCoord<pmv2DY>(pairset, strpos);
        strCoords[dstpos][pmv2DZ] = GetQueryCoord<pmv2DZ>(pairset, strpos);
    } else {
        strCoords[dstpos][pmv2DX] = GetDbStrCoord<pmv2DX>(pairset, strpos);
        strCoords[dstpos][pmv2DY] = GetDbStrCoord<pmv2DY>(pairset, strpos);
        strCoords[dstpos][pmv2DZ] = GetDbStrCoord<pmv2DZ>(pairset, strpos);
    }
}

// SSKGetDistance: calculate distances between two residues in the same sequence; strCoords, cached coordinates; dstpos,
// destination position; seqpos, position several residues apart;
__device__ __forceinline__
float SSKGetDistance(
    const float (*__restrict__ strCoords)[pmv2DNoElems],
    int dstpos, int seqpos)
{
    return sqrtf(distance2(
        strCoords[dstpos][pmv2DX], strCoords[dstpos][pmv2DY], strCoords[dstpos][pmv2DZ],
        strCoords[seqpos][pmv2DX], strCoords[seqpos][pmv2DY], strCoords[seqpos][pmv2DZ]
    ));
}


#endif// __sskbase_cuh__
