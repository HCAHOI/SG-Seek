// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2023 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#ifndef __linear_scoring_cuh__
#define __linear_scoring_cuh__

#include "libutil/macros.h"
#include "libgenp/gproc/gproc.h"
#include "libgenp/gdats/PM2DVectorFields.h"
#include "libmympbase/mpstages/linearscoringbase.h"
#include "libmycu/cucom/cucommon.h"
#include "libmycu/cuproc/cuprocconf.h"
#include "libmycu/custages/fragment.cuh"
#include "libmycu/custages/fields.cuh"


// NNBruteReference / NNBruteQuery: the same nearest-neighbour answer as the k-d tree walks below, computed by scanning
// every position instead of descending an index.
template<int SECSTRFILT>
__device__ __forceinline__
void NNBruteReference(const PairsetId pairset,
    int& nestndx,
    float& rxn, float& ryn, float& rzn,
    float qx, float qy, float qz, char qss,
    int dbstrdst, int dbstrlen)
{
    float nestdst = 9.9e6f;

    // No early exit on an exact hit, and that is not a semantic change: the update test is a strict dst2 < nestdst, so
    // once nestdst is 0 no later position can replace the winner.
    #pragma unroll 4
    for(int j = 0; j < dbstrlen; j++)
    {
        char rss = 0;
        if(SECSTRFILT == 1) rss = GetDbStrSS(pairset, dbstrdst + j);

        // every lane of the warp reads the same j: a broadcast, not a gather
        float rx = GetDbStrCoord<pmv2DX>(pairset, dbstrdst + j);
        float ry = GetDbStrCoord<pmv2DY>(pairset, dbstrdst + j);
        float rz = GetDbStrCoord<pmv2DZ>(pairset, dbstrdst + j);

        float dst2 = distance2(qx, qy, qz,  rx, ry, rz);

        if((nestndx < 0 || dst2 < nestdst)
            && ((SECSTRFILT == 1)? (rss == qss): 1))
        {
            nestdst = dst2;
            rxn = rx; ryn = ry; rzn = rz;
            nestndx = j;// already the original index; no remap
        }
    }

    if(SECSTRFILT == 1) {
        if(64.0f < nestdst) nestndx = -1;
    }
}

// NNBruteQuery: the mirror, scanning the query structure for the nearest to a reference atom.
template<int SECSTRFILT>
__device__ __forceinline__
void NNBruteQuery(const PairsetId pairset,
    int& nestndx,
    float& qxn, float& qyn, float& qzn,
    float rx, float ry, float rz, char rss,
    int qrydst, int qrylen)
{
    float nestdst = 9.9e6f;

    // see the note in NNBruteReference: the break is removable without changing the answer
    #pragma unroll 4
    for(int j = 0; j < qrylen; j++)
    {
        char qss = 0;
        if(SECSTRFILT == 1) qss = GetQuerySS(pairset, qrydst + j);

        float qx = GetQueryCoord<pmv2DX>(pairset, qrydst + j);
        float qy = GetQueryCoord<pmv2DY>(pairset, qrydst + j);
        float qz = GetQueryCoord<pmv2DZ>(pairset, qrydst + j);

        float dst2 = distance2(rx, ry, rz,  qx, qy, qz);

        if((nestndx < 0 || dst2 < nestdst)
            && ((SECSTRFILT == 1)? (qss == rss): 1))
        {
            nestdst = dst2;
            qxn = qx; qyn = qy; qzn = qz;
            nestndx = j;
        }
    }

    if(SECSTRFILT == 1) {
        if(64.0f < nestdst) nestndx = -1;
    }
}


#endif// __linear_scoring_cuh__
