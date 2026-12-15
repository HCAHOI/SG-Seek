// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2023 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#ifndef __linear_scoring2_complete_cuh__
#define __linear_scoring2_complete_cuh__

#include "libutil/macros.h"
#include "libgenp/gproc/gproc.h"
#include "libgenp/gdats/PM2DVectorFields.h"
#include "libmycu/cucom/cucommon.h"
#include "libmycu/cuproc/cuprocconf.h"
#include "libmycu/custages/fields.cuh"
#include "libmycu/custages/fragment.cuh"
#include "libmycu/custages/stagecnsts.cuh"
#include "libmycu/custages/covariance_swift_scan.cuh"
#include "libmycu/custages/scoring.cuh"
#include "libmycu/custgfrg/linear_scoring.cuh"


// CalcScoresUnrl_SWFTscanProgressive_Complete
template<int SZQNXCH>
__device__ __forceinline__
float CalcScoresUnrl_SWFTscanProgressive_Complete(
    const uint qryndx,
    const Buffer& b,
    const uint sfragfct,
    const uint dbstrdst,
    const int /* qrylen */,
    const int dbstrlen,
    const int /* qrypos */,
    const int rfnpos,
    const float d02,
    const float* __restrict__ tfmCache,
    float* __restrict__ qnxCache,
    float* __restrict__ maxCache)
{
    // initialize cache:
    for(int i = threadIdx.x; i < SZQNXCH; i += blockDim.x) {
        qnxCache[i] = -1.0f;
        maxCache[i] = 0.0f;
    }

    __syncthreads();

    const int dblen = b.ndbCposs;
    // offset to the beginning of the data along the y axis wrt query qryndx:
    const gtoff_t yofff = ((gtoff_t)qryndx * b.maxnsteps + sfragfct) * dblen * nTDPAlignedPoss;
    // (x2 to account for scores and query positions; no access error):
    gtoff_t dloc = ((gtoff_t)qryndx * b.maxnsteps + sfragfct) * dblen * 2;

    // manually unroll along data blocks: pos0, position index starting from 0
    for(int pos0 = threadIdx.x;
        // qrypos + pos0 < qrylen + threadIdx.x && //same as below
        rfnpos + pos0 < dbstrlen + threadIdx.x;
        pos0 += blockDim.x)
    {
        // starting position in tmpdpalnpossbuffer for a pair: NOTE: qrypos == rfnpos as well as qrylen == dbstrlen here
        gtoff_t dppos = yofff + dbstrdst + (rfnpos + pos0);
        float sco_r = 0.0f, qnx_r = -1.0f;// score and query position

        if(rfnpos + pos0 < dbstrlen) {
            CacheAlnPosScore_SWFTProgressive_Reg(
                d02, dppos, dblen,
                dloc + dbstrdst + pos0,// tmpdpdiagbuffers address
                b.tmpdpalnpossbuffer,// coordinates
                tfmCache,// tfm.
                &sco_r, &qnx_r,// score and query position
                b.tmpdpdiagbuffers// gmem to read query poss. from
            );
        }

        // NOTE: process WARP-width reference positions to pregressively find max score
        for(int p = 0;
            p < CUSF_TBSP_COMPLETE_INDEX_SCORE_XDIM &&
            // qrypos + pos0 + p < qrylen + threadIdx.x && //same as below
            rfnpos + pos0 + p < dbstrlen + threadIdx.x; p++)
        {
            float sco = __shfl_sync(0xffffffff, sco_r, p/* srcLane */);
            float qnx = __shfl_sync(0xffffffff, qnx_r, p/* srcLane */);

            if(sco <= 0.0f || qnx < 0.0f) continue;

            // find max score up to position qnx:
            float max =
                FindMax_SWFTProgressive_Warp
                <CUSF_TBSP_COMPLETE_INDEX_SCORE_XDIM,SZQNXCH,false/* uncnd */>(
                    qnx, qnxCache, maxCache);

            // save max score to cache:
            if(threadIdx.x == 0) {
                // extremely simple hash function for the cache index:
                int c = (int)(qnx) & (SZQNXCH-1);
                float stqnx = qnxCache[c];// stored query position
                float stsco = maxCache[c];// stored score
                float newsco = max + sco;// new score
                // NOTE: rfnpos+pos0+p represents the position relative to thread 0:
                bool half2nd = (rfnpos + pos0 + p > (dbstrlen>>1));
                // heuristics: under hash collision, update position and score wrt to which reference half is under
                // process:
                if(stqnx < 0.0f ||
                  (stqnx == qnx && stsco < newsco) ||
                  ((half2nd && stqnx < qnx) || (!half2nd && qnx < stqnx))) {
                    qnxCache[c] = qnx;
                    maxCache[c] = newsco;
                }
            }

            __syncwarp();
        }
    }

    // find max score over all query positions:
    float max =
        FindMax_SWFTProgressive_Warp
        <CUSF_TBSP_COMPLETE_INDEX_SCORE_XDIM,SZQNXCH,true/* uncnd */>(
            0.0f, qnxCache, maxCache);

    max = __shfl_sync(0xffffffff, max, 0/* srcLane */);
    return max;
}


#endif// __linear_scoring2_complete_cuh__
