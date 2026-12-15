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
#include "libmycu/cucom/mysort.cuh"
#include "libmycu/cumath/cumath.h"
#include "libmycu/cuproc/cuprocconf.h"
#include "libmycu/culayout/cuconstant.cuh"
#include "libmycu/custages/fields.cuh"
#include "libmycu/custages/stagecnsts.cuh"
#include "libmycu/custages/covariance.cuh"
#include "libmycu/custages/covariance_refn.cuh"
#include "libmycu/custages/transform.cuh"
#include "scoring.cuh"

// InitWithTypeCompatibility
__global__ void InitWithTypeCompatibility(
    const PairsetId pairset,
    const Buffer b)
{
    const uint dbstrndx = blockIdx.x * blockDim.x + threadIdx.x;// reference
    const uint qryndx = blockIdx.y;// query
    const uint sfragfct = blockIdx.z;// fragment factor

    const uint mloc = ((qryndx * b.maxnsteps + sfragfct) * nTAuxWorkingMemoryVars) * b.ndbCstrs;

    #pragma unroll
    for(int f = 0; f < nTAuxWorkingMemoryVars; f++)
        b.wrkmemaux[mloc + f * b.ndbCstrs + dbstrndx] = 0.0f;

    if(sfragfct != 0) return;// all block exits!

    if(dbstrndx < b.ndbCstrs) {
        const uint qrydst = GetQueryDst(pairset, PQ(pairset, qryndx, dbstrndx));
        const int qrytype = GetMoleculeType(GetQueryStrField<INTYPE,pmv2D_Ins_Ch_Ord>(pairset, qrydst));
        const uint dbstrdst = GetDbStrDst(pairset, dbstrndx);
        const int dbstrtype = GetMoleculeType(GetDbStrField<INTYPE,pmv2D_Ins_Ch_Ord>(pairset, dbstrdst));
        if(qrytype != dbstrtype)
            b.wrkmemaux[mloc + tawmvConverged * b.ndbCstrs + dbstrndx] =
                (float)CONVERGED_LOWTMSC_bitval;
    }
}

// InitScores
template<int INITOPT>
__global__ void InitScores(
    const Buffer b,
    const uint /* minfraglen */,
    const bool checkfragos)
{
    // index of the reference structure: blockDim.x == CUS1_TBSP_SCORE_SET_XDIM
    uint dbstrndx = blockIdx.x * blockDim.x + threadIdx.x;
    uint qryndx = blockIdx.y;// query serial number
    uint sfragfct = blockIdx.z;// fragment factor


// //{{TODO


    if(b.ndbCstrs <= dbstrndx)
        // no sync below: exit
        return;

    uint mloc = ((qryndx * b.maxnsteps + sfragfct) * nTAuxWorkingMemoryVars) * b.ndbCstrs;

    if(INITOPT & INITOPT_ALL) {
        #pragma unroll
        for(int f = 0; f < nTAuxWorkingMemoryVars; f++)
            if(!(INITOPT & INITOPT_KEEP_CONVFLAG) || f != tawmvConverged)
                b.wrkmemaux[mloc + f * b.ndbCstrs + dbstrndx] = 0.0f;
    }

    // NOTE: one read and write are more efficient than two reads plus additional calculation (for bounds) and these
    // memory instructions (done when checking whether a pair is out of bounds)
    if(INITOPT & INITOPT_BEST)
        b.wrkmemaux[mloc + tawmvBestScore * b.ndbCstrs + dbstrndx] = 0.0f;

    if(INITOPT & INITOPT_CURRENT)
        b.wrkmemaux[mloc + tawmvScore * b.ndbCstrs + dbstrndx] = 0.0f;


    if(INITOPT & INITOPT_QRYRFNPOS) {
        b.wrkmemaux[mloc + tawmvQRYpos * b.ndbCstrs + dbstrndx] = 0.0f;
        b.wrkmemaux[mloc + tawmvRFNpos * b.ndbCstrs + dbstrndx] = 0.0f;
    }


    if(INITOPT & INITOPT_FRAGSPECS) {
        b.wrkmemaux[mloc + tawmvSubFragNdxCurrent * b.ndbCstrs + dbstrndx] = 0.0f;
        b.wrkmemaux[mloc + tawmvSubFragPosCurrent * b.ndbCstrs + dbstrndx] = 0.0f;
    }


    if(INITOPT & INITOPT_NALNPOSS)
        b.wrkmemaux[mloc + tawmvNAlnPoss * b.ndbCstrs + dbstrndx] = 0.0f;


    if(INITOPT & INITOPT_CONVFLAG_ALL)
        b.wrkmemaux[mloc + tawmvConverged * b.ndbCstrs + dbstrndx] = 0.0f;


    if(INITOPT &
        (INITOPT_CONVFLAG_FRAGREF | INITOPT_CONVFLAG_SCOREDP |
        INITOPT_CONVFLAG_NOTMPRG | INITOPT_CONVFLAG_LOWTMSC |
        INITOPT_CONVFLAG_LOWTMSC_SET))
    {
        mloc += tawmvConverged * b.ndbCstrs + dbstrndx;
        int convflag = b.wrkmemaux[mloc];// float->int

        // NOTE: do not set any value if the process for this pair is to terminate
        if(convflag & CONVERGED_LOWTMSC_bitval) return;

        if(INITOPT & INITOPT_CONVFLAG_FRAGREF)
            if(convflag & CONVERGED_FRAGREF_bitval)
                convflag = convflag & (~CONVERGED_FRAGREF_bitval);

        if(INITOPT & INITOPT_CONVFLAG_SCOREDP)
            if(convflag & CONVERGED_SCOREDP_bitval)
                convflag = convflag & (~CONVERGED_SCOREDP_bitval);

        if(INITOPT & INITOPT_CONVFLAG_NOTMPRG)
            if(convflag & CONVERGED_NOTMPRG_bitval)
                convflag = convflag & (~CONVERGED_NOTMPRG_bitval);

        if(INITOPT & INITOPT_CONVFLAG_LOWTMSC)
            if(convflag & CONVERGED_LOWTMSC_bitval)
                convflag = convflag & (~CONVERGED_LOWTMSC_bitval);

        if(INITOPT & INITOPT_CONVFLAG_LOWTMSC_SET)
            convflag = convflag | (CONVERGED_LOWTMSC_bitval);

        b.wrkmemaux[mloc] = (float)convflag;// int->float
    }
}

// Instantiations:
#define INSTANTIATE_InitScores(tpINITOPT) \
    template __global__ void InitScores<tpINITOPT>( \
        const Buffer b, \
        const uint minfraglen, \
        const bool checkfragos);

INSTANTIATE_InitScores(INITOPT_ALL);
INSTANTIATE_InitScores(INITOPT_ALL|INITOPT_KEEP_CONVFLAG);
INSTANTIATE_InitScores(INITOPT_BEST);
INSTANTIATE_InitScores(INITOPT_CURRENT);
INSTANTIATE_InitScores(INITOPT_QRYRFNPOS);
INSTANTIATE_InitScores(INITOPT_FRAGSPECS);
INSTANTIATE_InitScores(INITOPT_NALNPOSS);
INSTANTIATE_InitScores(INITOPT_CONVFLAG_ALL);
INSTANTIATE_InitScores(INITOPT_CONVFLAG_FRAGREF);
INSTANTIATE_InitScores(INITOPT_CONVFLAG_SCOREDP);
INSTANTIATE_InitScores(INITOPT_CONVFLAG_NOTMPRG);
INSTANTIATE_InitScores(INITOPT_CONVFLAG_LOWTMSC);
INSTANTIATE_InitScores(INITOPT_CONVFLAG_LOWTMSC_SET|INITOPT_ALL);
INSTANTIATE_InitScores(INITOPT_CONVFLAG_FRAGREF|INITOPT_CONVFLAG_SCOREDP);
INSTANTIATE_InitScores(INITOPT_NALNPOSS|INITOPT_CONVFLAG_SCOREDP);
INSTANTIATE_InitScores(INITOPT_BEST|INITOPT_CONVFLAG_ALL);
INSTANTIATE_InitScores(INITOPT_BEST|INITOPT_CONVFLAG_FRAGREF|INITOPT_CONVFLAG_SCOREDP|INITOPT_CONVFLAG_NOTMPRG);

// SaveLastScore
__global__ void SaveLastScore0(
    const Buffer b)
{
    // index of the structure to start with (blockIdx.x, refn. serial number):
    uint dbstrndx = blockIdx.x * blockDim.x + threadIdx.x;
    uint qryndx = blockIdx.y;// query serial number

    if(b.ndbCstrs <= dbstrndx)
        // no sync below: exit
        return;

    uint mloc0 = ((qryndx * b.maxnsteps + 0) * nTAuxWorkingMemoryVars) * b.ndbCstrs;

    int converged = b.wrkmemaux[mloc0 + tawmvConverged * b.ndbCstrs + dbstrndx];// float->int

    // score convergence applies:
    if(converged & (CONVERGED_SCOREDP_bitval | CONVERGED_LOWTMSC_bitval)) return;

    b.wrkmemaux[mloc0 + tawmvBest0 * b.ndbCstrs + dbstrndx] =
        b.wrkmemaux[mloc0 + tawmvBestScore * b.ndbCstrs + dbstrndx];
}

// SaveBestScoreAmongBests
__global__ void SaveBestScoreAmongBests(
    const Buffer b,
    const uint effnsteps)
{
    // index of the structure (blockIdx.x, refn. serial number):
    uint dbstrndx = blockIdx.x * blockDim.x + threadIdx.x;
    uint qryndx = blockIdx.y;// query serial number
    __shared__ float scvCache[CUS1_TBSP_SCORE_MAX_YDIM][CUS1_TBSP_SCORE_MAX_XDIM+1];
    __shared__ uint ndxCache[CUS1_TBSP_SCORE_MAX_YDIM][CUS1_TBSP_SCORE_MAX_XDIM+1];

    scvCache[threadIdx.y][threadIdx.x] = 0.0f;
    ndxCache[threadIdx.y][threadIdx.x] = 0;

    // no sync; threads do not access other cells below

    for(uint sfragfct = threadIdx.y; sfragfct < effnsteps; sfragfct += blockDim.y) {
        float bscore = 0.0f;
        if(dbstrndx < b.ndbCstrs)// READ, coalesced for multiple references
            bscore = b.wrkmemaux[b.AuxIndex(qryndx, sfragfct, 0) + tawmvBestScore * b.ndbCstrs + dbstrndx];
        if(scvCache[threadIdx.y][threadIdx.x] < bscore) {
            scvCache[threadIdx.y][threadIdx.x] = bscore;
            ndxCache[threadIdx.y][threadIdx.x] = sfragfct;
        }
        // no sync, every thread works in its own space
    }

    __syncthreads();

    // reduce/unroll for max best score over the fragment factors:
    for(int ydim = (CUS1_TBSP_SCORE_MAX_YDIM>>1); ydim >= 1; ydim >>= 1) {
        if(threadIdx.y < ydim &&
            scvCache[threadIdx.y][threadIdx.x] <
            scvCache[threadIdx.y+ydim][threadIdx.x])
        {
            scvCache[threadIdx.y][threadIdx.x] = scvCache[threadIdx.y+ydim][threadIdx.x];
            ndxCache[threadIdx.y][threadIdx.x] = ndxCache[threadIdx.y+ydim][threadIdx.x];
        }

        __syncthreads();
    }

    // scvCache[0][...] now contains maximum
    if(threadIdx.y == 0) {
        uint sfragfct = ndxCache[0][threadIdx.x];
        uint mloc0 = ((qryndx * b.maxnsteps + 0) * nTAuxWorkingMemoryVars) * b.ndbCstrs;
        uint mloc = ((qryndx * b.maxnsteps + sfragfct) * nTAuxWorkingMemoryVars) * b.ndbCstrs;
        float bscore = scvCache[0][threadIdx.x];
        if(sfragfct != 0 && dbstrndx < b.ndbCstrs) {
            float qrypos = b.wrkmemaux[mloc + tawmvQRYpos * b.ndbCstrs + dbstrndx];
            float rfnpos = b.wrkmemaux[mloc + tawmvRFNpos * b.ndbCstrs + dbstrndx];
            // coalesced WRITE for multiple references
            b.wrkmemaux[mloc0 + tawmvBestScore * b.ndbCstrs + dbstrndx] = bscore;
            b.wrkmemaux[mloc0 + tawmvQRYpos * b.ndbCstrs + dbstrndx] = qrypos;
            b.wrkmemaux[mloc0 + tawmvRFNpos * b.ndbCstrs + dbstrndx] = rfnpos;
        }
        if(dbstrndx < b.ndbCstrs)
            b.wrkmemaux[mloc0 + tawmvInitialBest * b.ndbCstrs + dbstrndx] = bscore;
    }
}

// CheckScoreConvergence
__global__ void CheckScoreConvergence(
    const Buffer b)
{
    // index of the structure to start with (blockIdx.x, refn. serial number):
    uint dbstrndx = blockIdx.x * blockDim.x + threadIdx.x;
    uint qryndx = blockIdx.y;// query serial number
    int sfragfct = blockIdx.z;// fragment factor

    if(b.ndbCstrs <= dbstrndx)
        // no sync below, threads process independently: exit
        return;

    uint mloc0 = ((qryndx * b.maxnsteps + 0) * nTAuxWorkingMemoryVars) * b.ndbCstrs;
    uint mloc = ((qryndx * b.maxnsteps + sfragfct) * nTAuxWorkingMemoryVars) * b.ndbCstrs;

    int converged = b.wrkmemaux[mloc + tawmvConverged * b.ndbCstrs + dbstrndx];// float->int

    // score convergence applies:
    if(converged & (CONVERGED_SCOREDP_bitval | CONVERGED_LOWTMSC_bitval)) return;

    // best scores are recorded at a fragment factor position of 0
    float prevbest0 = b.wrkmemaux[mloc0 + tawmvBest0 * b.ndbCstrs + dbstrndx];
    float best0 = b.wrkmemaux[mloc0 + tawmvBestScore * b.ndbCstrs + dbstrndx];

    // check score convergence; populate convergence flag over all fragment factors
    if(fabsf(best0-prevbest0) < SCORE_CONVEPSILON)
        b.wrkmemaux[mloc + tawmvConverged * b.ndbCstrs + dbstrndx] =
            (float)(converged | CONVERGED_SCOREDP_bitval);
}

// SaveBestScoreAndTM
template<bool WRITEFRAGINFO>
__global__ void SaveBestScoreAndTM(
    const Buffer b,
    const int sfragstep)
{
    // index of the first structure to start with (blockIdx.x, refn. serial number):
    uint dbstrndx = blockIdx.x * CUS1_TBINITSP_TMSAVE_XFCT;
    uint qryndx = blockIdx.y;// query serial number
    uint sfragfct = blockIdx.z;// fragment factor
    uint ndx = 0;// relative reference index < CUS1_TBINITSP_TMSAVE_XFCT
    __shared__ float scvCache[CUS1_TBINITSP_TMSAVE_XFCT];


    if(threadIdx.x < CUS1_TBINITSP_TMSAVE_XFCT)
        scvCache[threadIdx.x] = 0.0f;

    uint mloc = ((qryndx * b.maxnsteps + sfragfct) * nTAuxWorkingMemoryVars) * b.ndbCstrs;

    if(threadIdx.x < CUS1_TBINITSP_TMSAVE_XFCT && dbstrndx + threadIdx.x < b.ndbCstrs) {
        scvCache[threadIdx.x] = b.wrkmemaux[mloc + tawmvScore * b.ndbCstrs + dbstrndx + threadIdx.x];
        float best = b.wrkmemaux[mloc + tawmvBestScore * b.ndbCstrs + dbstrndx + threadIdx.x];
        if(scvCache[threadIdx.x] <= best) scvCache[threadIdx.x] = 0.0f;
    }

    __syncthreads();

    #pragma unroll
    for(int i = 1; i < CUS1_TBINITSP_TMSAVE_XFCT; i++)
        if(i * nTTranformMatrix <= threadIdx.x) ndx = i;

    // save scores first
    if(threadIdx.x < CUS1_TBINITSP_TMSAVE_XFCT && scvCache[threadIdx.x]) {
        b.wrkmemaux[mloc + tawmvBestScore * b.ndbCstrs + dbstrndx + threadIdx.x] = scvCache[threadIdx.x];

        if(WRITEFRAGINFO) {
            // NOTE: using this function with WRITEFRAGINFO==true will not be correct and may lead to inconsistent
            // results in the final stage of the best alignment refinement!

            b.wrkmemaux[mloc + tawmvSubFragPosCurrent * b.ndbCstrs + dbstrndx + threadIdx.x] =
                sfragfct * sfragstep;
        }
    }

    // save transformation matrices next
    if(threadIdx.x < nTTranformMatrix * (ndx+1) && scvCache[ndx]) {
        mloc = ((qryndx * b.maxnsteps + sfragfct) * b.ndbCstrs + dbstrndx) * nTTranformMatrix + threadIdx.x;
        float value = b.wrkmemtm[mloc];
        b.wrkmemtmibest[mloc] = value;
    }
}

// Instantiations:
#define INSTANTIATE_SaveBestScoreAndTM(tpWRITEFRAGINFO) \
    template __global__ void SaveBestScoreAndTM<tpWRITEFRAGINFO>( \
        const Buffer b, \
        const int sfragstep);

INSTANTIATE_SaveBestScoreAndTM(false);
INSTANTIATE_SaveBestScoreAndTM(true);


// SaveBestScoreAndTMAmongBests
template<
    bool WRITEFRAGINFO,
    bool GRANDUPDATE,
    bool FORCEWRITEFRAGINFO,
    int SECONDARYUPDATE>
__global__
void SaveBestScoreAndTMAmongBests(
    const uint ndbCstrs,
    const uint maxnsteps,
    const uint effnsteps,
    float* __restrict__ wrkmemtmibest,
    float* __restrict__ tfmmem,
    float* __restrict__ wrkmemaux,
    float* __restrict__ wrkmemtmibest2nd)
{
    // index of the structure (blockIdx.x, refn. serial number):
    uint dbstrndx = blockIdx.x * blockDim.x + threadIdx.x;
    uint qryndx = blockIdx.y;// query serial number
    __shared__ float scvCache[CUS1_TBSP_SCORE_MAX_YDIM][CUS1_TBSP_SCORE_MAX_XDIM+1];
    __shared__ uint ndxCache[CUS1_TBSP_SCORE_MAX_YDIM][CUS1_TBSP_SCORE_MAX_XDIM+1];

    scvCache[threadIdx.y][threadIdx.x] = 0.0f;
    ndxCache[threadIdx.y][threadIdx.x] = 0;

    // no sync; threads do not access other cells below

    for(uint sfragfct = threadIdx.y; sfragfct < /* maxnsteps */effnsteps; sfragfct += blockDim.y) {
        float bscore = 0.0f;
        uint mloc = ((qryndx * maxnsteps + sfragfct) * nTAuxWorkingMemoryVars) * ndbCstrs;
        if(dbstrndx < ndbCstrs)// READ, coalesced for multiple references
            bscore = wrkmemaux[mloc + tawmvBestScore * ndbCstrs + dbstrndx];
        if(scvCache[threadIdx.y][threadIdx.x] < bscore) {
            scvCache[threadIdx.y][threadIdx.x] = bscore;
            ndxCache[threadIdx.y][threadIdx.x] = sfragfct;
        }
        // no sync, every thread works in its own space
    }

    __syncthreads();

    // reduce/unroll for max best score over the fragment factors:
    for(int ydim = (CUS1_TBSP_SCORE_MAX_YDIM>>1); ydim >= 1; ydim >>= 1) {
        if(threadIdx.y < ydim &&
            scvCache[threadIdx.y][threadIdx.x] <
            scvCache[threadIdx.y+ydim][threadIdx.x])
        {
            scvCache[threadIdx.y][threadIdx.x] = scvCache[threadIdx.y+ydim][threadIdx.x];
            ndxCache[threadIdx.y][threadIdx.x] = ndxCache[threadIdx.y+ydim][threadIdx.x];
        }

        __syncthreads();
    }

    // scvCache[0][...] now contains maximum
    uint sfragfct = ndxCache[0][threadIdx.x];
    bool wrtgrand = 0;
    bool wrt2ndry = (SECONDARYUPDATE == SECONDARYUPDATE_UNCONDITIONAL);

    // write scores first
    if(threadIdx.y == 0) {
        ndxCache[1][threadIdx.x] = 0;
        ndxCache[2][threadIdx.x] = wrt2ndry;
        uint mloc0 = ((qryndx * maxnsteps + 0) * nTAuxWorkingMemoryVars) * ndbCstrs;
        uint mloc = ((qryndx * maxnsteps + sfragfct) * nTAuxWorkingMemoryVars) * ndbCstrs;
        if(sfragfct != 0 && dbstrndx < ndbCstrs) {
            float bscore = scvCache[0][threadIdx.x];
            // coalesced WRITE for multiple references
            wrkmemaux[mloc0 + tawmvBestScore * ndbCstrs + dbstrndx] = bscore;
        }
        // update the grand best scores
        if(dbstrndx < ndbCstrs) {
            float bscore2nd;
            float bscore = scvCache[0][threadIdx.x];
            float grand = wrkmemaux[mloc0 + tawmvGrandBest * ndbCstrs + dbstrndx];
            {
                uint mloc20 = ((qryndx * maxnsteps + 0) * ndbCstrs + ndbCstrs) * nTTranformMatrix;
                if(SECONDARYUPDATE == SECONDARYUPDATE_CONDITIONAL) {
                    // NOTE: 2nd'ry scores written immediately following tfms
                    bscore2nd = wrkmemtmibest2nd[mloc20 + dbstrndx];
                    ndxCache[2][threadIdx.x] = wrt2ndry = (bscore2nd < bscore);// reuse cache
                }
                if(wrt2ndry) wrkmemtmibest2nd[mloc20 + dbstrndx] = bscore;
            }
            if(GRANDUPDATE)
                ndxCache[1][threadIdx.x] = wrtgrand = (grand < bscore);// reuse cache
            // coalesced WRITE for multiple references
            if(wrtgrand)
                wrkmemaux[mloc0 + tawmvGrandBest * ndbCstrs + dbstrndx] = bscore;
            if(WRITEFRAGINFO && (FORCEWRITEFRAGINFO || wrtgrand)) {
                float frgndx = wrkmemaux[mloc + tawmvSubFragNdxCurrent * ndbCstrs + dbstrndx];
                float frgpos = wrkmemaux[mloc + tawmvSubFragPosCurrent * ndbCstrs + dbstrndx];
                wrkmemaux[mloc0 + tawmvSubFragNdx * ndbCstrs + dbstrndx] = frgndx;
                wrkmemaux[mloc0 + tawmvSubFragPos * ndbCstrs + dbstrndx] = frgpos;
            }
        }
    }

    __syncthreads();

    // NOTE: change indexing so that threadIdx.y refers to a different reference
    sfragfct = ndxCache[0][threadIdx.y];
    wrtgrand = ndxCache[1][threadIdx.y];
    wrt2ndry = ndxCache[2][threadIdx.y];

    __syncthreads();

    // NOTE: change reference structure indexing: threadIdx.x -> threadIdx.y
    dbstrndx = blockIdx.x * blockDim.x + threadIdx.y;

    // READ and WRITE iteration-best transformation matrices
    if(threadIdx.x < nTTranformMatrix && dbstrndx < ndbCstrs) {
        uint mloc0 = ((qryndx * maxnsteps + 0) * ndbCstrs + dbstrndx) * nTTranformMatrix + threadIdx.x;
        uint mloc = ((qryndx * maxnsteps + sfragfct) * ndbCstrs + dbstrndx) * nTTranformMatrix + threadIdx.x;
        float value = 0.0f;
        if(sfragfct != 0 || wrtgrand || wrt2ndry) value = wrkmemtmibest[mloc];// READ from gmem
        if(sfragfct != 0) wrkmemtmibest[mloc0] = value;// WRITE to gmem
        // save this transformation matrix for tfmmem below
        scvCache[threadIdx.y][threadIdx.x] = value;
    }

    __syncthreads();

    // WRITE the transformation matrix with the currently grand best score
    if(wrtgrand && threadIdx.x < nTTranformMatrix && dbstrndx < ndbCstrs) {
        uint tfmloc = (qryndx * ndbCstrs + dbstrndx) * nTTranformMatrix + threadIdx.x;
        tfmmem[tfmloc] = scvCache[threadIdx.y][threadIdx.x];
    }

    // WRITE tfm corresponding to the best-performing over all wrkmemtmibest of multiple passes
    if(wrt2ndry && threadIdx.x < nTTranformMatrix && dbstrndx < ndbCstrs) {
        uint mloc0 = ((qryndx * maxnsteps + 0) * ndbCstrs + dbstrndx) * nTTranformMatrix + threadIdx.x;
        wrkmemtmibest2nd[mloc0] = scvCache[threadIdx.y][threadIdx.x];
    }
}

// Instantiations:
#define INSTANTIATE_SaveBestScoreAndTMAmongBests( \
    tpWRITEFRAGINFO,tpGRANDUPDATE,tpFORCEWRITEFRAGINFO,tpSECONDARYUPDATE) \
    template __global__ void SaveBestScoreAndTMAmongBests \
        <tpWRITEFRAGINFO,tpGRANDUPDATE,tpFORCEWRITEFRAGINFO,tpSECONDARYUPDATE>( \
            const uint ndbCstrs, const uint maxnsteps, const uint effnsteps, \
            float* __restrict__ wrkmemtmibest, \
            float* __restrict__ tfmmem, \
            float* __restrict__ wrkmemaux, \
            float* __restrict__ wrkmemtmibest2nd);

INSTANTIATE_SaveBestScoreAndTMAmongBests(false,true,false,SECONDARYUPDATE_NOUPDATE);
INSTANTIATE_SaveBestScoreAndTMAmongBests(false,true,false,SECONDARYUPDATE_UNCONDITIONAL);
INSTANTIATE_SaveBestScoreAndTMAmongBests(false,true,false,SECONDARYUPDATE_CONDITIONAL);
INSTANTIATE_SaveBestScoreAndTMAmongBests(true,true,false,SECONDARYUPDATE_NOUPDATE);
INSTANTIATE_SaveBestScoreAndTMAmongBests(true,true,true,SECONDARYUPDATE_NOUPDATE);


// ProductionSaveBestScoresAndTMAmongBests
template<bool WRITEFRAGINFO, bool CONDITIONAL>
__global__
void ProductionSaveBestScoresAndTMAmongBests(
    const PairsetId pairset,
    const Buffer b,
    const uint effnsteps)
{
    // index of the structure (blockIdx.x, refn. serial number):
    uint dbstrndx = blockIdx.x * blockDim.x + threadIdx.x;
    uint qryndx = blockIdx.y;// query serial number
    enum {
        // array index for query
        QRYX = CUS1_TBSP_SCORE_MAX_XDIM,
        // #alignment data entries to write
        nADT = (nTDP2OutputAlnDataPart2 - dp2oadScoreQ)
    };
    __shared__ float scvCache[CUS1_TBSP_SCORE_MAX_YDIM][CUS1_TBSP_SCORE_MAX_XDIM+1];
    __shared__ uint ndxCache[CUS1_TBSP_SCORE_MAX_YDIM][CUS1_TBSP_SCORE_MAX_XDIM+1];
    __shared__ float adtCache[CUS1_TBSP_SCORE_MAX_XDIM][nADT];
    __shared__ int lenCache[CUS1_TBSP_SCORE_MAX_XDIM+1];
    // each reference's query length: one query per block, or one per field under packed dispatch
    __shared__ int qlenCache[CUS1_TBSP_SCORE_MAX_XDIM];
    __shared__ int ctpCache[CUS1_TBSP_SCORE_MAX_XDIM+1];// types

    scvCache[threadIdx.y][threadIdx.x] = 0.0f;
    ndxCache[threadIdx.y][threadIdx.x] = 0;

    if(threadIdx.y < nADT && dbstrndx < b.ndbCstrs)
        adtCache[threadIdx.x][threadIdx.y] = 0.0f;

    if(threadIdx.y == 0 && dbstrndx < b.ndbCstrs)
        lenCache[threadIdx.x] = GetDbStrLength(pairset, dbstrndx);

    if(threadIdx.y == 1 && dbstrndx < b.ndbCstrs)
        qlenCache[threadIdx.x] = GetQueryLength(pairset, PQ(pairset, qryndx, dbstrndx));

    if(threadIdx.y == 2 && dbstrndx < b.ndbCstrs) {
        uint dbstrdst = GetDbStrDst(pairset, dbstrndx);
        ctpCache[threadIdx.x] = GetMoleculeType(GetDbStrField<INTYPE,pmv2D_Ins_Ch_Ord>(pairset, dbstrdst));
    }

    // no sync; threads do not access other cells below

    for(uint sfragfct = threadIdx.y; sfragfct < /* maxnsteps */effnsteps; sfragfct += blockDim.y) {
        float bscore = 0.0f;
        if(dbstrndx < b.ndbCstrs)// READ, coalesced for multiple references
            bscore = b.wrkmemaux[b.AuxIndex(qryndx, sfragfct, 0) + tawmvBestScore * b.ndbCstrs + dbstrndx];
        if(scvCache[threadIdx.y][threadIdx.x] < bscore) {
            scvCache[threadIdx.y][threadIdx.x] = bscore;
            ndxCache[threadIdx.y][threadIdx.x] = sfragfct;
        }
        // no sync, every thread works in its own space
    }

    __syncthreads();

    // reduce/unroll for max best score over the fragment factors:
    for(int ydim = (CUS1_TBSP_SCORE_MAX_YDIM>>1); ydim >= 1; ydim >>= 1) {
        if(threadIdx.y < ydim &&
            scvCache[threadIdx.y][threadIdx.x] <
            scvCache[threadIdx.y+ydim][threadIdx.x])
        {
            scvCache[threadIdx.y][threadIdx.x] = scvCache[threadIdx.y+ydim][threadIdx.x];
            ndxCache[threadIdx.y][threadIdx.x] = ndxCache[threadIdx.y+ydim][threadIdx.x];
        }

        __syncthreads();
    }

    // scvCache[0][...] now contains maximum
    uint sfragfct = ndxCache[0][threadIdx.x];
    bool wrtgrand = 0;

    // write scores first
    if(threadIdx.y == 0) {
        ndxCache[1][threadIdx.x] = 0;
        uint mloc0 = ((qryndx * b.maxnsteps + 0) * nTAuxWorkingMemoryVars) * b.ndbCstrs;
        uint mloc = ((qryndx * b.maxnsteps + sfragfct) * nTAuxWorkingMemoryVars) * b.ndbCstrs;
        // update the grand best scores
        if(dbstrndx < b.ndbCstrs) {
            float bscore = scvCache[0][threadIdx.x];
            float grand = 0.0f;
            if(CONDITIONAL)
                grand = b.wrkmemaux[mloc0 + tawmvGrandBest * b.ndbCstrs + dbstrndx];
            ndxCache[1][threadIdx.x] = wrtgrand = (grand < bscore);// reuse cache
            // coalesced WRITE for multiple references
            if(wrtgrand) {
                b.wrkmemaux[mloc0 + tawmvGrandBest * b.ndbCstrs + dbstrndx] = bscore;
                // score calculated for the longer structure:
                float gbest = b.wrkmemaux[mloc + tawmvBest0 * b.ndbCstrs + dbstrndx];
                const float d0Q = GetD0fin(qlenCache[threadIdx.x], qlenCache[threadIdx.x], ctpCache[threadIdx.x]);
                const float d0R = GetD0fin(lenCache[threadIdx.x], lenCache[threadIdx.x], ctpCache[threadIdx.x]);
                // make bscore (should not be used below associated clauses) represent the query score:
                if(lenCache[threadIdx.x] < qlenCache[threadIdx.x]) myhdswap(bscore, gbest);
                // write alignment information in cache:
                adtCache[threadIdx.x][(dp2oadScoreQ-dp2oadScoreQ)] = __fdividef(bscore, qlenCache[threadIdx.x]);
                adtCache[threadIdx.x][(dp2oadScoreR-dp2oadScoreQ)] = __fdividef(gbest, lenCache[threadIdx.x]);
                adtCache[threadIdx.x][(dp2oadD0Q-dp2oadScoreQ)] = d0Q;
                adtCache[threadIdx.x][(dp2oadD0R-dp2oadScoreQ)] = d0R;
                if(WRITEFRAGINFO) {
                    float frgndx = b.wrkmemaux[mloc + tawmvSubFragNdxCurrent * b.ndbCstrs + dbstrndx];
                    float frgpos = b.wrkmemaux[mloc + tawmvSubFragPosCurrent * b.ndbCstrs + dbstrndx];
                    b.wrkmemaux[mloc0 + tawmvSubFragNdx * b.ndbCstrs + dbstrndx] = frgndx;
                    b.wrkmemaux[mloc0 + tawmvSubFragPos * b.ndbCstrs + dbstrndx] = frgpos;
                }
            }
        }
    }

    __syncthreads();

    // NOTE: change indexing so that threadIdx.y refers to a different reference
    sfragfct = ndxCache[0][threadIdx.y];
    wrtgrand = ndxCache[1][threadIdx.y];

    __syncthreads();

    // NOTE: change reference structure indexing: threadIdx.x -> threadIdx.y
    dbstrndx = blockIdx.x * blockDim.x + threadIdx.y;

    // READ iteration-best transformation matrices
    if(threadIdx.x < nTTranformMatrix && dbstrndx < b.ndbCstrs) {
        // uint mloc0 = ((qryndx * maxnsteps + 0) * ndbCstrs + dbstrndx) * nTTranformMatrix + threadIdx.x;
        uint mloc = ((qryndx * b.maxnsteps + sfragfct) * b.ndbCstrs + dbstrndx) * nTTranformMatrix + threadIdx.x;
        float value = 0.0f;
        if(wrtgrand) value = b.wrkmemtmibest[mloc];// READ from gmem
        // save this transformation matrix for tfmmem below
        scvCache[threadIdx.y][threadIdx.x] = value;
    }

    __syncthreads();

    // WRITE the transformation matrix with the currently grand best score
    if(wrtgrand && threadIdx.x < nTTranformMatrix && dbstrndx < b.ndbCstrs) {
        uint tfmloc = (qryndx * b.ndbCstrs + dbstrndx) * nTTranformMatrix + threadIdx.x;
        b.tfmmem[tfmloc] = scvCache[threadIdx.y][threadIdx.x];
    }

    // WRITE the transformation matrix with the currently grand best score
    if(wrtgrand && threadIdx.x < nADT && dbstrndx < b.ndbCstrs) {
        uint mloc = (qryndx * b.ndbCstrs + dbstrndx) * nTDP2OutputAlnData;
        b.alndatamem[mloc + dp2oadScoreQ + threadIdx.x] = adtCache[threadIdx.y][threadIdx.x];
    }
}

// Instantiations:
#define INSTANTIATE_ProductionSaveBestScoresAndTMAmongBests(tpWRITEFRAGINFO,tpCONDITIONAL) \
    template __global__ void ProductionSaveBestScoresAndTMAmongBests<tpWRITEFRAGINFO,tpCONDITIONAL>( \
        const PairsetId pairset, \
        const Buffer b, \
        const uint effnsteps);

INSTANTIATE_ProductionSaveBestScoresAndTMAmongBests(true,false);
INSTANTIATE_ProductionSaveBestScoresAndTMAmongBests(false,true);


// SaveTopNScoresAndTMsAmongBests
__global__
void SaveTopNScoresAndTMsAmongBests(
    const Buffer b)
{
    enum {
        lTOPN = CUS1_TBSP_DPSCORE_TOP_N,
        lXDIM = CUS1_TBSP_SCORE_MAX_XDIM,
        lYDIM = CUS1_TBSP_SCORE_MAX_YDIM
    };

    // index of the structure (blockIdx.x, refn. serial number):
    uint dbstrndx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint qryndx = blockIdx.y;// query serial number
    __shared__ float scvCache[lYDIM][lXDIM+1];
    __shared__ uint ndxCache[lYDIM][lXDIM+1];

    scvCache[threadIdx.x][threadIdx.y] = 0.0f;
    ndxCache[threadIdx.x][threadIdx.y] = 0;

    // no sync; threads do not access other cells below

    for(uint sfragfct = threadIdx.y; sfragfct < b.maxnsteps/* effnsteps */; sfragfct += blockDim.y) {
        float bscore = 0.0f;
        if(dbstrndx < b.ndbCstrs)// READ, coalesced for multiple references
            bscore = b.wrkmemaux[b.AuxIndex(qryndx, sfragfct, 0) + tawmvBestScore * b.ndbCstrs + dbstrndx];
        if(scvCache[threadIdx.x][threadIdx.y] < bscore) {
            scvCache[threadIdx.x][threadIdx.y] = bscore;
            ndxCache[threadIdx.x][threadIdx.y] = sfragfct;
        }
        // no sync, every thread works in its own space
    }

    __syncthreads();

    // sort scores and accompanying indices:
    BatcherSortYDIMparallel<lYDIM,false/* descending */>(
        lYDIM, scvCache[threadIdx.x], ndxCache[threadIdx.x]);
    // no sync: sync'ed in BatcherSortYDIMparallel

    // scvCache[...][0..lTOPN-1]now contain top N scores
    uint sfragfct = ndxCache[threadIdx.x][threadIdx.y];

    // write scores first
    if(threadIdx.y < lTOPN && threadIdx.y < b.maxnsteps) {
        uint mloc = ((qryndx * b.maxnsteps + threadIdx.y) * nTAuxWorkingMemoryVars) * b.ndbCstrs;
        if(dbstrndx < b.ndbCstrs) {
            float bscore = scvCache[threadIdx.x][threadIdx.y];
            int convflag = 0;
            if(threadIdx.y == 0)
                convflag = b.wrkmemaux[mloc + tawmvConverged * b.ndbCstrs + dbstrndx];
            if(0.0f < bscore) convflag = convflag & (~CONVERGED_SCOREDP_bitval);// reset
            else convflag = convflag | CONVERGED_SCOREDP_bitval;// set
            // adjust global/local convergence
            b.wrkmemaux[mloc + tawmvConverged * b.ndbCstrs + dbstrndx] = convflag;
            // coalesced WRITE for multiple references
            if(sfragfct != threadIdx.y)
                b.wrkmemaux[mloc + tawmvBestScore * b.ndbCstrs + dbstrndx] = bscore;
        }
    }

    // NOTE: no sync as long as caches are not overwritten from the last sync: __syncthreads();

    // NOTE: change reference structure indexing: threadIdx.x -> threadIdx.y
    dbstrndx = blockIdx.x * blockDim.x + threadIdx.y;

    constexpr int nmtxs = lXDIM / nTTranformMatrix;
    int ndx = 0;// relative reference index
    for(int i = 1; i < nmtxs; i++)
        if(i * nTTranformMatrix <= threadIdx.x) ndx = i;

    // READ and WRITE iteration-best transformation matrices; rearrange lTOPN best performing mtxs at the first fields
    // (sfragfct indices)
    for(int sx = 0; sx < (int)lTOPN; sx += nmtxs) {
        if(threadIdx.x < nTTranformMatrix * nmtxs &&
           threadIdx.x < nTTranformMatrix * (ndx+1) && dbstrndx < b.ndbCstrs) {
            uint tid = threadIdx.x - nTTranformMatrix * ndx;
            uint sxx = sx + ndx;
            if(sxx < lTOPN && sxx < b.maxnsteps) {
                // NOTE: indexing changed so that threadIdx.y refers to a different reference
                sfragfct = ndxCache[threadIdx.y][sxx];
                float bscore = scvCache[threadIdx.y][sxx];
                if(0.0f < bscore) {
                    uint mlocs = ((qryndx * b.maxnsteps + sfragfct) * b.ndbCstrs + dbstrndx) * nTTranformMatrix + tid;
                    uint mloct = ((qryndx * b.maxnsteps + sxx) * b.ndbCstrs + dbstrndx) * nTTranformMatrix + tid;
                    b.wrkmemtm[mloct] = b.wrkmemtmibest[mlocs];// GMEM READ/WRITE
                }
            }
        }
    }
}


// SortBestDPscoresAndTMsAmongDPswifts
__global__
void SortBestDPscoresAndTMsAmongDPswifts(
    const PairsetId pairset,
    const uint nbranches,
    const Buffer b,
    float* __restrict__ wrkmemtmtarget)
{
    enum {
        lYDIM = CUS1_TBSP_SCORE_MAX_YDIM,
        lXDIM = CUS1_TBSP_SCORE_MAX_XDIM,
        lTOPN = CUS1_TBSP_DPSCORE_TOP_N,
        lREFN = CUS1_TBSP_DPSCORE_TOP_N_REFINEMENT,
        lMAXS = CUS1_TBSP_DPSCORE_TOP_N_MAX_CONFIGS,
        lREFNxMAXS = lREFN * lMAXS
    };
    // index of the structure (blockIdx.x, refn. serial number):
    uint dbstrndx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint qryndx = blockIdx.y;// query serial number
    const uint secndx = blockIdx.z;// score section index
    __shared__ float scvCache[lYDIM][lXDIM+1];
    __shared__ uint ndxCache[lYDIM][lXDIM+1];
    // distances in positions to the beginnings of the reference structures:
    __shared__ uint dbstrdst[lXDIM+1];
    // lengths of references; the last index is for the query
    __shared__ int dbstrlen[lXDIM+1];

    scvCache[threadIdx.x][threadIdx.y] = 0.0f;
    ndxCache[threadIdx.x][threadIdx.y] = 0;

    // coalesced reads of lengths an addresses of multiple reference structures:
    if(dbstrndx < b.ndbCstrs) {
        if(threadIdx.y == 0) dbstrlen[threadIdx.x] = GetDbStrLength(pairset, dbstrndx);
        if(threadIdx.y == 1) dbstrdst[threadIdx.x] = GetDbStrDst(pairset, dbstrndx);
    }

    __syncthreads();

    for(uint sfragfct = secndx * lTOPN + threadIdx.y;
        sfragfct < (secndx + 1) * lTOPN && sfragfct < b.maxnsteps;
        sfragfct += blockDim.y)
    {
        float dpscore = 0.0f;
        int dblen = b.ndbCposs + b.dbxpad;
        gtoff_t yofff = ((gtoff_t)qryndx * b.maxnsteps + sfragfct) * dblen;
        gtoff_t doffs = nTDPDiagScoreSections * nTDPDiagScoreSubsections * yofff;

        int convflag = CONVERGED_SCOREDP_bitval;
        if(dbstrndx < b.ndbCstrs)
            convflag = b.wrkmemaux[b.AuxIndex(qryndx, sfragfct, 0) + tawmvConverged * b.ndbCstrs + dbstrndx];

        if(convflag == 0/* dbstrndx < ndbCstrs */)
            // READ; uncoalesced for multiple references, but rare kernel call and compact thread block packaging
            // counterbalance this inefficiency; NOTE: last score is considered: assumed no banded alignment;
            dpscore = b.tmpdpdiagbuffers[doffs + dbstrdst[threadIdx.x] + dbstrlen[threadIdx.x]-1];

        if(scvCache[threadIdx.x][threadIdx.y] < dpscore) {
            scvCache[threadIdx.x][threadIdx.y] = dpscore;
            ndxCache[threadIdx.x][threadIdx.y] = sfragfct;
        }
        // no sync, every thread works in its own space
    }

    __syncthreads();

    // sort scores and accompanying indices:
    BatcherSortYDIMparallel<lTOPN,false/* descending */>(
        lTOPN, scvCache[threadIdx.x], ndxCache[threadIdx.x]);
    // no sync: sync'ed in BatcherSortYDIMparallel

    // scvCache[...][0..lTOPN-1] now contain s uint sfragfct = ndxCache[threadIdx.x][threadIdx.y];

    // write scores first (NOTE: scores required only for testing):
    if(threadIdx.y < lTOPN && (secndx * lTOPN + threadIdx.y) < b.maxnsteps) {
        uint mloc = ((qryndx * b.maxnsteps + (secndx * lTOPN + threadIdx.y)) * nTAuxWorkingMemoryVars) * b.ndbCstrs;
        if(dbstrndx < b.ndbCstrs) {
            float dpscore = scvCache[threadIdx.x][threadIdx.y];
            // NOTE: convergence flags have to be set/reset again after new sorting.
            int convflag = 0;
            if(threadIdx.y == 0)
                convflag = b.wrkmemaux[mloc + tawmvConverged * b.ndbCstrs + dbstrndx];
            if(0.0f < dpscore) convflag = convflag & (~CONVERGED_SCOREDP_bitval);// reset
            else convflag = convflag | CONVERGED_SCOREDP_bitval;// set
            // adjust global/local convergence
            b.wrkmemaux[mloc + tawmvConverged * b.ndbCstrs + dbstrndx] = convflag;
            // coalesced WRITE for multiple references (for test) wrkmemaux[mloc + tawmvScore * ndbCstrs + dbstrndx] =
            // dpscore; reset score/may not be reinitialized during refinement (bugfix: 231110/v0.13):
            b.wrkmemaux[mloc + tawmvBestScore * b.ndbCstrs + dbstrndx] = 0.0f;
        }
    }

    // NOTE: no sync as long as caches are not overwritten from the last sync: __syncthreads();

    // NOTE: change reference structure indexing: threadIdx.x -> threadIdx.y
    dbstrndx = blockIdx.x * blockDim.x + threadIdx.y;

    constexpr int nmtxs = lXDIM / nTTranformMatrix;
    int ndx = 0;// relative reference index
    for(int i = 1; i < nmtxs; i++)
        if(i * nTTranformMatrix <= threadIdx.x) ndx = i;

    // READ and WRITE iteration-best transformation matrices; rearrange lREFN best performing mtxs at the first fields
    // (sfragfct indices)
    for(int sx = 0; sx < (int)nbranches; sx += nmtxs) {
        if(threadIdx.x < nTTranformMatrix * nmtxs &&
           threadIdx.x < nTTranformMatrix * (ndx+1) && dbstrndx < b.ndbCstrs) {
            uint tid = threadIdx.x - nTTranformMatrix * ndx;
            uint sxx = sx + ndx;
            if(sxx < nbranches && sxx < b.maxnsteps) {
                // NOTE: indexing changed so that threadIdx.y refers to a different reference
                uint sfragfct = ndxCache[threadIdx.y][sxx];
                float dpscore = scvCache[threadIdx.y][sxx];
                if(0.0f < dpscore) {
                    uint mlocs = ((qryndx * b.maxnsteps + sfragfct) * b.ndbCstrs + dbstrndx) * nTTranformMatrix + tid;
                    // NOTE: lREFN for target tms!
                    uint mloct = ((qryndx * lREFNxMAXS + (secndx * nbranches + sxx)) * b.ndbCstrs + dbstrndx) *
                            nTTranformMatrix + tid;
                    wrkmemtmtarget[mloct] = b.wrkmemtm[mlocs];// GMEM READ/WRITE
                }
            }
        }
    }
}
