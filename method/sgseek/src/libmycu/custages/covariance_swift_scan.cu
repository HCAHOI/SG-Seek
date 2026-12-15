// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2023 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

// All kernels in this module designed to process covariance and related data following the identification of matched
// positions

#include "libutil/cnsts.h"
#include "libutil/macros.h"
#include "libgenp/gproc/gproc.h"
#include "libgenp/gdats/PM2DVectorFields.h"

#include "libmycu/cucom/cucommon.h"
#include "libmycu/cucom/warpscan.cuh"
#include "libmycu/cuproc/cuprocconf.h"
#include "libmycu/culayout/cuconstant.cuh"
#include "libmycu/custages/stagecnsts.cuh"
#include "libmycu/custages/covariance.cuh"
#include "libmycu/custages/covariance_plus.cuh"
#include "libmycu/custages/covariance_refn.cuh"
#include "libmycu/custages/covariance_dp_refn.cuh"
#include "covariance_swift_scan.cuh"
#include "libmycu/custgfrg2/linear_scoring2_complete.cuh"

#define COVARIANCE_SWIFT_SCAN_CHECK_CONVERGENCE 1

// The complete warp helper uses the same ordered score/hash recurrence. The caller retains the original kernel when an
// alignment requires several portions.
__global__ void CalcScoresSWFTWarp(
    const PairsetId pairset,
    const Buffer b)
{
    const uint step = blockIdx.z / b.nqystrs;
    const uint q = blockIdx.z % b.nqystrs;
    const uint r = blockIdx.y;
    const uint base = (q * b.maxnsteps * nTAuxWorkingMemoryVars + tawmvConverged) * b.ndbCstrs + r;
    if(((int)b.wrkmemaux[base] & CONVERGED_LOWTMSC_bitval) ||
       b.wrkmemaux[base + step * nTAuxWorkingMemoryVars * b.ndbCstrs]) return;
    const uint aux = ((q * b.maxnsteps + step) * nTAuxWorkingMemoryVars) * b.ndbCstrs + r;
    const int len = b.wrkmemaux[aux + tawmvNAlnPoss * b.ndbCstrs];
    if(len <= 0) return;
    __shared__ float tfm[nTTranformMatrix];
    __shared__ float qcache[CUSF2_TBSP_INDEX_SCORE_QNX_CACHE_SIZE];
    __shared__ float scores[CUSF2_TBSP_INDEX_SCORE_QNX_CACHE_SIZE];
    if(threadIdx.x < nTTranformMatrix)
        tfm[threadIdx.x] = b.wrkmemtm[((q * b.maxnsteps + step) * b.ndbCstrs + r) * nTTranformMatrix + threadIdx.x];
    __syncwarp();
    const float score = CalcScoresUnrl_SWFTscanProgressive_Complete<CUSF2_TBSP_INDEX_SCORE_QNX_CACHE_SIZE>(q, b, step,
        GetDbStrDst(pairset, r), len, len, 0, 0,
        GetD02(GetQueryLength(pairset, PQ(pairset, q, r)), GetDbStrLength(pairset, r)), tfm, qcache, scores);
    if(threadIdx.x == 0) atomicAdd(&b.wrkmemaux[aux + tawmvScore * b.ndbCstrs], score);
}

// CopyCCDataToWrkMem2_SWFTscan
template<int READNPOS>
__global__
void CopyCCDataToWrkMem2_SWFTscan(
    const Buffer b)
{
    enum{ndxproc = twmvEndOfCCDataExt};// index of processing flag in cache
    // cache for cross-covariance matrices and related data: bank conflicts resolved as long as innermost dim is odd
    __shared__ float ccmCache[CUS1_TBINITSP_CCMCOPY_N][twmvEndOfCCDataExt+1];
    // index of the first structure to start with (blockIdx.x, refn. serial number):
    int dbstrndx = blockIdx.x * CUS1_TBINITSP_CCMCOPY_N;
    int qryndx = blockIdx.y;// query index in the portion
    int sfragfct = blockIdx.z;// fragment factor
    int absndx = dbstrndx + threadIdx.x;
    // int nalnposs = 0;

    if(absndx < b.ndbCstrs && (threadIdx.y == tawmvNAlnPoss
#if (COVARIANCE_SWIFT_SCAN_CHECK_CONVERGENCE == 1)
        || threadIdx.y == tawmvConverged
#endif
        ))
    {
        ccmCache[threadIdx.x][threadIdx.y] =
            b.wrkmemaux[b.AuxIndex(qryndx, sfragfct, threadIdx.y) + absndx/* dbstrndx */];
        if(threadIdx.y == tawmvConverged) {
            float convflag = ccmCache[threadIdx.x][threadIdx.y];
            if(sfragfct != 0 ) convflag = b.wrkmemaux[b.AuxIndex(qryndx, 0, threadIdx.y) + absndx];
            ccmCache[threadIdx.x][threadIdx.y] = // any convergence applies locally
                (((int)(convflag)) & (CONVERGED_LOWTMSC_bitval)) ||
                (ccmCache[threadIdx.x][threadIdx.y]);
        }
    }

    __syncthreads();

    // write to smem #alignment positions
    if(absndx < b.ndbCstrs && threadIdx.y == 0)
    {
        ccmCache[threadIdx.x][ndxproc] = ccmCache[threadIdx.x][tawmvNAlnPoss];
        // any type of convergence applies
        if(ccmCache[threadIdx.x][tawmvConverged]) {
            // assign 0 #aligned positions so that no memory and computing operations are executed
            ccmCache[threadIdx.x][twmvNalnposs] = 0.0f;
            ccmCache[threadIdx.x][ndxproc] = 0.0f;
        }
    }

    __syncthreads();

    // cache data: iterative coalesced read
    for(int reldbndx = threadIdx.y; reldbndx < CUS1_TBINITSP_CCMCOPY_N; reldbndx += blockDim.y) {
        int absndxloc = dbstrndx + reldbndx;
        if(absndxloc < b.ndbCstrs &&
           threadIdx.x < twmvEndOfCCDataExt &&
           ccmCache[reldbndx][ndxproc])
        {
            // read only if not converged and not out of bounds
            uint mloc = ((qryndx * b.maxnsteps + sfragfct) * b.ndbCstrs + absndxloc) * nTWorkingMemoryVars;
            ccmCache[reldbndx][threadIdx.x] = b.wrkmem[mloc + threadIdx.x];
            if(READNPOS==READNPOS_READ &&
               threadIdx.x == twmvNalnposs &&
               ccmCache[reldbndx][twmvNalnposs] == ccmCache[reldbndx][ndxproc]) {
                // NOTE: if nalnposs equals maximum possible for given qrypos and rfnpos, assign it to 0 so that the
                // Kabsch algorithm is not applied to this particular query-reference pair:
                ccmCache[reldbndx][twmvNalnposs] = 0.0f;
                ccmCache[reldbndx][ndxproc] = 0.0f;
            }
        }
    }

    __syncthreads();

    // write data to gmem; coalesced write; first write nalnposs
    if(absndx < b.ndbCstrs && threadIdx.y == twmvNalnposs) {
        uint mloc = ((qryndx * b.maxnsteps + sfragfct) * nTWorkingMemoryVars + threadIdx.y) * b.ndbCstrs;
        b.wrkmem2[mloc + absndx] = ccmCache[threadIdx.x][threadIdx.y];
    }

    if(absndx < b.ndbCstrs && threadIdx.y < twmvEndOfCCData &&
       ccmCache[threadIdx.x][ndxproc]) {
        // write only if nalnposs >0;
        uint mloc = ((qryndx * b.maxnsteps + sfragfct) * nTWorkingMemoryVars + threadIdx.y) * b.ndbCstrs;
        b.wrkmem2[mloc + absndx] = ccmCache[threadIdx.x][threadIdx.y];
    }
}

// Instantiations:
#define INSTANTIATE_CopyCCDataToWrkMem2_SWFTscan(tpREADNPOS) \
    template __global__ void CopyCCDataToWrkMem2_SWFTscan<tpREADNPOS>( \
        const Buffer b);

INSTANTIATE_CopyCCDataToWrkMem2_SWFTscan(READNPOS_NOREAD);
INSTANTIATE_CopyCCDataToWrkMem2_SWFTscan(READNPOS_READ);

// CalcCCMatrices64_SWFTscan
__global__
void CalcCCMatrices64_SWFTscan(
    const PairsetId pairset,
    const Buffer b)
{
    // blockIdx.x is the block index of positions for query-reference pair
    enum{neffds = twmvEndOfCCDataExt, smidim = neffds + 1};
    __shared__ float ccmCache[smidim * CUS1_TBINITSP_CCMCALC_XDIM];
    // relative position index:
    const uint ndx0 = blockIdx.x * blockDim.x * CUS1_TBINITSP_CCMCALC_XFCT;
    const uint ndx = ndx0 + threadIdx.x;
    const uint sfragfct = blockIdx.z / b.nqystrs;// fragment factor
    const uint qryndx = blockIdx.z - sfragfct * b.nqystrs;// query serial number
    const uint dbstrndx = blockIdx.y;
    int qrylen, dbstrlen;// query and reference length
    // distances in positions to the beginnings of the query and reference structures:
    uint /* qrydst, */dbstrdst;
    const int qrypos = 0, rfnpos = 0;


#if (COVARIANCE_SWIFT_SCAN_CHECK_CONVERGENCE == 1)
    if(threadIdx.x == 0) {
        // NOTE: reuse ccmCache to read convergence flag at both 0 and sfragfct:
        ccmCache[6] = b.wrkmemaux[b.AuxIndex(qryndx, 0, tawmvConverged) + dbstrndx];
    }
    if(threadIdx.x == 32) {// next warp
        ccmCache[7] = b.wrkmemaux[b.AuxIndex(qryndx, sfragfct, tawmvConverged) + dbstrndx];
    }

    __syncthreads();

    if((((int)(ccmCache[6])) & (CONVERGED_LOWTMSC_bitval)) || ccmCache[7])
        // (NOTE:any type of convergence applies locally); all threads in the block exit;
        return;

    // NOTE: no sync as long as ccmCache cells for convergence not overwritten;
#endif


    // reuse ccmCache
    if(threadIdx.x == 0) {
        ((int*)ccmCache)[1] = GetDbStrDst(pairset, dbstrndx);
        // ((int*)ccmCache)[3] = GetQueryDst(qryndx);
    }
    if(threadIdx.x == tawmvNAlnPoss + 32) {
        // NOTE: reuse ccmCache to read #matched positions (tawmvNAlnPoss) written at sfragfct; NOTE: use different
        // warp; structure-specific-formatted data;
        ccmCache[threadIdx.x] = b.wrkmemaux[b.AuxIndex(qryndx, sfragfct, 0) + (threadIdx.x-32) * b.ndbCstrs + dbstrndx];
    }

    __syncthreads();


    dbstrdst = ((int*)ccmCache)[1];
    // qrydst = ((int*)ccmCache)[3];
    qrylen = dbstrlen = ccmCache[tawmvNAlnPoss+32];

    __syncthreads();


    if(qrylen <= qrypos + ndx0 || dbstrlen <= rfnpos + ndx0)
        // all threads in the block exit if thread 0 is out of bounds
        return;


    // qrylen == dbstrlen; reuse qrylen for original alignment length;

    // initialize cache: (initialization in parts is more efficient wrt #registers)
    InitCCMCacheExtended<smidim,0,neffds>(ccmCache);


    const int dblen = b.ndbCposs/* + dbxpad */;
    // offset to the beginning of the data along the y axis wrt query qryndx and maxnsteps:
    const gtoff_t yofff = ((gtoff_t)qryndx * b.maxnsteps + sfragfct) * dblen * nTDPAlignedPoss;

    #pragma unroll
    for(int i = 0; i < CUS1_TBINITSP_CCMCALC_XFCT; i++) {
        // manually unroll along data blocks by a factor of CUS1_TBINITSP_CCMCALC_XFCT
        if(!(/* qrypos + ndx + i * blockDim.x < qrylen && */
             rfnpos + ndx + i * blockDim.x < dbstrlen))
            break;
        // starting position in tmpdpalnpossbuffer for a pair: NOTE: qrypos == rfnpos as well as lengths;
        gtoff_t pos = yofff + dbstrdst + (rfnpos + ndx + i * blockDim.x);
        UpdateCCMOneAlnPos_SWFTRefined<smidim>(// no sync;
            pos, dblen,
            b.tmpdpalnpossbuffer,
            ccmCache
        );
    }

    // sync now:
    __syncthreads();

    // unroll by a factor 2
    if(threadIdx.x < (CUS1_TBINITSP_CCMCALC_XDIM>>1)) {
        #pragma unroll
        for(int i = 0; i < neffds; i++)
            ccmCache[threadIdx.x * smidim + i] +=
                ccmCache[(threadIdx.x + (CUS1_TBINITSP_CCMCALC_XDIM>>1)) * smidim + i];
    }

    __syncthreads();

    // unroll warp
    if(threadIdx.x < 32) {
        #pragma unroll
        for(int i = 0; i < neffds; i++) {
            float sum = ccmCache[threadIdx.x * smidim + i];
            sum = mywarpreducesum(sum);
            // write to the first data field of SMEM
            if(threadIdx.x == 0) ccmCache[i] = sum;
        }
    }

    // in case of twmvEndOfCCData gets larger than warpSize
    __syncthreads();

    uint mloc = ((qryndx * b.maxnsteps + sfragfct) * b.ndbCstrs + dbstrndx) * nTWorkingMemoryVars;

    // add the result and write to global memory
    if(threadIdx.x < neffds)
        atomicAdd(&b.wrkmem[mloc + threadIdx.x], ccmCache[threadIdx.x]);
}

// CalcScoresUnrl_SWFTscanProgressive
template<int SAVEPOS, int CHCKALNLEN>
__global__
void CalcScoresUnrl_SWFTscanProgressive(
    const PairsetId pairset,
    const Buffer b)
{
    // blockIdx.x is the block index of positions for query-reference pair
    enum{   pad = 1,// padding
            xfct = CUS1_TBSP_SCORE_XFCT,// unrolling factor in the x dimension
            xdim = CUS1_TBSP_SCORE_XDIM,// x-dimension of the thread block
            szqnxch = CUSF2_TBSP_INDEX_SCORE_QNX_CACHE_SIZE,// cache size
            nwrpsdim = (xdim>>llog2warpsize),// XDIM/warpsize(2^5)
    };
    __shared__ float tmpSMbuf[nwrpsdim];
    // cache for query positions:
    __shared__ float qnxCache[pad + szqnxch];
    // cache for maximum scores over all query positions:
    __shared__ float maxCache[pad + szqnxch];
    // working cache for query positions:
    __shared__ float qnxWrkch[pad + xdim];
    // cache for scores and transformation matrix:
    __shared__ float scvCache[pad + xdim + nTTranformMatrix];
    // pointer to transformation matrix;
    float* tfmCache = scvCache + pad + xdim;
    // relative position index:
    const uint ndx0 = blockIdx.x * blockDim.x * xfct;
    const uint ndx = ndx0 + threadIdx.x;
    const uint sfragfct = blockIdx.z / b.nqystrs;// fragment factor
    const uint qryndx = blockIdx.z - sfragfct * b.nqystrs;// query serial number
    const uint dbstrndx = blockIdx.y;
    int qrylenorg, dbstrlenorg;// original query and reference lengths
    int qrylen, dbstrlen;// pseudo query and reference length, #matched positions
    // distances in positions to the beginnings of the query and reference structures:
    uint /* qrydst, */dbstrdst;
    enum{qrypos = 0, rfnpos = 0};


#if (COVARIANCE_SWIFT_SCAN_CHECK_CONVERGENCE == 1)
    if(threadIdx.x == 0) {
        // NOTE: reuse scvCache to read convergence flag at both 0 and sfragfct:
        scvCache[6] = b.wrkmemaux[b.AuxIndex(qryndx, 0, tawmvConverged) + dbstrndx];
    }
    if(threadIdx.x == 32) {// next warp
        scvCache[7] = b.wrkmemaux[b.AuxIndex(qryndx, sfragfct, tawmvConverged) + dbstrndx];
    }

    __syncthreads();

    if((((int)(scvCache[6])) & (CONVERGED_LOWTMSC_bitval)) || scvCache[7])
        // (NOTE:any type of convergence applies locally); all threads in the block exit;
        return;

    // NOTE: no sync as long as scvCache cells for convergence not overwritten;
#endif


    // reuse ccmCache
    if(threadIdx.x == 0) {
        ((int*)scvCache)[0] = GetDbStrLength(pairset, dbstrndx);
        ((int*)scvCache)[1] = GetDbStrDst(pairset, dbstrndx);
    }

    if(threadIdx.x == xdim - 1) {
        ((int*)scvCache)[2] = GetQueryLength(pairset, PQ(pairset, qryndx, dbstrndx));
        // ((int*)scvCache)[3] = qrydst = GetQueryDst(qryndx);
    }

    if(threadIdx.x == tawmvNAlnPoss + 32) {
        // NOTE: reuse ccmCache to read #matched positions (tawmvNAlnPoss) written at sfragfct; NOTE: use different
        // warp; structure-specific-formatted data;
        scvCache[threadIdx.x] = b.wrkmemaux[b.AuxIndex(qryndx, sfragfct, 0) + (threadIdx.x-32) * b.ndbCstrs + dbstrndx];
    }

    __syncthreads();

    // NOTE: no bank conflict when two threads from the same warp access the same address; blockDim.x includes several
    // warps
    dbstrlenorg = ((int*)scvCache)[0]; dbstrdst = ((int*)scvCache)[1];
    qrylenorg = ((int*)scvCache)[2]; // qrydst = ((int*)scvCache)[3];
    qrylen = dbstrlen = scvCache[tawmvNAlnPoss+32];

    __syncthreads();


    if(qrylen <= qrypos + ndx0 || dbstrlen <= rfnpos + ndx0)
        // all threads in the block exit if thread 0 is out of bounds
        return;


    if(CHCKALNLEN == CHCKALNLEN_CHECK) {
        if(threadIdx.x == 0) {
            // NOTE: reuse scvCache[0] for twmvNalnposs
            uint mloc = ((qryndx * b.maxnsteps + sfragfct) * b.ndbCstrs + dbstrndx) * nTWorkingMemoryVars;
            scvCache[0] = b.wrkmem[mloc + twmvNalnposs];
        }

        __syncthreads();

        int nalnposs = scvCache[0];
        if(nalnposs == dbstrlen)
            // dbstrlen is #originally aligned positions; score has been calculated before; all threads in the block
            // exit;
            return;
        // no sync as scvCache[0(pad-1)] is not used below
    }


    // threshold calculated for the original lengths
    float d02 = GetD02(qrylenorg, dbstrlenorg);

    // read transformation matrix for query-reference pair
    if(threadIdx.x < nTTranformMatrix) {
        uint mloc = ((qryndx * b.maxnsteps + sfragfct) * b.ndbCstrs + dbstrndx) * nTTranformMatrix;
        tfmCache[threadIdx.x] = b.wrkmemtm[mloc + threadIdx.x];
    }

    // initialize cache:
    for(int i = threadIdx.x; i < szqnxch; i += xdim) {
        qnxCache[pad+i] = -1.0f;
        maxCache[pad+i] = 0.0f;
    }


    __syncthreads();


    const int dblen = b.ndbCposs/* + dbxpad */;
    // offset to the beginning of the data along the y axis wrt query qryndx and maxnsteps:
    const gtoff_t yofff = ((gtoff_t)qryndx * b.maxnsteps + sfragfct) * dblen * nTDPAlignedPoss;

    for(int i = 0; i < xfct; i++) {
        // manually unroll along data blocks by a factor of xfct; x2 to account for scores and query positions:
        gtoff_t mloc = ((gtoff_t)qryndx * b.maxnsteps + sfragfct) * b.ndbCposs * 2;
        int pos0 = ndx + i * blockDim.x;// position index starting from 0
        int pos00 = ndx0 + i * blockDim.x;// thread-0 position index
        // starting position in tmpdpalnpossbuffer for a pair: NOTE: qrypos == rfnpos as well as qrylen == dbstrlen here
        gtoff_t dppos = yofff + dbstrdst + (rfnpos + pos0);

        if(dbstrlen <= rfnpos + pos00) break;

        if(rfnpos + pos0 < dbstrlen) {
            CacheAlnPosScore_SWFTProgressive<SAVEPOS>(d02, dppos, dblen, mloc + dbstrdst + pos0, b, tfmCache,
                scvCache + pad, qnxWrkch + pad);
        }

        __syncthreads();

        // process xdim reference positions to pregressively find max score
        for(int p = 0; p < xdim && rfnpos + pos00 + p < dbstrlen; p++) {
            float sco = scvCache[pad+p];
            float qnx = qnxWrkch[pad+p];

            if(sco <= 0.0f || qnx < 0.0f) continue;

            // find max score up to position qnx:
            float max =
                FindMax_SWFTProgressive<pad,xdim,szqnxch,nwrpsdim,false/* uncnd */>(
                    qnx, qnxCache, maxCache, tmpSMbuf);

            // save max score to cache:
            if(threadIdx.x == 0) {
                // extremely simple hash function for the cache index:
                int c = (int)(qnx) & (szqnxch-1);
                float stqnx = qnxCache[pad+c];// stored query position
                float stsco = maxCache[pad+c];// stored score
                float newsco = max + sco;// new score
                bool half2nd = (rfnpos + pos00 + p > (dbstrlen>>1));
                // heuristics: under hash collision, update position and score wrt to which reference half is under
                // process:
                if(stqnx < 0.0f ||
                  (stqnx == qnx && stsco < newsco) ||
                  ((half2nd && stqnx < qnx) || (!half2nd && qnx < stqnx))) {
                    qnxCache[pad+c] = qnx;
                    maxCache[pad+c] = newsco;
                }
            }

            __syncthreads();
        }// for(;pos00 + p < dbstrlen;)

        // NOTE: sync required as all qnx's in the last loop may be negative!
        __syncthreads();
    }

    // find max score over all query positions:
    float max =
        FindMax_SWFTProgressive<pad,xdim,szqnxch,nwrpsdim,true/* uncnd */>(
            0.0f, qnxCache, maxCache, tmpSMbuf);

    // add the score and write to global memory; NOTE: heuristics: scores are calculated for data blocks of NOTE: size
    // xdim*xfct independently;
    if(threadIdx.x == 0) {
        // structure-specific-formatted data;
        atomicAdd(&b.wrkmemaux[b.AuxIndex(qryndx, sfragfct, tawmvScore) + dbstrndx], max);
    }
}

// Instantiations
#define INSTANTIATE_CalcScoresUnrl_SWFTscanProgressive(tpSAVEPOS,tpCHCKALNLEN) \
    template __global__ void CalcScoresUnrl_SWFTscanProgressive<tpSAVEPOS,tpCHCKALNLEN>( \
        const PairsetId pairset, \
        const Buffer b);

INSTANTIATE_CalcScoresUnrl_SWFTscanProgressive(SAVEPOS_SAVE,CHCKALNLEN_NOCHECK);
INSTANTIATE_CalcScoresUnrl_SWFTscanProgressive(SAVEPOS_SAVE,CHCKALNLEN_CHECK);
INSTANTIATE_CalcScoresUnrl_SWFTscanProgressive(SAVEPOS_NOSAVE,CHCKALNLEN_CHECK);
INSTANTIATE_CalcScoresUnrl_SWFTscanProgressive(SAVEPOS_NOSAVE,CHCKALNLEN_NOCHECK);
