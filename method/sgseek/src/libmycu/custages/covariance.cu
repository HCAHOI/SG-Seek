// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2023 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#include "libutil/cnsts.h"
#include "libutil/macros.h"
#include "libutil/CLOptions.h"
#include "libgenp/gproc/gproc.h"
#include "libgenp/gdats/PM2DVectorFields.h"

#include "libmycu/cucom/cucommon.h"
#include "libmycu/cucom/warpscan.cuh"
#include "libmycu/cuproc/cuprocconf.h"
#include "libmycu/culayout/cuconstant.cuh"
#include "libmycu/custages/fields.cuh"
#include "covariance.cuh"


// InitCCData
template<int CHCKCONV>
__global__ void InitCCData(
    const Buffer b)
{
    // index of the first structure to start with (blockIdx.x, refn. serial number):
    uint dbstrndx = blockIdx.x * CUS1_TBINITSP_CCDINIT_XFCT;
    uint qryndx = blockIdx.y;// query serial number
    uint sfragfct = blockIdx.z;// fragment factor
    uint ndx = 0;// relative reference index < CUS1_TBINITSP_CCDINIT_XFCT
    __shared__ float cnvCache[CUS1_TBINITSP_CCDINIT_XFCT];

    if(CHCKCONV == CHCKCONV_CHECK) {
        // any type of convergence implies ignoring the function of this method
        if(threadIdx.x < CUS1_TBINITSP_CCDINIT_XFCT) cnvCache[threadIdx.x] = 1.0f;

        if(threadIdx.x < CUS1_TBINITSP_CCDINIT_XFCT && dbstrndx + threadIdx.x < b.ndbCstrs) {
            cnvCache[threadIdx.x] =
                b.wrkmemaux[b.AuxIndex(qryndx, sfragfct, 0) + tawmvConverged * b.ndbCstrs + dbstrndx + threadIdx.x];
        }

        __syncthreads();
    }

    // TODO: do not initialize for sfragfct implying the out-of-bounds condition;

    #pragma unroll
    for(int i = 1; i < CUS1_TBINITSP_CCDINIT_XFCT; i++)
        if(i * twmvEndOfCCDataExt <= threadIdx.x) ndx = i;

    if(threadIdx.x < twmvEndOfCCDataExt * (ndx+1) &&
      ((CHCKCONV == CHCKCONV_CHECK)? cnvCache[ndx] == 0.0f: dbstrndx + ndx < b.ndbCstrs)) {
        uint mloc = ((qryndx * b.maxnsteps + sfragfct) * b.ndbCstrs + dbstrndx + ndx) * nTWorkingMemoryVars;
        b.wrkmem[mloc + threadIdx.x - twmvEndOfCCDataExt * ndx] = 0.0f;
    }
}

// Instantiations
#define INSTANTIATE_InitCCData(tpCHCKCONV) \
    template __global__ void InitCCData<tpCHCKCONV>( \
        const Buffer b);

INSTANTIATE_InitCCData(CHCKCONV_NOCHECK);
INSTANTIATE_InitCCData(CHCKCONV_CHECK);

// CalcCCMatrices64LocallyAligned64
__global__
void CalcCCMatrices64LocallyAligned64(
    const PairsetId pairset,
    int startapproachstruct,
    const float trigger,
    const Buffer b,
    int qryfragfct,
    int rfnfragfct,
    const char* __restrict__ dpscoremtx)
{
    enum {
        bmQRYNDX, bmRFNNDX, bmTotal,
        NSCORESCHECK = 4,
        log2NSCORESCHECK = 2,
        SMIDIM = twmvEndOfCCDataExt,
        lXDIM = CUS1_TBINITSP_CCMCALC_XDIM
    };
    // blockIdx.x is the block index of positions for query-reference pair; blockIdx.y is the reference serial number;
    // blockIdx.z is the query serial number TIMES fragment factor;
    const uint dbstrndx = blockIdx.x;
    const uint sfragfct = blockIdx.y;// fragment factor
    const uint qryndx = blockIdx.z;// query serial number
    // cache for match positions:
    __shared__ int posCache[bmTotal][lXDIM+1];
    // cache for the cross-covarinace matrix and related data: no bank conflicts as long as twmvEndOfCCData is odd
    __shared__ float ccmCache[SMIDIM * lXDIM];
    int qrylen, dbstrlen;// query and reference length
    // distances in positions to the beginnings of the query and reference structures:
    uint qrydst, dbstrdst;
    int qrytype = gtmtProtein;


    // if(threadIdx.x == 0) { //NOTE
    if(threadIdx.x == 32) {// next warp
        ccmCache[7] = b.wrkmemaux[b.AuxIndex(qryndx, sfragfct, tawmvConverged) + dbstrndx];
    }

    __syncthreads();

    if(/* (((int)(ccmCache[6])) & (CONVERGED_LOWTMSC_bitval)) || */ccmCache[7])
        // (NOTE:any type of convergence applies locally); all threads in the block exit;
        return;

    // NOTE: no sync as long as ccmCache cells for convergence not overwritten;


    // reuse ccmCache
    if(threadIdx.x == 0) {
        ((int*)ccmCache)[0] = GetDbStrLength(pairset, dbstrndx);
        ((int*)ccmCache)[1] = GetDbStrDst(pairset, dbstrndx);
    }

    if((lXDIM <= lWarpsize && threadIdx.x == 1) ||
       (lXDIM  > lWarpsize && threadIdx.x == lWarpsize))
    {
        ((int*)ccmCache)[2] = GetQueryLength(pairset, PQ(pairset, qryndx, dbstrndx));
        ((int*)ccmCache)[3] = qrydst = GetQueryDst(pairset, PQ(pairset, qryndx, dbstrndx));
        ((int*)ccmCache)[4] = GetQueryStrField<INTYPE,pmv2D_Ins_Ch_Ord>(pairset, qrydst);
    }

    __syncthreads();

    // NOTE: no bank conflict when two threads from the same warp access the same address; blockDim.x includes only
    // several warps
    dbstrlen = ((int*)ccmCache)[0]; dbstrdst = ((int*)ccmCache)[1];
    qrylen = ((int*)ccmCache)[2]; qrydst = ((int*)ccmCache)[3];
    // NOTE: qrytype implies the same type for reference upon type compatibility verification (default)!
    qrytype = GetMoleculeType(((int*)ccmCache)[4]);

    __syncthreads();


    // 1. get positions
    int qrypos, rfnpos;

    GetQryRfnPos_frg2(
        qrypos, rfnpos, qrylen, dbstrlen, sfragfct, qryfragfct, rfnfragfct, 0/* fragndx; unused */,
        startapproachstruct
    );

    if(qrypos < 0 || qrylen <= qrypos || rfnpos < 0 || dbstrlen <= rfnpos)
        // all threads in the block exit if thread 0 is out of bounds
        return;

    int fraglen = GetNAlnPoss_frg(
            qrylen, dbstrlen, qrypos, rfnpos, qryfragfct, rfnfragfct, 0/* fragndx; use smaller */);

    // if fragment is out of bounds (tfm not calculated): all threads in the block exit
    if(qrylen < qrypos + fraglen || dbstrlen < rfnpos + fraglen) return;

    // NOTE: dynamically adjusted alignment frame size for nucleic acids:
    if(qrytype == gtmtNA && startapproachstruct) startapproachstruct = START_RULE_NA;

    fraglen = GetNAlnPoss_frg(
        qrylen, dbstrlen,
        qrypos/* unused */, rfnpos/* unused */,
        qryfragfct/* unused */, rfnfragfct/* unused */, 0/* fragndx; unused */,
        startapproachstruct);

    if(qrylen < qrypos + fraglen && dbstrlen < rfnpos + fraglen)
        fraglen = myhdmax(qrylen - qrypos, dbstrlen - rfnpos);

    fraglen >>= log2NSCORESCHECK;// divide into NSCORESCHECK equal-length fragments


    // 2. get max over 4 (NSCORESCHECK) evenly located local scores
    const int dblen = b.ndbCposs + b.dbxpad;
    // {{previous smem version: if(threadIdx.x < NSCORESCHECK) { //TODO: add sync before reading as below!
    int y, x; float vr;
    if(threadIdx.x < NSCORESCHECK) {
        y = myhdmin(qrylen - 1, qrypos + (int)(threadIdx.x + 1) * fraglen);
        x = myhdmin(dbstrlen - 1, rfnpos + (int)(threadIdx.x + 1) * fraglen);
        gtoff_t rpos = (BtckRow(pairset, qrydst) + y/* qrypos */) * dblen + dbstrdst + x/* rfnpos */;
        vr = (float)(unsigned char)(dpscoremtx[rpos] & 0xfc);// two least significant bits for backtracking!
    }
    for(int c = (NSCORESCHECK>>1); c >= 1; c >>= 1) {
        float vref = __shfl_down_sync(0xffffffff, vr, c);
        int yref = __shfl_down_sync(0xffffffff, y, c);
        int xref = __shfl_down_sync(0xffffffff, x, c);
        if(vr < vref) { vr = vref; y = yref; x = xref; }
    }
    // NOTE: y,x needed by thread 0 only!


    // initialize cache; not read until the next sync;
    if(threadIdx.x == 0 && threadIdx.y == 0) {
        posCache[bmQRYNDX][lXDIM] = 0;
        posCache[bmRFNNDX][lXDIM] = dpbtckSTOP;
    }
    for(int i = 0; i < SMIDIM; i++)
        ccmCache[threadIdx.x * SMIDIM + i] = 0.0f;

    // 3. backtrace over local alignment
    int alnlen = 0;
    char btck = dpbtckDIAG;
    while(btck != dpbtckSTOP) {
        int ndx = 0;
        if(threadIdx.x == 0 && threadIdx.y == 0) {
            // thread 0 records matched positions
            for(; ndx < lXDIM;) {
                if(y < qrypos/* 0 */ || x < rfnpos/* 0 */) {
                    btck = dpbtckSTOP;
                    break;
                }
                gtoff_t rpos = (BtckRow(pairset, qrydst) + y) * dblen + dbstrdst + x;
                btck = dpscoremtx[rpos] & 0x3;// READ
                if(btck == dpbtckSTOP) break;
                if(btck == dpbtckUP) { y--; continue; }
                else if(btck == dpbtckLEFT) { x--; continue; }
                // (btck == dpbtckDIAG)
                posCache[bmQRYNDX][ndx] = y;
                posCache[bmRFNNDX][ndx] = x;
                x--; y--; ndx++;
            }
            // save ndx and btck values in cache:
            posCache[bmQRYNDX][lXDIM] = ndx;
            posCache[bmRFNNDX][lXDIM] = btck;
        }

        __syncthreads();

        ndx = posCache[bmQRYNDX][lXDIM];
        btck = posCache[bmRFNNDX][lXDIM];

        // process matched positions
        if(threadIdx.x < ndx) {
            int ypos = qrydst + posCache[bmQRYNDX][threadIdx.x];
            int xpos = dbstrdst + posCache[bmRFNNDX][threadIdx.x];
            UpdateCCMOneAlnPos<SMIDIM,1/* UPDATENPOS */>(pairset, ypos, xpos, ccmCache);
        }
        __syncthreads();
        // #aligned positions have increased by ndx
        alnlen += ndx;
    }


    if(alnlen < 1 || (trigger && alnlen < myhdmin(16, fraglen))) {
        uint mloc = ((qryndx * b.maxnsteps + sfragfct) * nTAuxWorkingMemoryVars + tawmvConverged) * b.ndbCstrs;
        if(threadIdx.x == 0) {
            int wmaflag0 = sfragfct? 0: (int)(b.wrkmemaux[mloc + dbstrndx]);
            b.wrkmemaux[mloc + dbstrndx] = (wmaflag0 | CONVERGED_SCOREDP_bitval);
        }
        return;// all exit
    }


    // 4. final reduction NOTE: synced above; unroll by a factor of 2
    if(threadIdx.x < (lXDIM>>1)) {
        for(int i = 0; i < SMIDIM; i++)
            ccmCache[threadIdx.x * SMIDIM + i] +=
                ccmCache[(threadIdx.x + (lXDIM>>1)) * SMIDIM + i];
    }

    __syncthreads();

    // unroll warp
    if(threadIdx.x < lWarpsize) {
        for(int i = 0; i < SMIDIM; i++) {
            float sum = ccmCache[threadIdx.x * SMIDIM + i];
            sum = mywarpreducesum(sum);
            // write to the first data field of SMEM
            if(threadIdx.x == 0) ccmCache[i] = sum;
        }
    }

    // in case of twmvEndOfCCData gets larger than warpSize
    __syncthreads();

    // write the result to global memory
    if(threadIdx.x < SMIDIM) {
        uint mloc = ((qryndx * b.maxnsteps + sfragfct) * b.ndbCstrs + dbstrndx) * nTWorkingMemoryVars;
        b.wrkmem[mloc + threadIdx.x] = ccmCache[threadIdx.x];
    }
}


// CopyCCDataToWrkMem2
template<
    int CHCKCONV,
    int READNPOS,
    typename FQryRfnPosGetter,
    typename FPosInvalidator,
    typename FAlnLengthGetter>
__device__ __forceinline__
void CopyCCDataToWrkMem2Helper(
    const PairsetId pairset,
    FQryRfnPosGetter fPosGetter,
    FPosInvalidator fInvalidator,
    FAlnLengthGetter fAlnLenGetter,
    const uint sfragfct,
    const uint qryndx,
    const Buffer& b,
    int arg1,
    int arg2,
    int arg3,
    const int startapproachstruct = 0)
{
    // cache for cross-covarinace matrices and related data: bank conflicts resolved as long as innermost dim is odd
    __shared__ float ccmCache[CUS1_TBINITSP_CCMCOPY_N][twmvEndOfCCDataExt+1];
    // index of the first structure to start with (blockIdx.x, refn. serial number):
    int dbstrndx = blockIdx.x * CUS1_TBINITSP_CCMCOPY_N;
    int qrylen, dbstrlen;// query and reference length
    int absndx = dbstrndx + threadIdx.x;
    int nalnposs = 0;


    if(CHCKCONV == CHCKCONV_CHECK) {
        if(absndx < b.ndbCstrs && threadIdx.y == tawmvConverged)
        {
            uint mloc0 = ((qryndx * b.maxnsteps + 0) * nTAuxWorkingMemoryVars + threadIdx.y) * b.ndbCstrs;
            uint mloc = ((qryndx * b.maxnsteps + sfragfct) * nTAuxWorkingMemoryVars + threadIdx.y) * b.ndbCstrs;
            ccmCache[threadIdx.x][threadIdx.y] = b.wrkmemaux[mloc0 + absndx/* dbstrndx */];
            float convflag = ccmCache[threadIdx.x][threadIdx.y];
            if(sfragfct != 0 ) convflag = b.wrkmemaux[mloc + absndx];
            ccmCache[threadIdx.x][threadIdx.y] = // any convergence applies locally
                (((int)(ccmCache[threadIdx.x][threadIdx.y])) & (CONVERGED_LOWTMSC_bitval)) ||
                (convflag);
        }
    }

    if(absndx < b.ndbCstrs && threadIdx.x == 0 && threadIdx.y == 0)
        // reuse cache
        ccmCache[0][0] = GetQueryLength(pairset, qryndx);

    __syncthreads();

    // each reference field has its own query (fields.cuh PQ)
    if(absndx < b.ndbCstrs && threadIdx.y == 0)
        qrylen = GetQueryLength(pairset, PQ(pairset, qryndx, absndx));

    __syncthreads();

    // calculate and write to smem #alignment positions
    if(absndx < b.ndbCstrs && threadIdx.y == 0) {
        if(CHCKCONV == CHCKCONV_CHECK && ccmCache[threadIdx.x][tawmvConverged]) {
            // assign 0 #aligned positions so that no memory and computing operations are executed
            ccmCache[threadIdx.x][twmvNalnposs] = 0.0f;
            ccmCache[threadIdx.x][twmvNalnposs+1] = 0.0f;
        }
        else {
            int qrypos, rfnpos, nlposs;
            dbstrlen = GetDbStrLength(pairset, absndx);
            fPosGetter(qrypos, rfnpos,  qrylen, dbstrlen, sfragfct, arg1, arg2, arg3, startapproachstruct);
            nlposs = fAlnLenGetter(qrylen, dbstrlen, qrypos, rfnpos, arg1, arg2, arg3, 0/* startapproachstruct */);
            if(startapproachstruct) {
                if(!(qrylen < qrypos + nlposs || dbstrlen < rfnpos + nlposs)) nalnposs = nlposs;
            // NOTE: fInvalidator changes qrylen and dbstrlen by definition!
            } else if(!fInvalidator(qrylen, dbstrlen, qrypos, rfnpos, arg1, arg2, arg3, 0/* startapproachstruct */))
                nalnposs = nlposs;
            // write nalnposs to smem; this field won't be overwritten: no sync
            ccmCache[threadIdx.x][twmvNalnposs] = nalnposs;
            ccmCache[threadIdx.x][twmvNalnposs+1] = nalnposs;
        }
    }

    // used only if nalnposs value is verified below
    __syncthreads();

    // cache data: iterative coalesced read
    for(int reldbndx = threadIdx.y; reldbndx < CUS1_TBINITSP_CCMCOPY_N; reldbndx += blockDim.y) {
        int absndxloc = dbstrndx + reldbndx;
        if(absndxloc < b.ndbCstrs &&
           threadIdx.x < ((READNPOS==READNPOS_READ)? twmvEndOfCCDataExt: twmvEndOfCCData) &&
           ccmCache[reldbndx][twmvNalnposs+1])
        {
            // read only if nalnposs >0
            uint mloc = ((qryndx * b.maxnsteps + sfragfct) * b.ndbCstrs + absndxloc) * nTWorkingMemoryVars;
            ccmCache[reldbndx][threadIdx.x] = b.wrkmem[mloc + threadIdx.x];
            // if(threadIdx.x == twmvNalnposs && ccmCache[reldbndx][twmvNalnposs] == ccmCache[reldbndx][twmvNalnposs+1])
            // //NOTE
        }
    }

    __syncthreads();

    // write data to gmem; coalesced write; first write nalnposs
    if(absndx < b.ndbCstrs && threadIdx.y == twmvNalnposs) {
        uint mloc = ((qryndx * b.maxnsteps + sfragfct) * nTWorkingMemoryVars + threadIdx.y) * b.ndbCstrs;
        b.wrkmem2[mloc + absndx] = ccmCache[threadIdx.x][threadIdx.y];
    }

    if(absndx < b.ndbCstrs && threadIdx.y < twmvEndOfCCData &&
       ccmCache[threadIdx.x][twmvNalnposs]) {
        // write only if nalnposs >0;
        uint mloc = ((qryndx * b.maxnsteps + sfragfct) * nTWorkingMemoryVars + threadIdx.y) * b.ndbCstrs;
        b.wrkmem2[mloc + absndx] = ccmCache[threadIdx.x][threadIdx.y];
    }
}


// CopyCCDataToWrkMem2_frg2
template<int READNPOS>
__global__
void CopyCCDataToWrkMem2_frg2(
    const PairsetId pairset,
    const int startapproachstruct,
    const Buffer b,
    int qryfragfct,
    int rfnfragfct,
    int fragndx)
{
    int qryndx = blockIdx.y;// query index in the portion
    int sfragfct = blockIdx.z;// fragment factor
    fragndx = (READNPOS == READNPOS_READ)? 0: (sfragfct & 1);

    CopyCCDataToWrkMem2Helper<CHCKCONV_CHECK,READNPOS>(pairset, GetQryRfnPos_frg2, PositionsOutofBounds_frg,
        GetNAlnPoss_frg, sfragfct, qryndx, b, qryfragfct, rfnfragfct, fragndx, startapproachstruct);
}

// Instantiations
#define INSTANTIATE_CopyCCDataToWrkMem2_frg2(READNPOS) \
    template __global__ void CopyCCDataToWrkMem2_frg2<READNPOS>( \
        const PairsetId pairset, \
        const int startapproachstruct, \
        const Buffer b, \
        int qryfragfct, \
        int rfnfragfct, \
        int fragndx);

INSTANTIATE_CopyCCDataToWrkMem2_frg2(READNPOS_NOREAD);
INSTANTIATE_CopyCCDataToWrkMem2_frg2(READNPOS_READ);


// NOTE: | field1 | field1 | ...
__global__ void CopyTfmMtsFromWrkMem2(
    const uint ndbCstrs,
    const uint maxnsteps,
    const float* __restrict__ wrkmem2,
    float* __restrict__ wrkmemtm)
{
    // cache for transformation matrices: bank conflicts resolved as long as inner-most dimension is odd
    __shared__ float ccmCache[CUS1_TBINITSP_CCMCOPY_N][nTTranformMatrix+1];
    // index of the first structure to start with (blockIdx.x, refn. serial number):
    int dbstrndx = blockIdx.x * CUS1_TBINITSP_CCMCOPY_N;
    int qryndx = blockIdx.y;// query index in the portion
    int sfragfct = blockIdx.z;// fragment factor

    int absndx = dbstrndx + threadIdx.x;

    // cache data from gmem: coalesced read first, read nalnposs to field nTTranformMatrix
    if(absndx < ndbCstrs && threadIdx.y == nTTranformMatrix) {
        // NOTE: block's dim y is at least 16>nTTranformMatrix
        uint mloc = ((qryndx * maxnsteps + sfragfct) * nTWorkingMemoryVars + twmvNalnposs) * ndbCstrs;
        ccmCache[threadIdx.x][threadIdx.y] = wrkmem2[mloc + absndx];
    }

    __syncthreads();

    // field nTTranformMatrix will not be overwritten below: no sync; threadIdx.x corresponds to refn. structure index
    int nalnposs = ccmCache[threadIdx.x][nTTranformMatrix];

    if(absndx < ndbCstrs && threadIdx.y < nTTranformMatrix && nalnposs) {
        // read tfm matrix only if nalnposs >0
        uint mloc = ((qryndx * maxnsteps + sfragfct) * nTWorkingMemoryVars + threadIdx.y) * ndbCstrs;
        ccmCache[threadIdx.x][threadIdx.y] = wrkmem2[mloc + absndx];
    }

    __syncthreads();

    // write data to gmem: iterative coalesced write
    for(int reldbndx = threadIdx.y; reldbndx < CUS1_TBINITSP_CCMCOPY_N; reldbndx += blockDim.y) {
        absndx = dbstrndx + reldbndx;
        if(absndx < ndbCstrs && threadIdx.x < nTTranformMatrix &&
           ccmCache[reldbndx][nTTranformMatrix]) {
            // write tfm matrix only if nalnposs >0; NOTE: tfm matrices have been initialized before
            uint mloc = ((qryndx * maxnsteps + sfragfct) * ndbCstrs + absndx) * nTTranformMatrix;
            wrkmemtm[mloc + threadIdx.x] = ccmCache[reldbndx][threadIdx.x];
        }
    }
}
