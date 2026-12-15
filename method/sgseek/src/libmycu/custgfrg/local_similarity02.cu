// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2026 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#include "libutil/cnsts.h"
#include "libutil/macros.h"
#include "libutil/CLOptions.h"
#include "libgenp/gproc/gproc.h"

#include "libmycu/cucom/cucommon.h"
#include "libmycu/cucom/warpscan.cuh"
#include "libmycu/cuproc/cuprocconf.h"
#include "libmycu/culayout/cuconstant.cuh"
#include "libmycu/custages/fields.cuh"
#include "libmycu/custages/covariance.cuh"
#include "local_similarity02.cuh"

// CalcLocalSimilarity2_frg2
__global__
void CalcLocalSimilarity2_frg2(
    const PairsetId pairset,
    const float thrsimilarityperc,
    const int startapproachstruct,
    const Buffer b,
    int qryfragfct,
    int rfnfragfct,
    int fragndx,
    const char* __restrict__ dpscoremtx)
{
    // blockIdx.x, reference serial number; blockIdx.y, fragment factor; blockIdx.z, query serial number;
    enum {
        lnYIts = 3,// number of iterations along y-axis
        lYdim = CUSF_TBSP_LOCAL_SIMILARITY_YDIM,
        lXdim = CUSF_TBSP_LOCAL_SIMILARITY_XDIM
    };
    // Scratch.
    enum {shCONV = 4};// field of the convergence flag; attributes take 0..3
    __shared__ uint dpsCache[lYdim];
    // reference serial number
    const uint dbstrndx = blockIdx.x;
    const uint sfragfct = blockIdx.y;// fragment factor
    const uint sfragfct0 = startapproachstruct? sfragfct: (sfragfct & (~1));
    const uint sfragfct1 = startapproachstruct? sfragfct: (sfragfct | (1));
    const uint qryndx = blockIdx.z;// query serial number
    fragndx = startapproachstruct? 0: (sfragfct & 1);
    int qrylen, dbstrlen;// query and reference length
    // distances in positions to the beginnings of the query and reference structures:
    uint qrydst, dbstrdst;
    int qrypos, rfnpos;// starting query and reference position
    int fraglen;


    // NOTE: all threads exit for fragndx>0!
    if(fragndx) return;


    // read convergence first
    if(threadIdx.x == 0 && threadIdx.y == 0) {
        dpsCache[shCONV] = (unsigned int)(b.wrkmemaux[b.AuxIndex(qryndx, 0, tawmvConverged) + dbstrndx]);
        if(dpsCache[shCONV] <= CONVERGED_FRAGREF_bitval) dpsCache[shCONV] = 0;
    }

    __syncthreads();

    if(dpsCache[shCONV]) {
        // NOTE: global conv flag distributes across sfragfct; NOTE: do not write at 0: avoid race conditions!
        if(threadIdx.x == 0 && threadIdx.y == 0 && sfragfct0 && !startapproachstruct)
            b.wrkmemaux[b.AuxIndex(qryndx, sfragfct0, tawmvConverged) + dbstrndx] =
                (dpsCache[shCONV] | CONVERGED_SCOREDP_bitval);
        if(threadIdx.x == 0 && threadIdx.y == 1 && sfragfct1)
            b.wrkmemaux[b.AuxIndex(qryndx, sfragfct1, tawmvConverged) + dbstrndx] =
                (dpsCache[shCONV] | CONVERGED_SCOREDP_bitval);
        // NOTE: safe exit for all threads in the block: dpsCache[shCONV] won't be overwritten!
        return;
    }


    // NOTE: the kernel distributes the convergence flag when no similarity is to be computed
    if(thrsimilarityperc <= 0.0f /* && !startapproachstruct */) return;


    // read query and reference attributes:
    if(threadIdx.x == 0 && threadIdx.y == 0) dpsCache[0] = GetDbStrLength(pairset, dbstrndx);
    if(threadIdx.x == 0 && threadIdx.y == 1) dpsCache[1] = GetDbStrDst(pairset, dbstrndx);

    if(threadIdx.x == 0 && threadIdx.y == 2) dpsCache[2] = GetQueryLength(pairset, PQ(pairset, qryndx, dbstrndx));
    if(threadIdx.x == 0 && threadIdx.y == 3) dpsCache[3] = GetQueryDst(pairset, PQ(pairset, qryndx, dbstrndx));

    __syncthreads();

    dbstrlen = dpsCache[0]; dbstrdst = dpsCache[1];
    qrylen = dpsCache[2]; qrydst = dpsCache[3];

    __syncthreads();


    // calculate start positions
    GetQryRfnPos_frg2(
        qrypos, rfnpos, qrylen, dbstrlen, sfragfct, qryfragfct, rfnfragfct, fragndx,
        startapproachstruct
    );

    fraglen = GetNAlnPoss_frg(
        qrylen, dbstrlen, 0/* qrypos,unused */, 0/* rfnpos,unused */,
        qryfragfct/* unused */, rfnfragfct/* unused */, 0/* fragndx; first smaller */);

    // if fragment is out of bounds, set the convergence flag anyway
    if(qrylen < qrypos + fraglen || dbstrlen < rfnpos + fraglen || fraglen < 1) {
        // NOTE: global conv flag (checked above already) distributes across sfragfct; NOTE: do not write at 0: avoid
        // race conditions!
        if(threadIdx.x == 0 && threadIdx.y == 0 && sfragfct0 && !startapproachstruct)
            b.wrkmemaux[b.AuxIndex(qryndx, sfragfct0, tawmvConverged) + dbstrndx] = CONVERGED_SCOREDP_bitval;
        if(threadIdx.x == 0 && threadIdx.y == 1 && sfragfct1)
            b.wrkmemaux[b.AuxIndex(qryndx, sfragfct1, tawmvConverged) + dbstrndx] = CONVERGED_SCOREDP_bitval;
        return;
    }

    // NOTE: use the initial fragment size irrespective of startapproachstruct!
    fraglen = GetNAlnPoss_frg(
        qrylen, dbstrlen, 0/* qrypos,unused */, 0/* rfnpos,unused */,
        qryfragfct/* unused */, rfnfragfct/* unused */,
        1/* fragndx; always use the larger */);

    // convergence flags for the fragments of smaller and larger lengths:
    int convflag0 = 0;
    int convflag1 =
        (qrylen < qrypos + fraglen || dbstrlen < rfnpos + fraglen || fraglen < 1)
        ? CONVERGED_SCOREDP_bitval: 0;

    // actual length of fragment within which local scores are verified: fraglen = lnYIts * lYdim;
    if(qrylen < qrypos + fraglen) fraglen = qrylen - qrypos;
    if(dbstrlen < rfnpos + fraglen) fraglen = dbstrlen - rfnpos;


    // read a block of dp matrix values (coalesced reads), get max, and set the convergence flag if calculated local
    // similarity is too low:
    const int dblen = b.ndbCposs + b.dbxpad;
    int i;

    // per-byte running max, private to this thread until the warp reduction below
    uint acc = 0;

    for(qrypos += threadIdx.y, i = 0;
        qrypos < qrylen && i < lnYIts;
        i++, qrypos += lYdim/* blockDim.y */)
    {
        // +3: the second aligned word below can reach three bytes past the window
        if(rfnpos + (threadIdx.x+1) * 4 + 3 < dbstrlen)
        {
            const gtoff_t rpos = (BtckRow(pairset, qrydst) + qrypos) * dblen + dbstrdst + rfnpos + threadIdx.x * 4;
            // the four bytes from rpos itself, whatever the field's offset in the row
            const gtoff_t apos = rpos & ~(gtoff_t)3;
            const uint shift = (uint)(rpos - apos) * 8;
            const uint lo = *(const uint*)(dpscoremtx + apos);// READ 4 bytes
            const uint hi = shift? *(const uint*)(dpscoremtx + apos + 4): 0u;
            uint nval = __funnelshift_r(lo, hi, shift);
            // NOTE: each byte's two least significant bits are reserved for backtracking!
            nval = nval & 0xfcfcfcfc;
            acc = __vmaxu4(nval, acc);// get per-byte max
        }
    }

    {   // max in each warp
        uint value = acc;
        value = __vmaxu4(value, __shfl_down_sync(0xffffffff, value, 16));
        value = __vmaxu4(value, __shfl_down_sync(0xffffffff, value, 8));
        value = __vmaxu4(value, __shfl_down_sync(0xffffffff, value, 4));
        value = __vmaxu4(value, __shfl_down_sync(0xffffffff, value, 2));
        value = __vmaxu4(value, __shfl_down_sync(0xffffffff, value, 1));
        if(threadIdx.x == 0) dpsCache[threadIdx.y] = value;
    }

    __syncthreads();

    if(threadIdx.y == 0) {
        // global max across warps
        uint value = dpsCache[threadIdx.x];
        value = __vmaxu4(value, __shfl_down_sync(0xffffffff, value, 16));
        value = __vmaxu4(value, __shfl_down_sync(0xffffffff, value, 8));
        value = __vmaxu4(value, __shfl_down_sync(0xffffffff, value, 4));
        value = __vmaxu4(value, __shfl_down_sync(0xffffffff, value, 2));
        value = __vmaxu4(value, __shfl_down_sync(0xffffffff, value, 1));
        if(threadIdx.x == 0) {
            // get max byte and save it
            uint max = myhdmax(value & 0xff, (value >> 24) & 0xff);
            max = myhdmax(max, (value >> 16) & 0xff);
            max = myhdmax(max, (value >> 8) & 0xff);

            // NOTE: consider ignoring check for lengths <9 (4+3+2, word+mem.aln.+margin).
            if((float)max < (float)fraglen * thrsimilarityperc) {
                convflag0 = convflag0 | CONVERGED_SCOREDP_bitval;
                convflag1 = convflag1 | CONVERGED_SCOREDP_bitval;
            }
            // write convergence flags NOTE: do not write at 0: avoid race conditions!
            if(sfragfct0) b.wrkmemaux[b.AuxIndex(qryndx, sfragfct0, tawmvConverged) + dbstrndx] = convflag0;
            if(!startapproachstruct) b.wrkmemaux[b.AuxIndex(qryndx, sfragfct1, tawmvConverged) + dbstrndx] = convflag1;
        }
    }
}
