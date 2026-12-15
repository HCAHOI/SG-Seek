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
#include "libmycu/custages/stagecnsts.cuh"
#include "libmycu/custages/covariance.cuh"
#include "libmycu/custages/transform.cuh"
#include "libmycu/custages/scoring.cuh"
#include "libmycu/custages/fields.cuh"
#include "libmycu/custgfrg/linear_scoring.cuh"
#include "linear_scoring2.cuh"
#include <cstdlib>

// ProduceAlignmentUsingIndex2Helper
template<int SECSTRFILT, bool RFNWINDOW>
__device__ __forceinline__
void ProduceAlignmentUsingIndex2Helper(
    const PairsetId pairset,
    float* __restrict__ dSMEM,
    const int stacksize,
    const uint sfragfct,
    const uint qryndx,
    const uint dbstrndx,
    int qrylen,
    int dbstrlen,
    const int qrydst,
    const int dbstrdst,
    const bool WRTNDX,
    const int windowsize,
    const int startapproachstruct,
    const Buffer& b,
    const int qryfragfct,
    const int rfnfragfct)
{
    // transformation matrix;
    float* tfmCache = dSMEM;
    // relative position index:
    const uint ndx0 = blockIdx.x * blockDim.x * CUSF_TBSP_INDEX_SCORE_XFCT;
    const uint ndx = ndx0 + threadIdx.x;
    int fragndx = startapproachstruct? 0: (sfragfct & 1);

    int qrypos, rfnpos;

    GetQryRfnPos_frg2(
        qrypos, rfnpos,  qrylen, dbstrlen, sfragfct, qryfragfct, rfnfragfct, fragndx,
        startapproachstruct
    );

    int fraglen = GetNAlnPoss_frg(
            qrylen, dbstrlen, qrypos, rfnpos, qryfragfct, rfnfragfct, fragndx);

    // if fragment is out of bounds (tfm not calculated): all threads in the block exit
    if(qrylen < qrypos + fraglen || dbstrlen < rfnpos + fraglen) return;

    // the window's structure (x) and the other (y)
    int& xpos = RFNWINDOW? rfnpos: qrypos;
    int& xlen = RFNWINDOW? dbstrlen: qrylen;
    const int xdst = RFNWINDOW? dbstrdst: qrydst;
    constexpr int xf = RFNWINDOW? dpapsRFNx: dpapsQRYx, yf = RFNWINDOW? dpapsQRYx: dpapsRFNx;

    fraglen = myhdmin(RFNWINDOW? qrylen: dbstrlen, windowsize);
    xpos = myhdmax(0, xpos - (fraglen>>1));
    xlen = myhdmin(xlen, xpos + fraglen);
    xpos = myhdmax(0, xlen - fraglen);

    // all threads in the block exit if thread 0 is out of the window's bounds
    if(xlen <= xpos + ndx0) return;

    // read transformation matrix for query-reference pair
    if(threadIdx.x < nTTranformMatrix) {
        uint mloc = ((qryndx * b.maxnsteps + sfragfct) * b.ndbCstrs + dbstrndx) * nTTranformMatrix;
        tfmCache[threadIdx.x] = b.wrkmemtm[mloc + threadIdx.x];
    }

    // WRITE #matched (aligned) positions (including those masked); NOTE: a block size of more than one warp expected
    if(blockIdx.x == 0 && threadIdx.x == 32) {
        // structure-specific-formatted data; 1st block writes:
        uint wloc = ((qryndx * b.maxnsteps + sfragfct) * nTAuxWorkingMemoryVars + tawmvNAlnPoss) * b.ndbCstrs;
        b.wrkmemaux[wloc + dbstrndx] = (xlen - xpos);
    }

    __syncthreads();


    // (x2 to account for scores and indices; no access error):
    gtoff_t dloc = ((gtoff_t)qryndx * b.maxnsteps + sfragfct) * b.ndbCposs * 2;
    gtoff_t mloc = ((gtoff_t)qryndx * b.maxnsteps + sfragfct) * b.ndbCposs * nTDPAlignedPoss;


    for(int i = 0; i < CUSF_TBSP_INDEX_SCORE_XFCT; i++) {
        // manually unroll along data blocks by a factor of CUSF_TBSP_INDEX_SCORE_XFCT
        char xss;
        float xx, xy, xz;
        int pos0 = ndx + i * blockDim.x;// position index starting from 0

        if(xpos + pos0 < xlen)
        {
            int dpos = xdst + xpos + pos0;

            if(RFNWINDOW) {
                xx = GetDbStrCoord<pmv2DX>(pairset, dpos);
                xy = GetDbStrCoord<pmv2DY>(pairset, dpos);
                xz = GetDbStrCoord<pmv2DZ>(pairset, dpos);
                if(SECSTRFILT == 1) xss = GetDbStrSS(pairset, dpos);
            } else {
                xx = GetQueryCoord<pmv2DX>(pairset, dpos);
                xy = GetQueryCoord<pmv2DY>(pairset, dpos);
                xz = GetQueryCoord<pmv2DZ>(pairset, dpos);
                if(SECSTRFILT == 1) xss = GetQuerySS(pairset, dpos);
            }

            // WRITE the window's coordinates of part of the alignment before transform:
            b.tmpdpalnpossbuffer[mloc + dbstrdst + pos0 + (xf + 0) * b.ndbCposs] = xx;
            b.tmpdpalnpossbuffer[mloc + dbstrdst + pos0 + (xf + 1) * b.ndbCposs] = xy;
            b.tmpdpalnpossbuffer[mloc + dbstrdst + pos0 + (xf + 2) * b.ndbCposs] = xz;

            transform_point(tfmCache, xx, xy, xz);
        }

#if (CUSF_TBSP_INDEX_SCORE_XFCT == 1)
        // same smem buffer used for both
        __syncthreads();
#endif

        if(xpos + pos0 < xlen)
        {
            float yx, yy, yz;
            int besty = -1;// the other structure's index of the position nearest to the window's atom

            // nearest neighbour by a scan of the other structure:
            if(RFNWINDOW)
                NNBruteQuery<SECSTRFILT>(pairset, besty, yx, yy, yz,  xx, xy, xz, xss, qrydst, qrylen);
            else
                NNBruteReference<SECSTRFILT>(pairset, besty, yx, yy, yz,  xx, xy, xz, xss, dbstrdst, dbstrlen);

            // mask aligned position for no contribution to the alignment:
            if(besty <= 0) {yx = yy = yz = SCNTS_COORD_MASK;}

            // WRITE the other's coordinates of part of the alignment:
            b.tmpdpalnpossbuffer[mloc + dbstrdst + pos0 + (yf + 0) * b.ndbCposs] = yx;
            b.tmpdpalnpossbuffer[mloc + dbstrdst + pos0 + (yf + 1) * b.ndbCposs] = yy;
            b.tmpdpalnpossbuffer[mloc + dbstrdst + pos0 + (yf + 2) * b.ndbCposs] = yz;

            // WRITE the other's position;
            if(WRTNDX && 0 < besty)
                b.tmpdpdiagbuffers[dloc + dbstrdst + pos0 + b.ndbCposs] = besty;
        }
    }
}


// Instantiations


// ProduceAlignmentUsingDynamicIndex2: same as ProduceAlignmentUsingIndex2 except that the alignments are produced using
// dynamically selected index
template<int SECSTRFILT, int NANOSS>
__global__
void ProduceAlignmentUsingDynamicIndex2(
    const PairsetId pairset,
    const int stacksize,
    const bool WRTNDX,
    const int windowsize,
    const int startapproachstruct,
    const Buffer b,
    const int qryfragfct,
    const int rfnfragfct)
{
    // blockIdx.x is the block index of positions for query-reference pair; blockIdx.y is the reference serial number;
    // blockIdx.z is the query serial number TIMES fragment factor;
    uint sfragfct = blockIdx.z / b.nqystrs;// fragment factor
    uint qryndx = blockIdx.z - sfragfct * b.nqystrs;// query serial number
    uint dbstrndx = blockIdx.y;// reference serial number

    // use dynamically allocated SM in case when allocation exceeds 48KB:
    extern __shared__ float dSMEM[];
    int qrylen, dbstrlen;// query and reference length
    // distances in positions to the beginnings of the query and reference structures:
    int qrydst, dbstrdst;
    int notusingss = 0;

    // READ convergence flag for stopping; NOTE: a block size of more than one warp expected
    if(threadIdx.x == 32) {
        dSMEM[7] = b.wrkmemaux[b.AuxIndex(qryndx, sfragfct, tawmvConverged) + dbstrndx];
    }

    // reuse cache
    if(threadIdx.x == 0) {
        ((int*)dSMEM)[0] = GetDbStrLength(pairset, dbstrndx);
        ((int*)dSMEM)[1] = dbstrdst = GetDbStrDst(pairset, dbstrndx);
        if(NANOSS) ((int*)dSMEM)[8] = GetDbStrField<INTYPE,pmv2D_Ins_Ch_Ord>(pairset, dbstrdst);
    }
    if((CUSF_TBSP_INDEX_SCORE_XDIM <= lWarpsize && threadIdx.x == 1) ||
       (CUSF_TBSP_INDEX_SCORE_XDIM  > lWarpsize && threadIdx.x == lWarpsize)) {
        ((int*)dSMEM)[2] = GetQueryLength(pairset, PQ(pairset, qryndx, dbstrndx));
        ((int*)dSMEM)[3] = qrydst = GetQueryDst(pairset, PQ(pairset, qryndx, dbstrndx));
        if(NANOSS) ((int*)dSMEM)[9] = GetQueryStrField<INTYPE,pmv2D_Ins_Ch_Ord>(pairset, qrydst);
    }

    __syncthreads();

    if((/* (int) */dSMEM[7]) /* & (CONVERGED_SCOREDP_bitval) */)
        // (any flag implies exit for all threads)
        return;

    // NOTE: no bank conflicts when accessing the same address;
    dbstrlen = ((int*)dSMEM)[0]; dbstrdst = ((int*)dSMEM)[1];
    qrylen = ((int*)dSMEM)[2]; qrydst = ((int*)dSMEM)[3];
    if(NANOSS)
        notusingss = SECSTRFILT && (
                    (GetMoleculeType(((int*)dSMEM)[8]) != gtmtProtein) ||
                    (GetMoleculeType(((int*)dSMEM)[9]) != gtmtProtein));

    __syncthreads();

    if(qrylen < dbstrlen) {
        if(notusingss)
            ProduceAlignmentUsingIndex2Helper<0,false>(pairset, dSMEM, stacksize, sfragfct, qryndx, dbstrndx, qrylen,
                dbstrlen, qrydst, dbstrdst, WRTNDX, windowsize, startapproachstruct, b, qryfragfct, rfnfragfct);
        else
            ProduceAlignmentUsingIndex2Helper<SECSTRFILT,false>(pairset, dSMEM, stacksize, sfragfct, qryndx, dbstrndx,
                qrylen, dbstrlen, qrydst, dbstrdst, WRTNDX, windowsize, startapproachstruct, b, qryfragfct, rfnfragfct);
    } else {
        if(notusingss)
            ProduceAlignmentUsingIndex2Helper<0,true>(pairset, dSMEM, stacksize, sfragfct, qryndx, dbstrndx, qrylen,
                dbstrlen, qrydst, dbstrdst, WRTNDX, windowsize, startapproachstruct, b, qryfragfct, rfnfragfct);
        else
            ProduceAlignmentUsingIndex2Helper<SECSTRFILT,true>(pairset, dSMEM, stacksize, sfragfct, qryndx, dbstrndx,
                qrylen, dbstrlen, qrydst, dbstrdst, WRTNDX, windowsize, startapproachstruct, b, qryfragfct, rfnfragfct);
    }
}

// Instantiations
#define INSTANTIATE_ProduceAlignmentUsingDynamicIndex2(tpSECSTRFILT,tpNANOSS) \
    template __global__ void ProduceAlignmentUsingDynamicIndex2<tpSECSTRFILT,tpNANOSS>( \
        const PairsetId pairset, \
        const int stacksize, \
        const bool WRTNDX, \
        const int windowsize, \
        const int startapproachstruct, \
        const Buffer b, \
        const int qryfragfct, \
        const int rfnfragfct);

INSTANTIATE_ProduceAlignmentUsingDynamicIndex2(0,0);
INSTANTIATE_ProduceAlignmentUsingDynamicIndex2(1,0);


// Instantiations
