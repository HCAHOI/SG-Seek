// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2023 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#include "libutil/macros.h"
#include "libgenp/gproc/gproc.h"
#include "libgenp/gproc/btckcoords.h"
#include "libgenp/gdats/PM2DVectorFields.h"

#include "libmycu/cucom/cucommon.h"
#include "libmycu/cucom/warpscan.cuh"
#include "libmycu/cuproc/cuprocconf.h"
#include "libmycu/culayout/cuconstant.cuh"

// How much of the rectangle this kernel opens only to abandon. Counted always; the atomics are one per block against a
// kernel that reads an alignment, and the totals are read at verbosity 3.
__device__ unsigned long long d_blockslaunched_ = 0;
__device__ unsigned long long d_blocksskipped_ = 0;
#include "libmycu/custages/stagecnsts.cuh"
#include "libmycu/custages/covariance_refn.cuh"
#include "libmycu/custages/fields.cuh"
#include "libmympbase/mpdp/mpdpbase.h"
#include "btck2match.cuh"

// #define CUDP_MTCH_ALN_TESTPRINT 0 //-1 //0


// NOTE

// BtckToMatched32x: device code for copying with 32x unrolling the coordinates of matched (aligned) positions to
// destination location; NOTE: memory pointers should be aligned!
template<bool ANCHORRGN, bool BANDED>
__global__
void BtckToMatched32x(
    const PairsetId pairset,
    const Buffer b,
    const uint stepnumber)
{
    // blockDim.x defines the number of matched positions read and written in parallel within a block
    enum {bmQRYNDX, bmRFNNDX, bmTotal};
    __shared__ int posCache[bmTotal][CUDP_MATCHED_DIM_X+1];
    // cache of the query and reference coordinates:
    __shared__ float crdCache[nTDPAlignedPoss][CUDP_MATCHED_DIM_X+1];
    const uint dbstrndx = blockIdx.x;
    const uint qryndx = blockIdx.y;

    int qrylen, dbstrlen;// query and reference length
    // distances in positions to the beginnings of the query and reference structures:
    uint qrydst, dbstrdst;
    int qrypos = 0, rfnpos = 0;
    int sfragndx = 0, sfragpos = 0;
    int fraglen = 0;


    // check convergence first
    if(threadIdx.x == 0 && threadIdx.y == 0) {
        // NOTE: reuse cache to read convergence flag at both 0 and stepnumber:
        posCache[1][0] = b.wrkmemaux[b.AuxIndex(qryndx, 0, tawmvConverged) + dbstrndx];// float->int
        if(stepnumber == 0) posCache[1][1] = posCache[1][0];
    }

    if(stepnumber != 0 && threadIdx.x == 0 && threadIdx.y == 1) {
        posCache[1][1] = b.wrkmemaux[b.AuxIndex(qryndx, stepnumber, tawmvConverged) + dbstrndx];// float->int
    }

    __syncthreads();

    if((posCache[1][0] & (CONVERGED_LOWTMSC_bitval)) ||
       (posCache[1][1] & (CONVERGED_SCOREDP_bitval | CONVERGED_NOTMPRG_bitval | CONVERGED_LOWTMSC_bitval)))
    {   // all threads in the block exit upon appropriate convergence;
        // NOTE: set alignment length (#matched/aligned positions) at pos==0 to 0 so that refinement halts:
        if(threadIdx.x == 0 && threadIdx.y == 0)
            b.wrkmemaux[b.AuxIndex(qryndx, 0, tawmvNAlnPoss) + dbstrndx] = 0.0f;// alnlen;
        {
         return; }
    }


    // NOTE: pps2DLen and pps2DDist assumed to be adjacent: see PM2DVectorFields.h! reuse cache
    if(threadIdx.x < 2 && threadIdx.y == 0) {
        GetDbStrLenDst(pairset, dbstrndx, &posCache[0][0]);
        GetQueryLenDst(pairset, PQ(pairset, qryndx, dbstrndx), &posCache[0][2]);
    }

    if(ANCHORRGN) {
        if((threadIdx.x == tawmvQRYpos || threadIdx.x == tawmvRFNpos ||
        threadIdx.x == tawmvSubFragNdx || threadIdx.x == tawmvSubFragPos) &&
        threadIdx.y == 0)
        {
            // NOTE: reuse cache to contain query and reference positions and other fields structure-specific-formatted
            // data: 4 uncoalesced reads NOTE: backtracking information always corresponds to field 0, sfragfct:
            crdCache[0][threadIdx.x] = b.wrkmemaux[b.AuxIndex(qryndx, 0, 0) + threadIdx.x * b.ndbCstrs + dbstrndx];
        }
    }

    __syncthreads();

    // NOTE: no bank conflict when two threads from the same warp access the same address;
    dbstrlen = posCache[0][0]; dbstrdst = posCache[0][1];
    qrylen = posCache[0][2]; qrydst = posCache[0][3];
    if(ANCHORRGN) {
        qrypos = crdCache[0][tawmvQRYpos]; rfnpos = crdCache[0][tawmvRFNpos];
        sfragndx = crdCache[0][tawmvSubFragNdx]; sfragpos = crdCache[0][tawmvSubFragPos];
    }

    __syncthreads();


    if(ANCHORRGN) {
        fraglen = GetFragLength(qrylen, dbstrlen, qrypos, rfnpos, sfragndx);
        qrypos += sfragpos; rfnpos += sfragpos;
    }

    int x, y;

    GetTerminalCellXY<ANCHORRGN,BANDED>(x, y,
        qrylen, dbstrlen, qrypos, rfnpos, fraglen);


    int alnlen = 0;
    char btck = dpbtckDIAG;
    const int dblen = b.ndbCposs + b.dbxpad;
    // offset to the beginning of the data along the y axis wrt query qryndx: NOTE: write alignment at pos==0 for
    // refinement to follow!
    const gtoff_t yofff = ((gtoff_t)qryndx * b.maxnsteps + 0/* sfragfct */) * dblen * nTDPAlignedPoss;
    // const int yofff = (qryndx * maxnsteps + stepnumber/*sfragfct*/) * dblen * nTDPAlignedPoss;


    // backtrace over the alignment
    while(btck != dpbtckSTOP) {
        int ndx = 0;
        if(threadIdx.x == 0 && threadIdx.y == 0) {
            // thread 0 records matched positions
            for(; ndx < CUDP_MATCHED_DIM_X;) {
                if(x < 0 || y < 0) {
                    btck = dpbtckSTOP;
                    break;
                }
                gtoff_t qpos = (BtckRow(pairset, qrydst) + y) * dblen + dbstrdst + x;
                btck = b.btckdata[qpos];// READ
                if(btck == dpbtckSTOP)
                    break;
                if(btck == dpbtckUP) {
                    y--;
                    continue;
                }
                else if(btck == dpbtckLEFT) {
                    x--;
                    continue;
                }
                // (btck == dpbtckDIAG)
                posCache[bmQRYNDX][ndx] = y;
                posCache[bmRFNNDX][ndx] = x;
                x--; y--; ndx++;
            }
            // save ndx and btck values in cache:
            posCache[bmQRYNDX][CUDP_MATCHED_DIM_X] = ndx;
            posCache[bmRFNNDX][CUDP_MATCHED_DIM_X] = btck;
        }

        __syncthreads();

        ndx = posCache[bmQRYNDX][CUDP_MATCHED_DIM_X];
        btck = posCache[bmRFNNDX][CUDP_MATCHED_DIM_X];

        // write the coordinates of the matched positions to gmem
        if(threadIdx.x < ndx) {
            // READ coordinates
            gtoff_t pos = qrydst + posCache[bmQRYNDX][threadIdx.x];
            int crd = threadIdx.y;
            // field section (query, reference):
            int fldsec = ndx_qrs_dc_pm2dvfields_;
#if (CUDP_MATCHED_DIM_Y == 3)
            crdCache[threadIdx.y][threadIdx.x] = GetQueryCoord(pairset, crd, pos);
            pos = dbstrdst + posCache[bmRFNNDX][threadIdx.x];
            crdCache[threadIdx.y+pmv2DNoElems][threadIdx.x] = GetDbStrCoord(pairset, crd, pos);
#elif (CUDP_MATCHED_DIM_Y == 6)
            if(pmv2DNoElems <= threadIdx.y) {
                pos = dbstrdst + posCache[bmRFNNDX][threadIdx.x];
                crd -= pmv2DNoElems;
                fldsec = ndx_dbs_dc_pm2dvfields_;
            }
            crdCache[threadIdx.y][threadIdx.x] = GetQryRfnCoord(pairset, fldsec, crd, pos);
#else
#error "INVALID EXECUTION CONFIGURATION: Assign CUDP_MATCHED_DIM_Y to 3 or 6."
#endif
            // WRITE coordinates in the order reverse to alignment itself; take into account #positions written already
            // (alnlen); threadIdx.y * dblen represents a particular coordinates section in nTDPAlignedPoss:
            pos = yofff + dbstrdst + alnlen  + threadIdx.y * dblen;
            b.tmpdpalnpossbuffer[pos+threadIdx.x] = crdCache[threadIdx.y][threadIdx.x];
        }
        __syncthreads();
        // #aligned positions have increased by ndx
        alnlen += ndx;
    }


    // WRITE #matched (aligned) positions
    if(threadIdx.x == 0 && threadIdx.y == 0) {
        // NOTE: write alignment length at pos==0 for refinement to follow
        uint mloc0 = ((qryndx * b.maxnsteps + 0/* sfragfct */) * nTAuxWorkingMemoryVars) * b.ndbCstrs;
        // uint mloc0 = ((qryndx * maxnsteps + stepnumber) * nTAuxWorkingMemoryVars) * ndbCstrs;
        b.wrkmemaux[mloc0 + tawmvNAlnPoss * b.ndbCstrs + dbstrndx] = alnlen;
    }


}

// Instantiations
#define INSTANTIATE_BtckToMatched32x(tpANCHORRGN,tpBANDED) \
    template \
    __global__ void BtckToMatched32x<tpANCHORRGN,tpBANDED>( \
        const PairsetId pairset, \
        const Buffer b, \
        const uint stepnumber);

INSTANTIATE_BtckToMatched32x(false,false);
// INSTANTIATE_BtckToMatched32x(false,true); INSTANTIATE_BtckToMatched32x(true,false);
// INSTANTIATE_BtckToMatched32x(true,true);
