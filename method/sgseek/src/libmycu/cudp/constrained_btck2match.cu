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
#include "libmycu/custages/stagecnsts.cuh"
#include "libmycu/custages/transform.cuh"
#include "libmycu/custages/covariance_refn.cuh"
#include "libmycu/custages/fields.cuh"
#include "libmympbase/mpdp/mpdpbase.h"
#include "libmycu/cudp/btck2match.cuh"
#include "constrained_btck2match.cuh"

// #define CUDP_CONSTRAINED_MTCH_TESTPRINT 0

// ConstrainedBtckToMatched32x
__global__
void ConstrainedBtckToMatched32x(
    const PairsetId pairset,
    const Buffer b)
{
    // blockDim.x defines the number of matched positions read and written in parallel within a block; blockDim.y (3 or
    // 6) number of coordinates read and written in parallel within a block;
    const uint dbstrndx = blockIdx.x;// reference serial number
    const uint qryndx = blockIdx.y;// query serial number
    // cache of the query and reference match positions:
    enum {bmQRYNDX, bmRFNNDX, bmTotal};
    __shared__ int posCache[bmTotal][CUDP_CONST_MATCH_DIM_X+1];
    // cache of the query and reference coordinates: position included (flag), position accumulated index, total:
    enum {ccPOSINC = nTDPAlignedPoss, ccPOSNDX, ccTotal};
    __shared__ float crdCache[ccTotal][CUDP_CONST_MATCH_DIM_X+1];
    __shared__ float tfmCache[nTTranformMatrix];// transformation matrix
    int qrylen, dbstrlen;// query and reference length
    // distances in positions to the beginnings of the query and reference structures:
    uint qrydst, dbstrdst;


    // check convergence
    if(threadIdx.x == 0 && threadIdx.y == 0) {
        // check for coonvergence at sfragfct==0:
        posCache[1][0] = b.wrkmemaux[b.AuxIndex(qryndx, 0, 0) + tawmvConverged * b.ndbCstrs + dbstrndx];// float->int
    }

    __syncthreads();

    if(posCache[1][0] & (CONVERGED_LOWTMSC_bitval))
        // (the termination flag for this pair is set); all threads in the block exit;
        return;


    // NOTE: pps2DLen and pps2DDist assumed to be adjacent: see PM2DVectorFields.h! reuse cache
    if(threadIdx.x < 2 && threadIdx.y == 0) {
        GetDbStrLenDst(pairset, dbstrndx, &posCache[0][0]);
        GetQueryLenDst(pairset, PQ(pairset, qryndx, dbstrndx), &posCache[0][2]);
    }

    __syncthreads();

    // NOTE: no bank conflict when two threads from the same warp access the same address;
    dbstrlen = posCache[0][0]; dbstrdst = posCache[0][1];
    qrylen = posCache[0][2]; qrydst = posCache[0][3];

    if(threadIdx.x < nTTranformMatrix && threadIdx.y == 0) {
        // globally best transformation matrix for a pair:
        uint mloc0 = (qryndx * b.ndbCstrs + dbstrndx) * nTTranformMatrix;
        tfmCache[threadIdx.x] = b.tfmmem[mloc0 + threadIdx.x];
    }

    __syncthreads();

    int x, y;

    GetTerminalCellXY<false/* ANCHORRGN */,false/* BANDED */>(
        x, y, qrylen, dbstrlen, 0/* qrypos */, 0/* rfnpos */, 0/* fraglen(all unused) */);


    int alnlen = 0;
    char btck = dpbtckDIAG;
    const int dblen = b.ndbCposs + b.dbxpad;
    // offset to the beginning of the data along the y axis wrt query qryndx:
    const gtoff_t yofff = ((gtoff_t)qryndx * b.maxnsteps + 0/* sfragfct */) * dblen * nTDPAlignedPoss;
    // offset for writing distance and positional data for producing final alignments:
    const gtoff_t yoff1 = ((gtoff_t)qryndx * b.maxnsteps + 1/* sfragfct */) * dblen * nTDPAlignedPoss;
    const float d82 = GetD82(qrylen, dbstrlen);


    // backtrace over the alignment
    while(btck != dpbtckSTOP)
    {
        int ndx = 0;
        if(threadIdx.x == 0 && threadIdx.y == 0) {
            // thread 0 records matched positions
            for(; ndx < CUDP_CONST_MATCH_DIM_X;) {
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
            posCache[bmQRYNDX][CUDP_CONST_MATCH_DIM_X] = ndx;
            posCache[bmRFNNDX][CUDP_CONST_MATCH_DIM_X] = btck;
        }

        __syncthreads();

        ndx = posCache[bmQRYNDX][CUDP_CONST_MATCH_DIM_X];
        btck = posCache[bmRFNNDX][CUDP_CONST_MATCH_DIM_X];

        // READ the coordinates of the matched positions
        if(threadIdx.x < ndx) {
            // READ coordinates
            int pos = qrydst + posCache[bmQRYNDX][threadIdx.x];
            int crd = threadIdx.y;
            // field section (query, reference):
            int fldsec = ndx_qrs_dc_pm2dvfields_;
#if (CUDP_CONST_MATCH_DIM_Y == 3)
            crdCache[threadIdx.y][threadIdx.x] = GetQueryCoord(pairset, crd, pos);
            pos = dbstrdst + posCache[bmRFNNDX][threadIdx.x];
            crdCache[threadIdx.y+pmv2DNoElems][threadIdx.x] = GetDbStrCoord(pairset, crd, pos);
#elif (CUDP_CONST_MATCH_DIM_Y == 6)
            if(pmv2DNoElems <= threadIdx.y) {
                pos = dbstrdst + posCache[bmRFNNDX][threadIdx.x];
                crd -= pmv2DNoElems;
                fldsec = ndx_dbs_dc_pm2dvfields_;
            }
            crdCache[threadIdx.y][threadIdx.x] = GetQryRfnCoord(pairset, fldsec, crd, pos);
#else
#error "INVALID EXECUTION CONFIGURATION: Assign CUDP_CONST_MATCH_DIM_Y to 3 or 6."
#endif
        }

        __syncthreads();

        // inclusionn flag, accumulated index, and distance2
        float posinc = 0.0f, posndx = 0.0f, dst2 = 999999.9f;

        // calculate distances
        if(threadIdx.x < ndx && threadIdx.y == 0) {
            dst2 = transform_and_distance2(tfmCache,
                crdCache[dpapsQRYx][threadIdx.x], crdCache[dpapsQRYy][threadIdx.x], crdCache[dpapsQRYz][threadIdx.x],
                crdCache[dpapsRFNx][threadIdx.x], crdCache[dpapsRFNy][threadIdx.x], crdCache[dpapsRFNz][threadIdx.x]);
            crdCache[ccPOSINC][threadIdx.x] = posinc = (dst2 <= d82);
        }

        if(threadIdx.y == 0) {
            // warp-sync to calculate the inclusive prefix sum of inclusion flags; this also gives the accumulated
            // indices of included aligned pairs
            posndx = mywarpincprefixsum(posinc);
            // posndx > 0 always where posinc == 1:
            crdCache[ccPOSNDX][threadIdx.x] = posndx - 1.0f;
        }

        __syncthreads();

        if(threadIdx.x < ndx) {
            // WRITE coordinates in the order reverse to alignment itself; take into account #positions written already
            // (alnlen); threadIdx.y * dblen represents a particular coordinates section in nTDPAlignedPoss:
            gtoff_t pos = yofff + dbstrdst + alnlen  + threadIdx.y * dblen;
            gtoff_t ps1 = yoff1 + dbstrdst + alnlen  + threadIdx.y * dblen;
            int tidndx = crdCache[ccPOSNDX][threadIdx.x];
            int tidinc = crdCache[ccPOSINC][threadIdx.x];
            // write only selected pairs
            if(tidinc)
                b.tmpdpalnpossbuffer[pos+tidndx] = crdCache[threadIdx.y][threadIdx.x];
            // write distances (calculated by tid.y==0) and positions of selected pairs
            if(tidinc && threadIdx.y == 0)
                b.tmpdpalnpossbuffer[ps1+tidndx] = dst2;
            if(tidinc && 0 < threadIdx.y && threadIdx.y <= bmTotal)
                b.tmpdpalnpossbuffer[ps1+tidndx] = posCache[threadIdx.y-1][threadIdx.x];
        }

        // posCache is read here by the y>0 warps and refilled at the top of the loop by thread (0,0)
        __syncthreads();

        // #selected aligned positions is at (ndx-1) as a result of the prefix sum
        if(0 < ndx) alnlen += (crdCache[ccPOSNDX][ndx-1] + 1.0f);
    }// while(btck)


    // WRITE #selected matched (aligned) positions
    if(threadIdx.x == 0 && threadIdx.y == 0) {
        b.wrkmemaux[b.AuxIndex(qryndx, 0, 0) + tawmvNAlnPoss * b.ndbCstrs + dbstrndx] = alnlen;
    }


}
