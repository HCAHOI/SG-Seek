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
#include "libmycu/custages/fields.cuh"
#include "production_match2aln.cuh"

// #define CUDP_PRODUCTION_ALN_TESTPRINT 0

// ProductionMatchToAlignment32x
__global__
void ProductionMatchToAlignment32x(
    const PairsetId pairset,
    const bool nodeletions,
    const float d2equiv,
    const Buffer b)
{
    // blockDim.x defines the number of positions read and written in parallel within a block; blockDim.y, #informationn
    // sections read and written in parallel within a block;
    const uint dbstrndx = blockIdx.x;// reference serial number
    const uint qryndx = blockIdx.y;// query serial number
    enum {
        blockDim_x = CUDP_PRODUCTION_ALN_DIM_X,// block's x-dimension
        blockDim_x1 = CUDP_PRODUCTION_ALN_DIM_X+1
    };
    enum {bmQRDST2, bmQRYNDX, bmRFNNDX, bmTotal};
    __shared__ float SMEM[nTDP2OutputAlnDataPart1End + (bmTotal + nTDP2OutputAlignmentSSS) * blockDim_x1];
    // cache for alignment statistics [nTDP2OutputAlnDataPart1End]:
    float* outStsCache = SMEM;
    // cache of distances and query and reference match positions [bmTotal][CUDP_PRODUCTION_ALN_DIM_X+1]:
    float* posCache = outStsCache + nTDP2OutputAlnDataPart1End;
    // cache for alignment [nTDP2OutputAlignmentSSS][CUDP_PRODUCTION_ALN_DIM_X+1]:
    int* outAlnCache = (int*)(posCache + bmTotal * blockDim_x1);
    int qrylen/* , dbstrlen */;// query and reference length
    // distances in positions to the beginnings of the query and reference structures:
    uint qrydst, dbstrdst;
    int mtchlen = 0;


    // check convergence
    if(threadIdx.x == 0 && threadIdx.y == 0) {
        // check for coonvergence at sfragfct==0:
        outAlnCache[31] = b.wrkmemaux[b.AuxIndex(qryndx, 0, 0) + tawmvConverged * b.ndbCstrs + dbstrndx];
    }

    __syncthreads();

    if(outAlnCache[31] & (CONVERGED_LOWTMSC_bitval))
        // (the termination flag for this pair is set); all threads in the block exit;
        return;


    // NOTE: pps2DLen and pps2DDist assumed to be adjacent: see PM2DVectorFields.h! reuse cache
    if(threadIdx.x < 2 && threadIdx.y == 0) {
        // GetDbStrLenDst(dbstrndx, &outAlnCache[0]);
        if(threadIdx.x ==  0) outAlnCache[1] = GetDbStrDst(pairset, dbstrndx);
        GetQueryLenDst(pairset, PQ(pairset, qryndx, dbstrndx), &outAlnCache[2]);
    }

    if(threadIdx.x == tawmvNAlnPoss && threadIdx.y == 1) {
        // NOTE: reuse cache to read #matched positions; NOTE: tawmvNAlnPoss written at sfragfct==0:
        outAlnCache[tawmvNAlnPoss] = b.wrkmemaux[b.AuxIndex(qryndx, 0, 0) + tawmvNAlnPoss * b.ndbCstrs + dbstrndx];
    }

    __syncthreads();

    // NOTE: no bank conflict when two threads from the same warp access the same address;
    /* dbstrlen = outAlnCache[0]; */ dbstrdst = outAlnCache[1];
    qrylen = outAlnCache[2]; qrydst = outAlnCache[3];
    mtchlen = outAlnCache[tawmvNAlnPoss];

    __syncthreads();

    int falnlen = 0, ppaln = 0;
    // NOTE: assign big numbers to qp1 and rp1 (>possible lengths) to correctly process the first aligned position:
    int qp0, rp0, qp1 = 999999, rp1 = 999999;

    // #identities, #structurally equivalent positions, #gaps:
    int idts = 0, psts = 0, gaps = 0;
    uint bcrds = 0, ecrds = 0;// beginning and end positions
    const int dblen = b.ndbCposs + b.dbxpad;
    // offset to the beginning of the data along the y axis wrt query qryndx:
    const gtoff_t yoff1 = ((gtoff_t)qryndx * b.maxnsteps + 1/* sfragfct */) * dblen * nTDPAlignedPoss;
    // under packed dispatch the portion is one row whose fields have queries of different lengths: every field's record
    // is laid out with the portion's longest query, so the records tile
    const bool packed = (dc_pairset_[pairset.s].packedqry != nullptr);
    const int alnqrylen = packed? (int)dc_pairset_[pairset.s].packedalnqlen: qrylen;
    // offset for alignments
    const int alnofff = packed? 0:
        (qryndx * b.ndbCposs + b.ndbCstrs * (qrydst + qryndx)) * nTDP2OutputAlignmentSSS;
    // aln length for query qryndx across all references:
    const int dbalnlen = b.ndbCposs + b.ndbCstrs * (alnqrylen + 1);
    // end alignment position for query qryndx, processed by threaIdx.x
    const int dbalnbeg = dbstrdst + dbstrndx * (alnqrylen + 1) + threadIdx.x;


    // manually unroll along data blocks:
    for(int relpos = threadIdx.x; relpos < mtchlen + (int)threadIdx.x; relpos += blockDim_x)
    {
        // starting position in tmpdpalnpossbuffer for a pair: NOTE: alignment written in reverse order:
        gtoff_t pos = yoff1 + dbstrdst + mtchlen-1 - (relpos);

        // READ distances and matched positions
        if(relpos < mtchlen)
            posCache[threadIdx.y * blockDim_x1 + threadIdx.x] = b.tmpdpalnpossbuffer[pos + threadIdx.y * dblen];
        __syncthreads();

        // produce alignment for the fragment of matched positions read
        for(int p = relpos-1, pp = -1; p < mtchlen + (int)threadIdx.x && pp < blockDim_x; p++, pp++)
        {
            if(threadIdx.x == 0 && threadIdx.y == 0) {
                qp0 = qp1; rp0 = rp1;
                qp1 = qp0; rp1 = rp0;
                if(p+1 < mtchlen + threadIdx.x && pp+1 < blockDim_x) {
                    qp1 = posCache[bmQRYNDX * blockDim_x1 + pp+1];// query position
                    rp1 = posCache[bmRFNNDX * blockDim_x1 + pp+1];// reference position
                }
                if(0 <= pp) {
                    // update alignment statistics
                    float dst2 = posCache[bmQRDST2 * blockDim_x1 + pp];// distance2
                    ecrds = CombineCoords(rp0+1,qp0+1);
                    if(p == 0) bcrds = ecrds;
                    if(dst2 < d2equiv) psts++;
                    // minus to indicate reading
                    outAlnCache[dp2oaQuery * blockDim_x1 + ppaln] =
                    outAlnCache[dp2oaQuerySSS * blockDim_x1 + ppaln] = -qp0;
                    outAlnCache[dp2oaTarget * blockDim_x1 + ppaln] =
                    outAlnCache[dp2oaTargetSSS * blockDim_x1 + ppaln] = -rp0;
                    outAlnCache[dp2oaMiddle * blockDim_x1 + ppaln] = (dst2 < d2equiv)?'+':' ';
                    ppaln++;
                }
                qp0++; rp0++;
            }
            // TODO: make clear why this sync is required here!
            __syncthreads();
            while(1) {
                while(threadIdx.x == 0 && threadIdx.y == 0) {
                    for(; qp0 < qp1 && ppaln < blockDim_x; qp0++, ppaln++) {
                        outAlnCache[dp2oaQuery * blockDim_x1 + ppaln] =
                        outAlnCache[dp2oaQuerySSS * blockDim_x1 + ppaln] = -qp0;
                        outAlnCache[dp2oaTarget * blockDim_x1 + ppaln] = '-';
                        outAlnCache[dp2oaTargetSSS * blockDim_x1 + ppaln] = ' ';
                        outAlnCache[dp2oaMiddle * blockDim_x1 + ppaln] = ' ';
                        gaps++;
                    }
                    outAlnCache[0 * blockDim_x1 + blockDim_x] = ppaln;
                    if(blockDim_x <= ppaln) break;
                    for(; rp0 < rp1 && ppaln < blockDim_x; rp0++, ppaln++) {
                        outAlnCache[dp2oaTarget * blockDim_x1 + ppaln] =
                        outAlnCache[dp2oaTargetSSS * blockDim_x1 + ppaln] = -rp0;
                        outAlnCache[dp2oaQuery * blockDim_x1 + ppaln] = '-';
                        outAlnCache[dp2oaQuerySSS * blockDim_x1 + ppaln] = ' ';
                        outAlnCache[dp2oaMiddle * blockDim_x1 + ppaln] = ' ';
                        gaps++;
                    }
                    outAlnCache[0 * blockDim_x1 + blockDim_x] = ppaln;
                    break;
                }

                __syncthreads();
                ppaln = outAlnCache[0 * blockDim_x1 + blockDim_x];
                if(ppaln < blockDim_x) break;

                // the buffer has filled; write the alignment fragment to gmem
                idts +=
                WriteAlignmentFragment<blockDim_x1>(pairset, qrydst, dbstrdst,
                    alnofff, dbalnlen, dbalnbeg, falnlen/* written */,
                    ppaln/* towrite */, ppaln/* tocheck */,
                    outAlnCache, b.alnsmem);

                // for outAlnCache is not overwritten before write to gmem is complete:
                __syncthreads();

                falnlen += ppaln;
                ppaln = 0;
            }// while(1)
        }// for(p = relpos...)
    }// for(relpos = threadIdx.x...)

    // write terminator 0
    if(threadIdx.x == 0 && ppaln < blockDim_x) {
        // the condition ppaln < blockDim_x ensured by the above inner loop
        for(int i = threadIdx.y; i < nTDP2OutputAlignmentSSS; i += CUDP_PRODUCTION_ALN_DIM_Y)
            outAlnCache[i * blockDim_x1 + ppaln] = 0;
    }

    __syncthreads();

    // write the last alignment fragment to gmem
    idts +=
    WriteAlignmentFragment<blockDim_x1>(pairset, qrydst, dbstrdst,
        alnofff, dbalnlen, dbalnbeg, falnlen/* written */,
        ppaln + (ppaln < blockDim_x)/* towrite */, ppaln/* tocheck */,
        outAlnCache, b.alnsmem);

    falnlen += ppaln;

    // write allignment statistics
    if(threadIdx.y == 0) {
        if(threadIdx.x == 0) {
            *(uint*)(outStsCache+dp2oadBegCoords) = bcrds;
            *(uint*)(outStsCache+dp2oadEndCoords) = ecrds;
            outStsCache[dp2oadAlnLength] = falnlen;
            outStsCache[dp2oadPstvs] = psts;
            outStsCache[dp2oadIdnts] = idts;
            outStsCache[dp2oadNGaps] = gaps;
        }

        __syncwarp();

        if(nTDP2OutputAlnDataPart1Beg <= threadIdx.x && threadIdx.x < nTDP2OutputAlnDataPart1End) {
            uint mloc = (qryndx * b.ndbCstrs + dbstrndx) * nTDP2OutputAlnData;
            b.alndatamem[mloc + threadIdx.x] = outStsCache[threadIdx.x];
        }
    }

}


// -------------------------------------------------------------------------------------------------------------------
// ProductionRegion: one block per (query, reference) cell. The reference residues within 8 A of a matched one (the
// matched positions as ProductionMatchToAlignment32x reads them; a shared bitmap, references up to CUDP_REGION_MAXLEN)
// and the region's contact autonomy a = internal / (internal + boundary) contacts (CA within 8 A, |i - j| > 2); written
// packed into dp2oadRegion as L_shell + min(a, 0.999) for the hits table's region TM (HitsTable::RegionTM)
__global__
void ProductionRegion(
    const PairsetId pairset,
    const Buffer b)
{
    const uint dbstrndx = blockIdx.x;
    const uint qryndx = blockIdx.y;
    enum {bmQRDST2, bmQRYNDX, bmRFNNDX};
    __shared__ float ri[3][CUDP_REGION_TILE], rj[3][CUDP_REGION_TILE];
    __shared__ int meta[8];
    __shared__ unsigned int inside[CUDP_REGION_MAXLEN / 32];
    __shared__ unsigned long long cin, cout;
    if(threadIdx.x == 0) {
        meta[6] = b.wrkmemaux[b.AuxIndex(qryndx, 0, 0) + tawmvConverged * b.ndbCstrs + dbstrndx];
        meta[7] = b.wrkmemaux[b.AuxIndex(qryndx, 0, 0) + tawmvNAlnPoss * b.ndbCstrs + dbstrndx];
        meta[0] = GetDbStrLength(pairset, dbstrndx);
        meta[1] = GetDbStrDst(pairset, dbstrndx);
        cin = 0ull; cout = 0ull;
    }
    __syncthreads();
    if(meta[6] & (CONVERGED_LOWTMSC_bitval)) return;
    const int dblen = meta[0], dbstrdst = meta[1], mtchlen = meta[7];
    const uint mloc = (qryndx * b.ndbCstrs + dbstrndx) * nTDP2OutputAlnData;
    if(dblen > CUDP_REGION_MAXLEN) {
        if(threadIdx.x == 0) b.alndatamem[mloc + dp2oadRegion] = (float)dblen + 0.999f;  // the whole reference
        return;
    }
    const int buflen = b.ndbCposs + b.dbxpad;
    const gtoff_t yoff1 = ((gtoff_t)qryndx * b.maxnsteps + 1/* sfragfct */) * buflen * nTDPAlignedPoss;
    for(int k = threadIdx.x; k < (dblen + 31) / 32; k += blockDim.x) inside[k] = 0u;
    __syncthreads();
    for(int i0 = 0; i0 < mtchlen; i0 += CUDP_REGION_TILE) {
        const int ni = min(CUDP_REGION_TILE, mtchlen - i0);
        __syncthreads();
        for(int k = threadIdx.x; k < ni; k += blockDim.x) {
            const int rp = (int)b.tmpdpalnpossbuffer[yoff1 + dbstrdst + i0 + k + bmRFNNDX * buflen];
            #pragma unroll
            for(int c = 0; c < 3; c++) ri[c][k] = GetDbStrCoord(pairset, c, dbstrdst + rp);
        }
        __syncthreads();
        for(int r = threadIdx.x; r < dblen; r += blockDim.x) {
            if(inside[r >> 5] & (1u << (r & 31))) continue;
            const float x = GetDbStrCoord(pairset, 0, dbstrdst + r), y = GetDbStrCoord(pairset, 1, dbstrdst + r),
                        z = GetDbStrCoord(pairset, 2, dbstrdst + r);
            for(int k = 0; k < ni; k++) {
                const float dx = x - ri[0][k], dy = y - ri[1][k], dz = z - ri[2][k];
                if(dx * dx + dy * dy + dz * dz <= 64.0f) { atomicOr(&inside[r >> 5], 1u << (r & 31)); break; }
            }
        }
    }
    __syncthreads();
    unsigned long long lin = 0ull, lout = 0ull;
    for(int i0 = 0; i0 < dblen; i0 += CUDP_REGION_TILE) {
        const int ni = min(CUDP_REGION_TILE, dblen - i0);
        __syncthreads();
        for(int k = threadIdx.x; k < ni; k += blockDim.x) {
            #pragma unroll
            for(int c = 0; c < 3; c++) ri[c][k] = GetDbStrCoord(pairset, c, dbstrdst + i0 + k);
        }
        for(int j0 = i0; j0 < dblen; j0 += CUDP_REGION_TILE) {
            const int nj = min(CUDP_REGION_TILE, dblen - j0);
            __syncthreads();
            for(int k = threadIdx.x; k < nj; k += blockDim.x) {
                #pragma unroll
                for(int c = 0; c < 3; c++) rj[c][k] = GetDbStrCoord(pairset, c, dbstrdst + j0 + k);
            }
            __syncthreads();
            for(int p = threadIdx.x; p < ni * nj; p += blockDim.x) {
                const int a = p / nj, c = p - a * nj;
                const int r1 = i0 + a, r2 = j0 + c;
                if(r2 - r1 <= 2) continue;
                const float dx = ri[0][a] - rj[0][c], dy = ri[1][a] - rj[1][c], dz = ri[2][a] - rj[2][c];
                if(dx * dx + dy * dy + dz * dz > 64.0f) continue;
                const bool in1 = inside[r1 >> 5] & (1u << (r1 & 31)), in2 = inside[r2 >> 5] & (1u << (r2 & 31));
                if(in1 && in2) lin++;
                else if(in1 || in2) lout++;
            }
        }
    }
    atomicAdd(&cin, lin);
    atomicAdd(&cout, lout);
    __syncthreads();
    if(threadIdx.x == 0) {
        int shell = 0;
        for(int k = 0; k < (dblen + 31) / 32; k++) shell += __popc(inside[k]);
        const double tot = (double)cin + (double)cout;
        const double a = tot > 0.0? (double)cin / tot: 1.0;
        b.alndatamem[mloc + dp2oadRegion] = (float)((shell > 0? shell: dblen) + (a < 0.999? a: 0.999));
    }
}
