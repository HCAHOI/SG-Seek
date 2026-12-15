// tile_dp: see tile_dp.cuh.

#include "libutil/macros.h"
#include "libgenp/gproc/gproc.h"
#include "libgenp/gproc/dputils.h"
#include "libgenp/gdats/PM2DVectorFields.h"
#include "libmycu/cucom/cucommon.h"
#include "libmycu/cuproc/cuprocconf.h"
#include "libmycu/culayout/cuconstant.cuh"
#include "libmycu/custages/stagecnsts.cuh"
#include "libmycu/custages/transform.cuh"
#include "libmycu/custages/scoring.cuh"
#include "libmycu/custages/fields.cuh"
#include "libmympbase/mpdp/mpdpbase.h"
#include "tile_dp.cuh"
#include "tile_dp_counters.h"

static_assert(nTDPDiagScoreSubsections == 1, "one score per cell");

#ifdef TILE_DP_COUNTERS
__device__ unsigned long long tdpCounters[3][tdpcN];
// a block's count, by its first thread
#define TDP_COUNT_BLOCK(k, n) do { if(threadIdx.x == 0) atomicAdd(&tdpCounters[MODE][k], (unsigned long long)(n)); } while(0)
#else
#define TDP_COUNT_BLOCK(k, n) do {} while(0)
#endif
static_assert(CUDP_SWFT_2DCACHE_DIM_D == CUDP_2DCACHE_DIM_D && CUDP_2DCACHE_DIM_X == CUDP_2DCACHE_DIM_D,
    "one square tile for every DP");

// The tile is square, D = CUDP_2DCACHE_DIM_D, and thread t holds query row y - t of it.
template<int MODE, int SCORE, bool GAP0, int D02IND>
__global__
void tile_dp(const PairsetId pairset, const uint tilediagnum, const TileDP a)
{
    constexpr int D = CUDP_2DCACHE_DIM_D, DDIM = D + 1;
    constexpr bool SUP = (SCORE != tdpSS), SS = (SCORE != tdpSup), TRACE = (MODE != tdpScore);
    __shared__ float diag1Cache[DDIM], diag2Cache[DDIM], bottmCache[D];
    __shared__ float rfnCoords[SUP? pmv2DNoElems * 2 * D: 1];
    __shared__ char rfnSS[SS? 2 * D + 1: 1];
    __shared__ float tfmCache[nTTranformMatrix];
    __shared__ int ints[5];// lengths and distances; the stop flag
    __shared__ char btckCache[TRACE? D: 1][D + 1];
    const int t = threadIdx.x;

    // the pair (q, r) and its configuration c
    const uint r = blockIdx.y, c = blockIdx.z / a.nqystrs, q = blockIdx.z - c * a.nqystrs;
    TDP_COUNT_BLOCK(tdpcBlocks, 1);
    if(r >= a.ndbCstrs) { TDP_COUNT_BLOCK(tdpcRows, 1); return; }

    if(t == 0) {
        const uint s0 = (q * a.auxsteps + 0) * nTAuxWorkingMemoryVars + tawmvConverged;
        const uint s1 = (q * a.auxsteps + a.convstep + c) * nTAuxWorkingMemoryVars + tawmvConverged;
        ints[4] = ((int)(a.aux[s0 * a.ndbCstrs + r]) & a.conv0mask) |
                  ((int)(a.aux[s1 * a.ndbCstrs + r]) & a.convmask);
    }
    // NOTE: pps2DLen and pps2DDist are adjacent (PM2DVectorFields.h)
    if(t < 2) {
        GetDbStrLenDst(pairset, r, ints);
        GetQueryLenDst(pairset, PQ(pairset, q, r), ints + 2);
    }
    __syncthreads();
    if(ints[4]) { TDP_COUNT_BLOCK(tdpcConverged, 1); return; }// all threads leave a converged pair
    const int dbstrlen = ints[0], qrylen = ints[2];
    const uint dbstrdst = ints[1], qrydst = ints[3];

    // the tile's bottom-left corner
    const uint lastydiagnum = ((qrylen-1) >> CUDP_2DCACHE_DIM_D_LOG2) * 2;
    int x, y;
    if(tilediagnum <= lastydiagnum) {
        x = (2*blockIdx.x - (!(tilediagnum & 1))) * D;
        y = ((tilediagnum>>1) + 1 - blockIdx.x) * D - 1;
    } else {
        x = (2*blockIdx.x + (tilediagnum-lastydiagnum-1)) * D;
        y = ((lastydiagnum>>1) + 1 - blockIdx.x) * D - 1;
    }
    const int ilim = GetMaqxNoIterations(x, y, qrylen, dbstrlen, D);
    if(y < 0 || qrylen <= (y+1 - D) || dbstrlen <= x || ilim < 1) { TDP_COUNT_BLOCK(tdpcOutside, 1); return; }
    TDP_COUNT_BLOCK(tdpcWorking, 1);
    TDP_COUNT_BLOCK(tdpcLaneSteps, ilim * D);

    // this thread's query position, and the references positions it passes (two tile widths)
    gtoff_t qpos = (gtoff_t)y - (gtoff_t)t;
    x += t;
    const bool qin = (0 <= qpos && qpos < qrylen);
#ifdef TILE_DP_COUNTERS
    {   // this thread's cells: its row, the columns x .. x+ilim-1 inside the reference
        const int cells = qin? max(0, min(ilim, dbstrlen - x) - max(0, -x)): 0;
        const unsigned int warp = __reduce_add_sync(0xffffffffu, (unsigned int)cells);
        if((threadIdx.x & 31) == 0) atomicAdd(&tdpCounters[MODE][tdpcCells], (unsigned long long)warp);
    }
#endif
    const int dbpos = x + dbstrdst;
    const int dblen = a.ndbCposs + a.dbxpad;
    const gtoff_t yofff = ((gtoff_t)q * a.ysteps + c) * dblen;
    float qx = CUDP_DEFCOORD_QRY, qy = CUDP_DEFCOORD_QRY, qz = CUDP_DEFCOORD_QRY;
    char qss = pmvLOOP;
    if(SUP && qin) {
        qx = GetQueryCoord<pmv2DX>(pairset, qpos + qrydst);
        qy = GetQueryCoord<pmv2DY>(pairset, qpos + qrydst);
        qz = GetQueryCoord<pmv2DZ>(pairset, qpos + qrydst);
    }
    if(SS && qin) qss = GetQuerySS(pairset, qpos + qrydst);
    #pragma unroll
    for(int h = 0; h < 2*D; h += D) {
        const bool rin = (0 <= x+h && x+h < dbstrlen);
        if(SUP) {
            rfnCoords[pmv2DNoElems * (t+h) + pmv2DX] = rin? GetDbStrCoord<pmv2DX>(pairset, dbpos + h): (float)CUDP_DEFCOORD_RFN;
            rfnCoords[pmv2DNoElems * (t+h) + pmv2DY] = rin? GetDbStrCoord<pmv2DY>(pairset, dbpos + h): (float)CUDP_DEFCOORD_RFN;
            rfnCoords[pmv2DNoElems * (t+h) + pmv2DZ] = rin? GetDbStrCoord<pmv2DZ>(pairset, dbpos + h): (float)CUDP_DEFCOORD_RFN;
        }
        if(SS) rfnSS[t+h] = rin? GetDbStrSS(pairset, dbpos + h): 0;
    }

    // the two diagonals left of the tile and the row above it, written by the tiles there
    const gtoff_t doffs = nTDPDiagScoreSections * yofff, boffs = nTDPBottomScoreSections * yofff;
    const bool lin = (0 <= x-1 && x-1 < dbstrlen);
    diag1Cache[t] = lin? a.diag[doffs + dbpos-1]: 0.0f;
    diag2Cache[t+1] = lin? a.diag[doffs + dpdssDiag2 * dblen + dbpos-1]: 0.0f;
    bottmCache[t] = (D <= y && 0 <= x+D-1 && x+D-1 < dbstrlen)? a.bot[boffs + dbpos+D-1]: 0.0f;

    if(SUP && t < nTTranformMatrix)
        tfmCache[t] = a.tfm[((q * a.tfmsteps + a.tfmstep + c) * a.ndbCstrs + r) * nTTranformMatrix + t];
    __syncthreads();

    float d02 = 0.0f;
    if(SUP) {
        if(qin) transform_point(tfmCache, qx, qy, qz);
        d02 = (D02IND == D02IND_DPSCAN)? GetD02_dpscan(qrylen, dbstrlen): GetD02(qrylen, dbstrlen);
    }

    // LEFT is the cell this thread wrote last iteration and DIAG the one it read as UP, so only UP crosses threads and
    // one barrier an iteration orders the loop
    float *pdiag1 = diag1Cache, *pdiag2 = diag2Cache;
    float myPrev = pdiag1[t];
    float diagCarry = pdiag2[t+1];
    // thread t+1 overwrites pdiag2[t+1] in its first iteration
    __syncthreads();

    for(int i = 0; i < ilim; i++)
    {
        // the tile's top row comes from the tile above; the same thread reads it back
        if(t+1 == D) pdiag1[t+1] = bottmCache[i];

        float val1 = 0.0f, val2;
        if(SUP) {
            const float rx = rfnCoords[pmv2DNoElems * (t+i) + pmv2DX];
            if(qx < CUDP_DEFCOORD_QRY_cmp && CUDP_DEFCOORD_RFN_cmp < rx) {
                val1 = distance2(qx, qy, qz, rx,
                    rfnCoords[pmv2DNoElems * (t+i) + pmv2DY], rfnCoords[pmv2DNoElems * (t+i) + pmv2DZ]);
                val1 = GetPairScore(d02, val1);
            }
            if(SS) val1 += (float)(qss == rfnSS[t+i]) * a.ssweight;
        } else
            val1 = (float)((qss == rfnSS[t+i]) * 2) - 1.0f;

        const float up = pdiag1[t+1];
        int btck = dpbtckDIAG;
        if(MODE == tdpLocal) {
            val1 += diagCarry;
            if(val1 < 0.0f) {val1 = 0.0f; btck = dpbtckSTOP;}
            val2 = myPrev + a.gapcost;
            if(val1 < val2) {val1 = val2; btck = dpbtckLEFT;}
            val2 = up + a.gapcost;
            if(val1 < val2) {val1 = val2; btck = dpbtckUP;}
            myPrev = val1;
            btckCache[t][i] = (char)((((unsigned int)val1) & 0xfc) | btck);
        } else {
            // gap extension costs 0: a diagonal move is kept negated, so a gap after it pays the opening
            val1 += GAP0? diagCarry: fabsf(diagCarry);
            val2 = myPrev;
            if(!GAP0 && val2 < 0.0f) val2 = a.gapcost - val2;
            myhdmaxassgn(val1, val2, btck, (int)dpbtckLEFT);
            val2 = up;
            if(!GAP0 && val2 < 0.0f) val2 = a.gapcost - val2;
            myhdmaxassgn(val1, val2, btck, (int)dpbtckUP);
            myPrev = (GAP0 || btck != dpbtckDIAG)? val1: -val1;
            if(TRACE) btckCache[t][i] = btck;
        }
        pdiag2[t] = myPrev;
        diagCarry = up;
        myhdswap(pdiag1, pdiag2);
        __syncthreads();
        // published after the barrier: thread D-1 read this field before it
        if(t == 0) bottmCache[i] = myPrev;
    }
    __syncthreads();

    // the right edge for the tile to the right; scores only: the pair's last cell lands at the reference's last
    // position, so the row-end reads the alignment score
    int shft = D-1;
    if(MODE == tdpScore && qrylen <= y+1 && ilim < D) shft = ilim - 1;
    if(0 <= x+shft && x+shft < dbstrlen) {
        a.diag[doffs + dbpos+shft] = pdiag1[t];
        a.diag[doffs + dpdssDiag2 * dblen + dbpos+shft] = pdiag2[t+1];
    }
    // the bottom row for the tile below
    if(0 <= x && x < dbstrlen) a.bot[boffs + dbpos] = bottmCache[t];

    if(TRACE) {
        #pragma unroll 8
        for(int i = 0; i < D; i++)
            if(0 <= y-i && y-i < qrylen && 0 <= x+i && x+i < dbstrlen)
                a.btck[(BtckRow(pairset, qrydst) + (y-i)) * dblen + i + dbpos] = btckCache[i][t];
    }
}

#ifdef TILE_DP_COUNTERS
void TakeTileDPCounters(unsigned long long out[3][tdpcN])
{
    MYCUDACHECK(cudaDeviceSynchronize());
    MYCUDACHECK(cudaMemcpyFromSymbol(out, tdpCounters, sizeof(tdpCounters)));
    static const unsigned long long zeros[3][tdpcN] = {};
    MYCUDACHECK(cudaMemcpyToSymbol(tdpCounters, zeros, sizeof(zeros)));
}
#endif


TileDP TileDPOf(const Buffer& b, const float* tfm)
{
    TileDP a{};
    a.nqystrs = b.nqystrs; a.ndbCstrs = b.ndbCstrs; a.ndbCposs = b.ndbCposs; a.dbxpad = b.dbxpad;
    a.qystr1len = b.qystr1len; a.dbstr1len = b.dbstr1len;
    a.nconfigs = 1; a.ysteps = 1;
    a.tfmsteps = b.maxnsteps; a.auxsteps = b.maxnsteps;
    a.conv0mask = CONVERGED_LOWTMSC_bitval;
    a.tfm = tfm; a.aux = b.wrkmemaux; a.diag = b.tmpdpdiagbuffers; a.bot = b.tmpdpbotbuffer; a.btck = b.btckdata;
    return a;
}

template<int MODE, int SCORE, bool GAP0, int D02IND>
void RunTileDP(PairsetId pairset, const TileDP& a, cudaStream_t stream)
{
    constexpr int D = CUDP_2DCACHE_DIM_D;
    const dim3 nblcks(GetMaxTileDiagonalElems(a.dbstr1len, a.qystr1len, D, D), a.ndbCstrs, a.nqystrs * a.nconfigs);
    // tiles of a diagonal share a corner, so (l-1)/D diagonals more than the edge-sharing count
    const uint ntilediags = (a.dbstr1len + a.qystr1len + D-1) / D + (a.qystr1len - 1) / D;
    // the blocks of diagonal d that can hold a tile of any pair (the kernel's corner, y >= 0 and x < dbstrlen)
    const int lastyd = (int)(((a.qystr1len - 1) >> CUDP_2DCACHE_DIM_D_LOG2) * 2);
    const int rtiles = (int)((a.dbstr1len + D - 1) / D);
    for(uint d = 0; d < ntilediags; d++) {
        int nx = mymin((int)nblcks.x, (int)(d >> 1) + 1);
        if(lastyd < (int)d) nx = mymin(nx, mymax(0, (rtiles + lastyd - (int)d) / 2) + 1);
        const dim3 nblcksd(mymax(nx, 1), nblcks.y, nblcks.z);
        tile_dp<MODE,SCORE,GAP0,D02IND><<<nblcksd,D,0,stream>>>(pairset, d, a);
        MYCUDACHECKLAST;
    }
}

#define INSTANTIATE_RunTileDP(MODE,SCORE,GAP0,D02IND) \
    template void RunTileDP<MODE,SCORE,GAP0,D02IND>(PairsetId, const TileDP&, cudaStream_t);
INSTANTIATE_RunTileDP(tdpTrace,tdpSup,false,D02IND_SEARCH)
INSTANTIATE_RunTileDP(tdpTrace,tdpSup,true,D02IND_SEARCH)
INSTANTIATE_RunTileDP(tdpTrace,tdpSupSS,false,D02IND_DPSCAN)
INSTANTIATE_RunTileDP(tdpScore,tdpSup,true,D02IND_SEARCH)
INSTANTIATE_RunTileDP(tdpLocal,tdpSS,false,D02IND_SEARCH)
