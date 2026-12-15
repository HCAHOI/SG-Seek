// tile_dp: the one dynamic programming of sgseek, run tile by tile along the tile diagonals.

#ifndef __tile_dp_cuh__
#define __tile_dp_cuh__

#include <cuda_runtime.h>
#include "libmycu/culayout/cuconstant.cuh"
#include "libmympbase/mpdp/mpdpbase.h"

enum {tdpTrace, tdpScore, tdpLocal};
enum {tdpSup, tdpSupSS, tdpSS};

struct TileDP {
    unsigned int nqystrs, ndbCstrs, ndbCposs, dbxpad;
    unsigned int qystr1len, dbstr1len;// the longest query and reference: the tile grid
    // configurations run at once (blockIdx.z), each with its own transform and buffer rows
    unsigned int nconfigs;
    unsigned int ysteps;// buffer rows per query: 1, or maxnsteps when configurations run at once
    // the pair's transform: tfm[((q * tfmsteps + tfmstep + c) * ndbCstrs + r) * nTTranformMatrix]
    unsigned int tfmsteps, tfmstep;

    unsigned int auxsteps, convstep;
    int conv0mask, convmask;
    float gapcost, ssweight;
    const float* tfm;
    const float* aux;
    float* diag;// the two diagonals of the tiles' right edges
    float* bot;// the tiles' bottom rows
    char* btck;// the traceback matrix (tdpTrace, tdpLocal)
};


TileDP TileDPOf(const Buffer& b, const float* tfm);

// all tile diagonals of one DP over the portion, in stream order
template<int MODE, int SCORE, bool GAP0, int D02IND>
void RunTileDP(PairsetId pairset, const TileDP& a, cudaStream_t stream);

#endif// __tile_dp_cuh__
