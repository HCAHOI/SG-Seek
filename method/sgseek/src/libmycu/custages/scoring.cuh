// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2023 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#ifndef __scoring_cuh__
#define __scoring_cuh__

#include "libmympbase/mpstages/scoringbase.h"
#include "covariance.cuh"
#include "transform.cuh"


// InitWithTypeCompatibility: initialize all scores and set convergence flag for incompatible types;
__global__ void InitWithTypeCompatibility(
    const PairsetId pairset,
    const Buffer b);

// InitScores: initialize best and current scores to 0; INITOPT, template parameter controlling which scores are to be
// initialized, see above;
template<int INITOPT>
__global__ void InitScores(
    const Buffer b,
    const uint minfraglen,
    const bool checkfragos);

// SaveLastScore0: save last calculated score;
__global__ void SaveLastScore0(
    const Buffer b);

// SaveBestScoreAmongBests: save best score along with query and reference positions by considering all partial best
// scores calculated over all fragment factors; write it to the location of fragment factor 0;
__global__ void SaveBestScoreAmongBests(
    const Buffer b,
    const uint effnsteps);

// CheckScoreConvergence: check whether the score of the last two procedures converged, i.e., the difference is small;
__global__ void CheckScoreConvergence(
    const Buffer b);


// SaveBestScoreAndTM: save best scores along with transformation matrices;
template<bool WRITEFRAGINFO>
__global__
void SaveBestScoreAndTM(
    const Buffer b,
    const int sfragstep);


// SaveBestScoreAndTMAmongBests: save best scores with transformation matrices by considering all partial best scores
// calculated over all fragment factors; write it to the location of fragment factor 0;
template<
    bool WRITEFRAGINFO,
    bool GRANDUPDATE = true,
    bool FORCEWRITEFRAGINFO = false,
    int SECONDARYUPDATE = SECONDARYUPDATE_NOUPDATE>
__global__
void SaveBestScoreAndTMAmongBests(
    const uint ndbCstrs,
    const uint maxnsteps,
    const uint effnsteps,
    float* __restrict__ wrkmemtmibest,
    float* __restrict__ tfmmem,
    float* __restrict__ wrkmemaux,
    float* __restrict__ wrkmemtmibest2nd = NULL
);

// ProductionSaveBestScoresAndTMAmongBests: save best scores and respective transformation matrices by considering all
// partial best scores calculated over all fragment factors; production version;
template<bool WRITEFRAGINFO, bool CONDITIONAL>
__global__
void ProductionSaveBestScoresAndTMAmongBests(
    const PairsetId pairset,
    const Buffer b,
    const uint effnsteps);


// SaveTopNScoresAndTMsAmongBests: save top N scores and respective transformation matrices by considering all partial
// best scores calculated over all fragment factors;
__global__ void SaveTopNScoresAndTMsAmongBests(
    const Buffer b);


// SortBestDPscoresAndTMsAmongDPswifts: sort best DP scores and then save them along with respective transformation
// matrices by considering all partial DP swift scores calculated over all fragment factors;
__global__ void SortBestDPscoresAndTMsAmongDPswifts(
    const PairsetId pairset,
    const uint nbranches,
    const Buffer b,
    float* __restrict__ wrkmemtmtarget);


// UpdateOneAlnPosScore
template<int SAVEPOS, int CHCKDST>
__device__ __forceinline__
float UpdateOneAlnPosScore(const PairsetId pairset,
    float d02, float d82,
    int qrypos, int rfnpos, gtoff_t scrpos,
    const float* __restrict__ tfm,
    float* __restrict__ scv,
    float* __restrict__ tmpdpdiagbuffers)
{
    float qx = GetQueryCoord<pmv2DX>(pairset, qrypos);
    float qy = GetQueryCoord<pmv2DY>(pairset, qrypos);
    float qz = GetQueryCoord<pmv2DZ>(pairset, qrypos);

    float rx = GetDbStrCoord<pmv2DX>(pairset, rfnpos);
    float ry = GetDbStrCoord<pmv2DY>(pairset, rfnpos);
    float rz = GetDbStrCoord<pmv2DZ>(pairset, rfnpos);

    float dst = transform_and_distance2(tfm, qx, qy, qz,  rx, ry, rz);

    constexpr int reduce = (CHCKDST == CHCKDST_CHECK)? 0: 1;

    if(reduce || dst <= d82)
        // calculate score
        scv[threadIdx.x] += GetPairScore(d02, dst);

    if(SAVEPOS == SAVEPOS_SAVE)
        tmpdpdiagbuffers[scrpos] = dst;

    return dst;
}


#endif// __scoring_cuh__
