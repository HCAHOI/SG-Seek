// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2026 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#ifndef __local_similarity02_h__
#define __local_similarity02_h__

// CalcLocalSimilarity2_frg2: calculate provisional local similarity during extensive fragment-based search of optimal
// superpositions;
__global__ void CalcLocalSimilarity2_frg2(
    const PairsetId pairset,
    const float thrsimilarityperc,
    const int startapproachstruct,
    const Buffer b,
    int qryfragfct,
    int rfnfragfct,
    int fragndx,
    const char* __restrict__ dpscoremtx);

#endif// __local_similarity02_h__
