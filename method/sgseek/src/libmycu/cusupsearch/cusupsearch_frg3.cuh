// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2023 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#ifndef __cusupsearch_frg3_h__
#define __cusupsearch_frg3_h__

#include <map>

#include "libutil/macros.h"
#include "libmycu/cucom/cugraphs.cuh"
#include "libmycu/cusupsearch/cusupsearch.cuh"

// class stagefrg for implementing structure comparison by exhaustive fragment matching; serves for finding most
// favorable initial superposition state for further refinement
class supsearchfrg3: public supsearch {
public:
    static void run_supsearchfrg3(
        const Buffer& b,
        std::map<CGKey,MyCuGraph>& stgraphs,
        const int maxndpiters,
        const float scorethld);

protected:


    static void supsearchfrg3_score_based_on_fragmatching3_helper(
        const Buffer& b,
        const int napiterations,
        const bool scoreachiteration,
        const float thrsimilarityperc,
        const float thrscorefactor,
        const int maxfraglen,
        const int qryfragfct,
        const int rfnfragfct,
        const int fragndx,
        const uint actualnsteps,
        const char* __restrict__ dpscoremtx);

private:


    static void supsearchfrg3_fragmatching3_superposition3(
        const Buffer& b,
        const bool reversetfms,

        const dim3& nblcks_init,
        const dim3& nthrds_init,
        const dim3& nblcks_ccmtx,
        const dim3& nthrds_ccmtx,
        const dim3& nblcks_copyto,
        const dim3& nthrds_copyto,
        const dim3& nblcks_copyfrom,
        const dim3& nthrds_copyfrom,
        const dim3& nblcks_tfm,
        const dim3& nthrds_tfm);


};


#endif// __cusupsearch_frg3_h__
