// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2023 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#ifndef __cusupsearch_h__
#define __cusupsearch_h__

#include <map>

#include "libutil/macros.h"
#include "libmycu/cucom/cugraphs.cuh"
#include "libmycu/custages/scoring.cuh"

// constants defining the type of refinement: initial call, initial call on aligned positions, and iterative refinement
// involving DP:
enum {
    stg1REFINE_INITIAL,
    stg1REFINE_INITIAL_DP,
    stg1REFINE_ITERATIVE_DP,
};

// class supsearch for implementing structure comparison at the superposition search
class supsearch {
public:
    static void preinitialize1(const Buffer& b);

    static void run_supsearch(
        const Buffer& b,
        std::map<CGKey,MyCuGraph>& stgraphs,
        const int maxndpiters,
        const float scorethld);

    // {{ DP
    template<bool GAP0>
    static void RunDP(const Buffer& b, const float gapcost);
    // }}

protected:


    template<
        bool CONDITIONAL,
        int SECONDARYUPDATE = SECONDARYUPDATE_NOUPDATE>
    static void supsearch_refinefrag(
        const Buffer& b,
        std::map<CGKey,MyCuGraph>& stgraphs,
        const int fragbydp,
        const int nmaxconvit);

public:
    template<
        bool GAP0,
        bool WRKMEMTM1 = false>
    static void supsearch_dprefine(
        const Buffer& b,
        std::map<CGKey,MyCuGraph>& stgraphs,
        const int maxndpiters);

private:

    template<bool CONDITIONAL, int SECONDARYUPDATE>
    static void supsearch_refinefrag_helper2(
        const Buffer& b,
        const int fragbydp,
        const int nmaxconvit);


};


#endif// __cusupsearch_h__
