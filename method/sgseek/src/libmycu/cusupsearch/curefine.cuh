// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2023 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#ifndef __curefine_h__
#define __curefine_h__

#include <map>

#include "libutil/macros.h"
#include "libmycu/cucom/cugraphs.cuh"
#include "libmycu/cusupsearch/cusupsearch.cuh"

// class refine for implementing structure comparison at the refinement
class refine: public supsearch {
public:
    template<bool GAP0, bool USESS, int D02IND>
    static void run_refine(
        const Buffer& b,
        std::map<CGKey,MyCuGraph>& stgraphs,
        const bool check_for_low_scores,
        const float scorethld,
        const int maxndpiters);

protected:
    template<bool GAP0, bool USESS, int D02IND>
    static void refine_dpss_align(const Buffer& b);

private:
};


#endif// __curefine_h__
