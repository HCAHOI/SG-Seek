// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2023 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#ifndef __cusupsearch_fin_h__
#define __cusupsearch_fin_h__

#include "libutil/macros.h"
#include "libmycu/cusupsearch/cusupsearch.cuh"

// class stagefin for implementing final alignment refinement for output
class supsearchfin: public supsearch {
public:
    static void run_supsearchfin(
        const Buffer& b,
        const float d2equiv,
        const float scorethld);

protected:
    static void supsearchfin_align(
        const Buffer& b,
        const bool constrainedbtck);


private:
};


#endif// __cusupsearch_fin_h__
