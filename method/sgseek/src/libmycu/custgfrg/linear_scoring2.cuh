// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2026 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#ifndef __linear_scoring2_cuh__
#define __linear_scoring2_cuh__

#include "libutil/macros.h"
#include "libgenp/gproc/gproc.h"
#include "libgenp/gdats/PM2DVectorFields.h"
#include "libmycu/cucom/cucommon.h"
#include "libmycu/cuproc/cuprocconf.h"
#include "libmycu/custages/fragment.cuh"
#include "libmycu/custages/fields.cuh"


// ProduceAlignmentUsingDynamicIndex2: same as ProduceAlignmentUsingIndex2 except that the alignments are produced using
// dynamically selected index
template<int SECSTRFILT, int NANOSS = 0>
__global__
void ProduceAlignmentUsingDynamicIndex2(
    const PairsetId pairset,
    const int stacksize,
    const bool WRTNDX,
    const int windowsize,
    const int startapproachstruct,
    const Buffer b,
    const int qryfragfct,
    const int rfnfragfct);


#endif// __linear_scoring2_cuh__
