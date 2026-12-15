// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2023 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#ifndef __covariance_refn_cuh__
#define __covariance_refn_cuh__

#include "libutil/macros.h"
#include "libgenp/gproc/gproc.h"
#include "libgenp/gdats/PM2DVectorFields.h"
#include "libmycu/cucom/cucommon.h"
#include "libmycu/cuproc/cuprocconf.h"
#include "libmycu/custages/fragment.cuh"
#include "libmycu/custages/stagecnsts.cuh"
#include "libmycu/custages/covariance.cuh"


// private constants for kernel InitCopyCheckConvergence64Refined
enum {
    covrfnccrLength,
    covrfnccrPosition,
    covrfnccrFragNdx,
    covrfnccrFragPos,
    covrfnccrTotal
};

// template values for kernel InitCopyCheckConvergence64Refined


#endif// __covariance_refn_cuh__
