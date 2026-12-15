// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2026 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

// #include <math.h>
#include <cmath>
#include <stdio.h>
#include <stdlib.h>
#include <errno.h>

#include <string>

#include "mybase.h"
#include "libgenp/gdats/PM2DVectorFields.h"
#include "CLOptions.h"

using namespace CLOptions;

// MACROs
#define CLDEFINEASSIGNMENT( NAME, TYPE, DEFVALUE, COND, OPTNAME ) \
  TYPE CLOptions::val##NAME##_ = DEFVALUE; \
  void CLOptions::AssignCLOpt##NAME( TYPE newvalue ) { \
    TYPE value = newvalue; \
    if(!( COND )) \
        throw MYRUNTIME_ERROR(("Invalid command-line option " TOSTR(OPTNAME))); \
    val##NAME##_ = value; \
  }

// command-line options for the main program
CLDEFINEASSIGNMENT( C_COARSEREFINE, int, 1, value==0 || value==1, --coarse-refine);
CLDEFINEASSIGNMENT( C_REGIONTM, int, 0, value==0 || value==1, --rank-region-tm);
CLDEFINEASSIGNMENT( C_CONVERGENCE, int, 1, value>=1 && value<=30, --convergence);
CLDEFINEASSIGNMENT( C_SOFTREFINE, int, 0, value>=0 && value<=30, --soft-refinement);
CLDEFINEASSIGNMENT( C_SOFTSTARTS, int, 3, value>=1 && value<=7, --soft-starts);
CLDEFINEASSIGNMENT( C_LAUNCHPERQUERY, int, 0, value==0 || value==1, --launch-per-query);

CLDEFINEASSIGNMENT( DEV_QRS_PER_PORTION, int, 0, value>=0 && value<=65535, --dev-queries-per-portion)
CLDEFINEASSIGNMENT( DEV_QRES_PER_PORTION, int, 4000, value>=100 && value<=50000, --dev-queries-total-length-per-portion)

// command-line options for accompanying programs
