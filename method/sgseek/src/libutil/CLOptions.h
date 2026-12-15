// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2026 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#ifndef __CLOptions__
#define __CLOptions__

#include <string>
#include "preproc.h"
#include "libgenp/gdats/PM2DVectorFields.h"

// the start rule for nucleic acids upon the local alignment rule (custages/covariance.cu)
#define START_RULE_NA 128

// the OPER argument in the following macro represents operator along with operand, e.g., `*0.01'.
#define DECLAREOPTION( NAME, TYPE, TYPECAST, OPER ) \
  extern TYPE val##NAME##_; \
  static inline TYPECAST Get##NAME() { return (TYPECAST)val##NAME##_ OPER; } \
  ; // void Read##NAME();

#define CLDECLAREOPTION( NAME, TYPE, TYPECAST, OPER ) \
    DECLAREOPTION( NAME, TYPE, TYPECAST, OPER ); \
    void AssignCLOpt##NAME( TYPE );

#define CLOPTASSIGN( NAME, VALUE ) \
    CLOptions::AssignCLOpt##NAME( VALUE );

// command-line options
namespace CLOptions {
enum TCSuperpRefinement {
    csrLogSearch,
    csrCoarseSearch,
    csrOneSearch,
    csrFullSearch,
    csrFullASearch,
    csrnCSuperpRefinement
};

static inline float GetO_S() { return 0.0f; }
static inline int GetO_NO_DELETIONS() { return 0; }
static inline int GetC_REFINEMENT() { return csrCoarseSearch; }
// the superposition search's local alignment: gap cost, start rule (local alignment, 64), the trigger (%), the window
// and the branches
static inline float GetC_GapCost() { return -1.2f; }
static inline int GetC_StartRuleValue() { return 64; }
static inline int GetC_TRIGGER() { return 50; }
static inline int GetC_WINDOW() { return 256; }
static inline int GetC_NBRANCHES() { return 5; }
CLDECLAREOPTION( C_COARSEREFINE, int, int, );
CLDECLAREOPTION( C_REGIONTM, int, int, );
CLDECLAREOPTION( C_CONVERGENCE, int, int, );
// the refinement as the soft search: its iterations (0: the fragment grids) and starts (--soft-refinement, --soft-starts)
CLDECLAREOPTION( C_SOFTREFINE, int, int, );
CLDECLAREOPTION( C_SOFTSTARTS, int, int, );
// a device launch holds one query's fields (--launch-per-query)
CLDECLAREOPTION( C_LAUNCHPERQUERY, int, int, );

CLDECLAREOPTION( DEV_QRS_PER_PORTION, int, int, );
CLDECLAREOPTION( DEV_QRES_PER_PORTION, int, int, );
static inline int GetDEV_MAXRLEN() { return 4000; }
static inline int GetDEV_MAXALN() { return 0; }
static inline int GetDEV_MINRLEN() { return 3; }

static inline std::string GetDEV_N() { return "1"; }
static inline int GetDEV_MEM() { return -1; }
static inline int GetDEV_EXPCT_DBPROLEN() { return 50; }
static inline float GetDEV_PASS2MEMP() { return 10 * 0.01f; }

}// namespace CLOptions

#endif// __CLOptions__
