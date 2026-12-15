// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2023 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#ifndef __mpdpbase_h__
#define __mpdpbase_h__

#include "libmycu/cucom/cudef.h"


// default coordinate value for query NOTE: use integer values: a macro will convert them to FP numbers
#define CUDP_DEFCOORD_QRY 99999
#define CUDP_DEFCOORD_QRY_cmp 99990.0f
// default coordinate value for reference
#define CUDP_DEFCOORD_RFN -99999
#define CUDP_DEFCOORD_RFN_cmp -99990.0f

// indicator values for calculating constant d02: D02IND_SEARCH, value for general search; D02IND_DPSCAN, value for scan
// by DP;
#define D02IND_SEARCH 0
#define D02IND_DPSCAN 1

// GetMaqxNoIterations
__DINLINE__
int GetMaqxNoIterations(
    int x, int y,
    int qrylen, int dbstrlen,
    int tilelen)
{
    x = dbstrlen - x;
    if(x <= 0) return 0;
    y -= qrylen-1;// NOTE
    if(0 < y) x -= y;
    if(x <= 0) return 0;
    if(tilelen <= x) return tilelen;
    return x;
}


#endif// __mpdpbase_h__
