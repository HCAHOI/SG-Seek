// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2023 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#ifndef __covariancebase_h__
#define __covariancebase_h__

#include "libutil/cnsts.h"
#include "libutil/CLOptions.h"
#include "libmycu/cucom/cudef.h"
#include "libmycu/cucom/cutemplates.h"

// GetFragStepSize_frg_medium: get the step size of the superposition search's fragments, dependent upon structure
// lengths (the medium depth); length, structure length;
__HDINLINE__
int GetFragStepSize_frg_medium(int length)
{
    if(length > 250) return 45;
    if(length > 200) return 35;
    if(length > 150) return 25;
    int leno3 = myhdmax(1, (int)((float)length * oneTHIRDf));
    if(leno3 < 15) return leno3;
    return 15;
}
// GetNAlnPoss_frg
__HDINLINE__
int GetNAlnPoss_frg(
    int qrylen, int dbstrlen,
    int /* qrypos */, int /* rfnpos */,
    int /* arg1 */, int /* arg2 */, int arg3,
    const int startapproachstruct = 0)
{
    const int minlen = myhdmin(qrylen, dbstrlen);
    const int minleno2 = (minlen >> 1);

    if(startapproachstruct) return myhdmin(startapproachstruct/* 64/128 */, minleno2);

    if(arg3 == 0) {
        int leno3 = myhdmax(1, (int)((float)minlen * oneTHIRDf));
        return myhdmin(20, leno3);
    }

    // arg3 == 1
    return myhdmin(100, minleno2);
}


#endif// __covariancebase_h__
