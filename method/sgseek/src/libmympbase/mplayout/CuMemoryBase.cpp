// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2023 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#include "libutil/mybase.h"

#include <cmath>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <string>

#include "libutil/CLOptions.h"

#include "libmycu/cucom/cudef.h"
#include "CuMemoryBase.h"

// constructor
CuMemoryBase::CuMemoryBase(
    size_t deviceallocsize,
    int nbuffers)
:
    deviceallocsize_(deviceallocsize),
    nbuffers_(nbuffers),
    curmaxdbpos_(0UL),
    curmaxndbstrs_(0UL),
    curmaxdbposspass2_(0UL),
    curmaxdbstrspass2_(0UL)
{
    MYMSG("CuMemoryBase::CuMemoryBase", 4);

    if(nbuffers_ < 1 || kMaxBuffers < nbuffers_)
        throw MYRUNTIME_ERROR(
        "CuMemoryBase::CuMemoryBase: Invalid number of buffers.");
    memset(portionshift_, 0, sizeof(portionshift_));
    memset(resultshift_, 0, sizeof(resultshift_));
    memset(sz_arenasections_, 0, sizeof(sz_arenasections_));
}

// obligate initialization
void CuMemoryBase::Initialize()
{
    if(deviceallocsize_)
    {
        const size_t cszalnment = GetMemAlignment();

        AllocateArena();

        size_t arenaaligned = ALIGN_UP((size_t)GetArena(), cszalnment);
        // ddsEndOfConstantData is ddsEndOfPadding (no constant data)
        sz_arenasections_[ddsEndOfPadding] = arenaaligned - (size_t)GetArena();
    }
}

// destructor
CuMemoryBase::~CuMemoryBase()
{
    MYMSG("CuMemoryBase::~CuMemoryBase", 4);

    DeallocateArena();
}


// CalcMaxDbDataPortionSize: divide device memory to sections given total maximum length of queries
size_t CuMemoryBase::CalcMaxDbDataPortionSize(size_t totqrsposs)
{
    MYMSG("CuMemoryBase::CalcMaxDbDataPortionSize", 4);
    const std::string preamb = "CuMemoryBase::CalcMaxDbDataPortionSize: ";
    char msgbuf[BUF_MAX];

    if(deviceallocsize_ <= sz_arenasections_[ddsEndOfConstantData]) {
        sprintf(msgbuf, "Insufficient amount of allocated device memory: %zu.", deviceallocsize_);
        throw MYRUNTIME_ERROR(preamb + msgbuf);
    }

    const size_t residualsize = deviceallocsize_ - sz_arenasections_[ddsEndOfConstantData];
    const size_t cszalnment = GetMemAlignment();

    // The helper fills the residual it is given, so it is given the residual less the copies, and the copies' size
    // follows from its layout: repeat with the shortfall until they fit.
    size_t portiondatasize = 0, extra = 0;
    std::string rounds;
    for(int round = 0; ; round++) {
        if(residualsize <= extra)
            throw MYRUNTIME_ERROR(preamb + "Buffers do not fit in device memory: " + rounds);
        portiondatasize = CalcMaxDbDataPortionSizeHelper(totqrsposs, residualsize - extra);
        if(nbuffers_ < 2) break;
        const size_t szportion = ALIGN_UP(sz_arenasections_[ddsEndOfDbsIndex] - sz_arenasections_[ddsBegOfQrsPortion], cszalnment);
        const size_t szresults = ALIGN_UP(sz_arenasections_[ddsEndOfDP2Alns] - sz_arenasections_[ddsBegOfDP2AlnData], cszalnment);
        const size_t end = ALIGN_UP(sz_arenasections_[ddsEndOfGlobVars], cszalnment);
        const size_t need = (size_t)(nbuffers_ - 1) * (szportion + szresults);
        sprintf(msgbuf, "[round %d: end %zu + copies %zu vs %zu, residual less %zu]",
            round, end, need, deviceallocsize_, extra);
        rounds += msgbuf;
        if(end + need <= deviceallocsize_) {
            for(int k = 1; k < nbuffers_; k++) {
                const size_t base = end + (size_t)(k - 1) * (szportion + szresults);
                portionshift_[k] = base - sz_arenasections_[ddsBegOfQrsPortion];
                resultshift_[k] = base + szportion - sz_arenasections_[ddsBegOfDP2AlnData];
            }
            // as the DEVMEM lines (CuDeviceMemory.cu): the buffers' cost is a number the log cites
            fprintf(stderr, "DEVMEM stream slots %d: a slot's chunk sections %zu MB and results sections %zu MB "
                "after the area at +%zu MB of %zu MB; %d rounds, %zu MB taken from the layout\n",
                nbuffers_, szportion >> 20, szresults >> 20, end >> 20, deviceallocsize_ >> 20, round + 1, extra >> 20);
            fflush(stderr);
            break;
        }
        if(16 <= round)
            throw MYRUNTIME_ERROR(preamb + "Buffers do not fit in device memory: " + rounds);
        extra += end + need - deviceallocsize_ + ONEM;
    }

    MsgAddressTable(preamb, 3);

    return portiondatasize;
}

// CalcMaxDbDataPortionSizeHelper
size_t CuMemoryBase::CalcMaxDbDataPortionSizeHelper(
    size_t totqrsposs, size_t residualsize)
{
    MYMSG("CuMemoryBase::CalcMaxDbDataPortionSizeHelper", 4);
    static const std::string preamb = "CuMemoryBase::CalcMaxDbDataPortionSizeHelper: ";
    const size_t cszalnment = GetMemAlignment();

    if(totqrsposs < 1)
        throw MYRUNTIME_ERROR(preamb + "Invalid number of query positions.");

    size_t tmpmaxndbstrs, maxndbstrs = 0UL;// maximum number of target db structures
    size_t tmpmaxdbstrspass2, maxdbstrspass2 = 0UL;// maximum number of significant db hits
    size_t tmpmaxdbposspass2, maxdbposspass2 = 0UL;// maximum #positions of significant db structures

    size_t tmpmaxdbposs, maxdbposs = 0UL;// maximum #db structure positions
    size_t tmpmaxsizedbposs, maxsizedbposs = 0UL;// maximum size (in bytes) for db structure positions
    size_t tmpmaxsizeqrsposs, maxsizeqrsposs = 0UL;// maximum size for query db structure positions
    size_t tmpmaxsizeqrsindex, maxsizeqrsindex = 0UL;// maximum size for query db index
    size_t tmpmaxsizedbsindex, maxsizedbsindex = 0UL;// maximum size for target db index
    size_t tmpsztfmmtcs, sztfmmtcs = 0UL;// maximum size for transformation matrices
    size_t tmpszsmatrix, szsmatrix = 0UL;// maximum size for scores
    size_t tmpszdpdiag, szdpdiag = 0UL;// maximum size for DP diagonal score buffers
    size_t tmpszdpbottom, szdpbottom = 0UL;// maximum size for DP bottom score buffers
    size_t tmpszdpalnposs, szdpalnposs = 0UL;// maximum size for DP-aligned positions buffers
    size_t tmpszdpmaxcoords, szdpmaxcoords = 0UL;// maximum size for coordinates of max alignment scores
    size_t tmpszdpbtckdat, szdpbtckdat = 0UL;// maximum size for DP backtracking data

    size_t tmpszwrkmem, szwrkmem = 0UL;// maximum size for working memory
    size_t tmpszwrkmemccd, szwrkmemccd = 0UL;// maximum size for working memory of additional CCD
    size_t tmpszwrkmemtmalt, szwrkmemtmalt = 0UL;// maximum size for working memory of alternative TMs
    size_t tmpszwrkmemtm, szwrkmemtm = 0UL;// maximum size for working memory of additional TM data
    size_t tmpszwrkmemtmibest, szwrkmemtmibest = 0UL;// maximum size for memory of iteration-best TM
    size_t tmpszauxwrkmem, szauxwrkmem = 0UL;// maximum size for auxiliary working memory
    size_t tmpszwrkmem2, szwrkmem2 = 0UL;// maximum size for the second division of working memory
    size_t tmpszdp2alndata, szdp2alndata = 0UL;// maximum size for alignment statistics
    size_t tmpszdp2alns, szdp2alns = 0UL;// maximum size for alignments themselves
    size_t tmpszglbvars, szglbvars = 0UL;// maximum size for global variables

    size_t tmpszovlpos, szovlpos = 0UL;// overall size of data excluding maxsizedbposs
    size_t tmpdiff;

    // NOTE: align #positions for 32-bit memory alignment
    totqrsposs = ALIGN_UP(totqrsposs, 4);

    // search space divided by #db structure positions
    const size_t qsspace = ALIGN_UP(QueryRows(totqrsposs), 4) * sizeof(char);// sizeof(float);
    // maximum number of binary search iterations here
    const int maxit = 16;// 10;//NOTE: 10 may be insufficient when dev-mem is large!
    const size_t permdiff = ONEM;// permissible difference
    // maximum number of allowed target Db structure positions not causing overflow
    const size_t locMAXALLWDPOSS = GetMaxAllowedNumberDbPositions(totqrsposs);
    // percentage of residualsize corresponding to the max value for maxsizedbposs: to maximize the number of target db
    // structure positions
    const float maxperc = 0.3f;
    size_t maxresidual = (size_t)(residualsize * maxperc);
    maxresidual = ALIGN_UP(maxresidual, cszalnment);

    // initial guess:
    tmpmaxdbposs = residualsize / qsspace;
    tmpmaxdbposs = ALIGN_DOWN(tmpmaxdbposs, CUL2CLINESIZE);
    tmpmaxndbstrs = tmpmaxdbposs / CLOptions::GetDEV_EXPCT_DBPROLEN();

    MYMSGBEGl(3)
        char msgbuf[BUF_MAX];
        sprintf(msgbuf,"%sMax allowed # db portion positions: %zu",
            preamb.c_str(),locMAXALLWDPOSS);
        MYMSG(msgbuf, 3);
    MYMSGENDl

    GetTotalMemoryReqs(
        totqrsposs, tmpmaxdbposs, maxresidual,
        // query db positions
        &tmpmaxsizeqrsindex,
        &tmpmaxsizeqrsposs,
        // target db positions
        &tmpmaxsizedbsindex,
        &tmpmaxsizedbposs,
        // transformations
        &tmpsztfmmtcs,
        // scores
        &tmpszsmatrix,
        // for DP phase
        &tmpszdpdiag, &tmpszdpbottom, &tmpszdpalnposs,
        &tmpszdpmaxcoords, &tmpszdpbtckdat,
        &tmpmaxdbposspass2, &tmpmaxdbstrspass2,
        &tmpszwrkmem, &tmpszwrkmemccd,
        &tmpszwrkmemtmalt, &tmpszwrkmemtm, &tmpszwrkmemtmibest,
        &tmpszauxwrkmem, &tmpszwrkmem2,
        &tmpszdp2alndata, &tmpszdp2alns,
        // global variables
        &tmpszglbvars,
        // overall size
        &tmpszovlpos
    );

    tmpdiff = tmpmaxdbposs;

    // binary search for finding maximum number of target db structure positions
    for(int i = 0; i < maxit; i++) {
        MYMSGBEGl(5)
            char msgbuf[KBYTE];
            sprintf(msgbuf, "%s%sTotal size adjustment for db structures: "
                        "it %d: %zu; maxdbpos= %zu; szdpdiag= %zu, szdpbottom= %zu, "
                        "szdpalnposs= %zu, szdpmaxcoords= %zu, szdpbtckdat= %zu; szovlpos= %zu; "
                        "leftoversize= %zu", preamb.c_str(), NL, i,
                    tmpmaxsizedbposs, tmpmaxdbposs, tmpszdpdiag, tmpszdpbottom, tmpszdpalnposs,
                    tmpszdpmaxcoords, tmpszdpbtckdat, tmpszovlpos, residualsize);
            MYMSG(msgbuf, 5);
        MYMSGENDl
        tmpdiff /= 2;
        tmpdiff = ALIGN_DOWN(tmpdiff, CUL2CLINESIZE);
        if(tmpdiff == 0)
            break;
        if(tmpszovlpos < residualsize &&
           tmpmaxdbposs < locMAXALLWDPOSS &&
           tmpmaxsizedbposs <= maxresidual)
        {
            // save this configuration
            maxdbposs = tmpmaxdbposs;
            maxndbstrs = tmpmaxndbstrs;
            maxsizedbposs = tmpmaxsizedbposs;
            maxsizedbsindex = tmpmaxsizedbsindex;
            maxsizeqrsposs = tmpmaxsizeqrsposs;
            maxsizeqrsindex = tmpmaxsizeqrsindex;
            sztfmmtcs = tmpsztfmmtcs;
            szsmatrix = tmpszsmatrix;
            szdpdiag = tmpszdpdiag;
            szdpbottom = tmpszdpbottom;
            szdpalnposs = tmpszdpalnposs;
            szdpmaxcoords = tmpszdpmaxcoords;
            szdpbtckdat = tmpszdpbtckdat;
            maxdbposspass2 = tmpmaxdbposspass2;
            maxdbstrspass2 = tmpmaxdbstrspass2;
            szwrkmem = tmpszwrkmem;
            szwrkmemccd = tmpszwrkmemccd;
            szwrkmemtmalt = tmpszwrkmemtmalt;
            szwrkmemtm = tmpszwrkmemtm;
            szwrkmemtmibest = tmpszwrkmemtmibest;
            szauxwrkmem = tmpszauxwrkmem;
            szwrkmem2 = tmpszwrkmem2;
            szdp2alndata = tmpszdp2alndata;
            szdp2alns = tmpszdp2alns;
            szglbvars = tmpszglbvars;
            szovlpos = tmpszovlpos;

            tmpmaxdbposs += tmpdiff;
        }
        else
            tmpmaxdbposs -= tmpdiff;

        tmpmaxndbstrs = tmpmaxdbposs / CLOptions::GetDEV_EXPCT_DBPROLEN();

        if(maxdbposs &&
           GetAbsDiff(tmpszovlpos, residualsize) < permdiff)
            break;

        GetTotalMemoryReqs(
            totqrsposs, tmpmaxdbposs, maxresidual,
            // query db positions
            &tmpmaxsizeqrsindex,
            &tmpmaxsizeqrsposs,
            // target db positions
            &tmpmaxsizedbsindex,
            &tmpmaxsizedbposs,
            // transformations
            &tmpsztfmmtcs,
            // scores
            &tmpszsmatrix,
            // for DP phase
            &tmpszdpdiag, &tmpszdpbottom, &tmpszdpalnposs,
            &tmpszdpmaxcoords, &tmpszdpbtckdat,
            &tmpmaxdbposspass2, &tmpmaxdbstrspass2,
            &tmpszwrkmem, &tmpszwrkmemccd,
            &tmpszwrkmemtmalt, &tmpszwrkmemtm, &tmpszwrkmemtmibest,
            &tmpszauxwrkmem, &tmpszwrkmem2,
            &tmpszdp2alndata, &tmpszdp2alns,
            // global variables
            &tmpszglbvars,
            // overall size
            &tmpszovlpos
        );
    }

    if( maxdbposs < 1 || maxsizedbposs < 1 ||
        szovlpos < 1 || residualsize <= szovlpos) {
        char msgbuf[KBYTE];
        sprintf(msgbuf, "Insufficient amount of residual device memory: %zu%s"
                "(maxszdbpos= %zu, szdpdiag= %zu, szdpbottom= %zu, "
                "szdpalnposs= %zu, szdpmaxcoords= %zu, szdpbtckdat= %zu; ndbpos= %zu; "
                "szovlpos= %zu).",
                residualsize, NL, maxsizedbposs, szdpdiag, szdpbottom, szdpalnposs,
                szdpmaxcoords, szdpbtckdat, maxdbposs, szovlpos );
        throw MYRUNTIME_ERROR(preamb + msgbuf);
    }

    MYMSGBEGl(3)
        char msgbuf[TIMES2(KBYTE)];
        sprintf(msgbuf, "%s%sTotal size for db structures "
                "(max %.1f of residual): %zu; maxdbpos= %zu [maxndbstrs= %zu]%s"
                " (dev alloc= %zu; dev residual= %zu; totqrslen= %zu%s "
                "szdpdiag= %zu, szdpbottom= %zu, szdpalnposs= %zu, "
                "szdpmaxcoords= %zu, szdpbtckdat= %zu; szovlpos= %zu)",
                preamb.c_str(), NL,
                maxperc, maxsizedbposs, maxdbposs, maxndbstrs, NL,
                deviceallocsize_, residualsize, totqrsposs, NL,
                szdpdiag, szdpbottom, szdpalnposs,
                szdpmaxcoords, szdpbtckdat, szovlpos);
        MYMSG(msgbuf, 3);
    MYMSGENDl

    SetCurrentMaxDbPos(maxdbposs);
    SetCurrentMaxNDbStrs(maxndbstrs);

    SetCurrentMaxDbPosPass2(maxdbposspass2);
    SetCurrentMaxNDbStrsPass2(maxdbstrspass2);

    // the following is ensured by enum: sz_arenasections_[ddsBegOfQrsPortion] =
    // sz_arenasections_[ddsEndOfConstantData];
    sz_arenasections_[ddsEndOfQrsPortion] = sz_arenasections_[ddsBegOfQrsPortion] + maxsizeqrsposs;

    // ensured by enum: sz_arenasections_[ddsBegOfDbsPortion] = sz_arenasections_[ddsEndOfQrsPortion];
    sz_arenasections_[ddsEndOfDbsPortion] = sz_arenasections_[ddsBegOfDbsPortion] + maxsizedbposs;

    // ensured by enum: sz_arenasections_[ddsBegOfQrsIndex] = sz_arenasections_[ddsEndOfDbsPortion];
    sz_arenasections_[ddsEndOfQrsIndex] = sz_arenasections_[ddsBegOfQrsIndex] + maxsizeqrsindex;

    // ensured by enum: sz_arenasections_[ddsBegOfDbsIndex] = sz_arenasections_[ddsEndOfQrsIndex];
    sz_arenasections_[ddsEndOfDbsIndex] = sz_arenasections_[ddsBegOfDbsIndex] + maxsizedbsindex;

    sz_arenasections_[ddsBegOfMtxScores] = sz_arenasections_[ddsEndOfDbsIndex];
    sz_arenasections_[ddsEndOfMtxScores] = sz_arenasections_[ddsBegOfMtxScores] + szsmatrix;

    // DP-phase sections ensured by enum: sz_arenasections_[ddsBegOfDPDiagScores] =
    // sz_arenasections_[ddsEndOfMtxScores];
    sz_arenasections_[ddsEndOfDPDiagScores] = sz_arenasections_[ddsBegOfDPDiagScores] + szdpdiag;

    // ensured by enum: sz_arenasections_[ddsBegOfDPBottomScores] = sz_arenasections_[ddsEndOfDPDiagScores];
    sz_arenasections_[ddsEndOfDPBottomScores] = sz_arenasections_[ddsBegOfDPBottomScores] + szdpbottom;

    // ensured by enum: sz_arenasections_[ddsBegOfDPAlignedPoss] = sz_arenasections_[ddsEndOfDPBottomScores];
    sz_arenasections_[ddsEndOfDPAlignedPoss] = sz_arenasections_[ddsBegOfDPAlignedPoss] + szdpalnposs;

    // ensured by enum: sz_arenasections_[ddsBegOfDPMaxCoords] = sz_arenasections_[ddsEndOfDPAlignedPoss];
    sz_arenasections_[ddsEndOfDPMaxCoords] = sz_arenasections_[ddsBegOfDPMaxCoords] + szdpmaxcoords;

    // ensured by enum: sz_arenasections_[ddsBegOfDPBackTckData] = sz_arenasections_[ddsEndOfDPMaxCoords];
    sz_arenasections_[ddsEndOfDPBackTckData] = sz_arenasections_[ddsBegOfDPBackTckData] + szdpbtckdat;

    // working memory section: ensured by enum: sz_arenasections_[ddsBegOfWrkMemory] =
    // sz_arenasections_[ddsEndOfDPBackTckData];
    sz_arenasections_[ddsEndOfWrkMemory] = sz_arenasections_[ddsBegOfWrkMemory] + szwrkmem;

    // ensured by enum: sz_arenasections_[ddsBegOfWrkMemoryCCD] = sz_arenasections_[ddsEndOfWrkMemory];
    sz_arenasections_[ddsEndOfWrkMemoryCCD] = sz_arenasections_[ddsBegOfWrkMemoryCCD] + szwrkmemccd;

    // ensured by enum: sz_arenasections_[ddsBegOfWrkMemoryTMalt] = sz_arenasections_[ddsEndOfWrkMemoryCCD];
    sz_arenasections_[ddsEndOfWrkMemoryTMalt] = sz_arenasections_[ddsBegOfWrkMemoryTMalt] + szwrkmemtmalt;

    // ensured by enum: sz_arenasections_[ddsBegOfWrkMemoryTM] = sz_arenasections_[ddsEndOfWrkMemoryTMalt];
    sz_arenasections_[ddsEndOfWrkMemoryTM] = sz_arenasections_[ddsBegOfWrkMemoryTM] + szwrkmemtm;

    // ensured by enum: sz_arenasections_[ddsBegOfWrkMemoryTMibest] = sz_arenasections_[ddsEndOfWrkMemoryTM];
    sz_arenasections_[ddsEndOfWrkMemoryTMibest] = sz_arenasections_[ddsBegOfWrkMemoryTMibest] + szwrkmemtmibest;

    // ensured by enum: sz_arenasections_[ddsBegOfAuxWrkMemory] = sz_arenasections_[ddsEndOfWrkMemoryTMibest];
    sz_arenasections_[ddsEndOfAuxWrkMemory] = sz_arenasections_[ddsBegOfAuxWrkMemory] + szauxwrkmem;

    // ensured by enum: sz_arenasections_[ddsBegOfWrkMemory2] = sz_arenasections_[ddsEndOfAuxWrkMemory];
    sz_arenasections_[ddsEndOfWrkMemory2] = sz_arenasections_[ddsBegOfWrkMemory2] + szwrkmem2;

    // alignment statistics and alignment data sections: ensured by enum: sz_arenasections_[ddsBegOfDP2AlnData] =
    // sz_arenasections_[ddsEndOfWrkMemory2];
    sz_arenasections_[ddsEndOfDP2AlnData] = sz_arenasections_[ddsBegOfDP2AlnData] + szdp2alndata;

    // ensured by enum: sz_arenasections_[ddsBegOfTfmMatrices] = sz_arenasections_[ddsEndOfDP2AlnData];
    sz_arenasections_[ddsEndOfTfmMatrices] = sz_arenasections_[ddsBegOfTfmMatrices] + sztfmmtcs;

    // ensured by enum: sz_arenasections_[ddsBegOfDP2Alns] = sz_arenasections_[ddsEndOfTfmMatrices];
    sz_arenasections_[ddsEndOfDP2Alns] = sz_arenasections_[ddsBegOfDP2Alns] + szdp2alns;

    // variables: ensured by enum: sz_arenasections_[ddsBegOfGlobVars] = sz_arenasections_[ddsEndOfDP2Alns];
    sz_arenasections_[ddsEndOfGlobVars] = sz_arenasections_[ddsBegOfGlobVars] + szglbvars;

    return maxsizedbposs;
}
