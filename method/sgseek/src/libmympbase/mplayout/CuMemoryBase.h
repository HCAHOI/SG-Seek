// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2023 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#ifndef __CuMemoryBase_h__
#define __CuMemoryBase_h__

#include <climits>
#include "libutil/mybase.h"
#include "libutil/CLOptions.h"
#include "libgenp/gdats/PMBatchStrData.h"
#include "libgenp/gdats/PM2DVectorFields.h"
#include "libgenp/gproc/gproc.h"
#include "libmympbase/mpproc/mpprocconfbase.h"
#include "libmycu/cuproc/cuprocconf.h"
#include "libmycu/custages/fragment.cuh"

// ////////////////////////////////////////////////////////////////////////// CLASS CuMemoryBase Basic memory
// arrangement for structure search and alignment computation
class CuMemoryBase
{
public:
    // relevant positions of sections
    enum TDevDataSections {
        /* E */ddsEndOfPadding,// end of padding to align data
        /* E */ddsEndOfConstantData = ddsEndOfPadding,// no constant data

            /* b */ddsBegOfQrsPortion = ddsEndOfConstantData,
        /* E */ddsEndOfQrsPortion,// end of data portion of query database(s) in the allocated block of memory
            /* b */ddsBegOfDbsPortion = ddsEndOfQrsPortion,
        /* E */ddsEndOfDbsPortion,// end of data portion of target database(s) in the allocated block of memory
            /* b */ddsBegOfQrsIndex = ddsEndOfDbsPortion,
        /* E */ddsEndOfQrsIndex,// end of index of query database(s) in the allocated block of memory
            /* b */ddsBegOfDbsIndex = ddsEndOfQrsIndex,
        /* E */ddsEndOfDbsIndex,// end of index of target database(s) in the allocated block of memory

            /* b */ddsBegOfMtxScores,// beginning of the section of scores
        /* E */ddsEndOfMtxScores,// end of the section of calculated (matrix) scores
        // DP division
            /* b */ddsBegOfDPDiagScores = ddsEndOfMtxScores,
        /* E */ddsEndOfDPDiagScores,// end of the section of temporary diagonal scores for DP matrices
            /* b */ddsBegOfDPBottomScores = ddsEndOfDPDiagScores,
        /* E */ddsEndOfDPBottomScores,// end of the section of bottom-line scores for DP matrices
            /* b */ddsBegOfDPAlignedPoss = ddsEndOfDPBottomScores,
        /* E */ddsEndOfDPAlignedPoss,// end of the section of aligned positions and respective coordinates
            /* b */ddsBegOfDPMaxCoords = ddsEndOfDPAlignedPoss,
        /* E */ddsEndOfDPMaxCoords,// end of the section of the (mtx-)coordinates of maximum alignment scores
            /* b */ddsBegOfDPBackTckData = ddsEndOfDPMaxCoords,
        /* E */ddsEndOfDPBackTckData,// end of the section of DP backtracking data

            /* b */ddsBegOfWrkMemory = ddsEndOfDPBackTckData,
        /* E */ddsEndOfWrkMemory,// end of the section of working memory [structure-specific]
            /* b */ddsBegOfWrkMemoryCCD = ddsEndOfWrkMemory,
        /* E */ddsEndOfWrkMemoryCCD,// end of the section of working memory [structure-specific]
            /* b */ddsBegOfWrkMemoryTMalt = ddsEndOfWrkMemoryCCD,
        /* E */ddsEndOfWrkMemoryTMalt,// end of the section of alternative TM configurations [structure-specific]
            /* b */ddsBegOfWrkMemoryTM = ddsEndOfWrkMemoryTMalt,
        /* E */ddsEndOfWrkMemoryTM,// end of the section of working memory [structure-specific]
            /* b */ddsBegOfWrkMemoryTMibest = ddsEndOfWrkMemoryTM,
        /* E */ddsEndOfWrkMemoryTMibest,// end of the section iteration-best TM [structure-specific]
            /* b */ddsBegOfAuxWrkMemory = ddsEndOfWrkMemoryTMibest,
        /* E */ddsEndOfAuxWrkMemory,// end of the section of auxiliary working memory [structure-specific]
            /* b */ddsBegOfWrkMemory2 = ddsEndOfAuxWrkMemory,
        /* E */ddsEndOfWrkMemory2,// end of the section of working memory [structure-specific]

            /* b */ddsBegOfDP2AlnData = ddsEndOfWrkMemory2,
        /* E */ddsEndOfDP2AlnData,// end of the alignment data section [structure-specific, output for host]
            /* b */ddsBegOfTfmMatrices = ddsEndOfDP2AlnData,
        /* E */ddsEndOfTfmMatrices,
            /* b */ddsBegOfDP2Alns = ddsEndOfTfmMatrices,
        /* E */ddsEndOfDP2Alns,// end of the section of drawn alignments [structure-specific, output for host]
        // variables
            /* b */ddsBegOfGlobVars = ddsEndOfDP2Alns,
        /* E */ddsEndOfGlobVars,// end of the section of global variables

        nDevDataSections
    };


    static constexpr int kMaxBuffers = 2;
    CuMemoryBase(size_t deviceallocsize, int nbuffers = 1);

    virtual ~CuMemoryBase();

    // Packed pair dispatch
    static size_t GetMaxQueriesPerPortion() {return 1;}
    // The longest query the search can meet (0 when unknown).
    static size_t& PackedQueryRows() {static size_t rows = 0; return rows;}
    // The search arena's size: the device's requested memory less the coarse alignment's computed reserve (sgseek; 0:
    // the device's requested memory)
    static size_t& ArenaBytes() {static size_t bytes = 0; return bytes;}
    static size_t QueryRows(size_t totqrsposs) {
        const size_t rows = PackedQueryRows();
        return (rows && rows < totqrsposs)? rows: totqrsposs;
    }
    static size_t GetMaxAlnLength();
    static size_t GetMaxNFragSteps();

    size_t GetAllocSize() const {return deviceallocsize_;}
    int GetNBuffers() const {return nbuffers_;}

    virtual char* GetArena() const {return NULL;}

    size_t CalcMaxDbDataPortionSize(size_t totqrsposs);

    size_t GetCurrentMaxDbPos() const { return curmaxdbpos_; }
    size_t GetCurrentMaxNDbStrs() const { return curmaxndbstrs_; }

    // the offset of section s; buffer>0 moves a portion or results section to the buffer's copy
    size_t GetArenaSectionOffset(int s, int buffer = 0) const;

    // minimum value for memory alignment
    static constexpr size_t GetMinMemAlignment() {
        size_t cszalnment = 256UL;
        return cszalnment;
    }

    virtual size_t GetMemAlignment() const {
        return GetMinMemAlignment();
    }

protected:

    virtual void AllocateArena() {}
    virtual void DeallocateArena() {}

    void Initialize();

    size_t CalcMaxDbDataPortionSizeHelper(size_t totqrsposs, size_t residualsize);

    void SetCurrentMaxDbPos(size_t value) {curmaxdbpos_ = value;}
    void SetCurrentMaxNDbStrs(size_t value) {curmaxndbstrs_ = value;}

    void SetCurrentMaxDbPosPass2(size_t value) {curmaxdbposspass2_ = value;}
    void SetCurrentMaxNDbStrsPass2(size_t value) {curmaxdbstrspass2_ = value;}


    size_t GetSizeOfTfmMatrices(size_t ndbstrs) const;
    size_t GetSizeOfPowerSpectrum(size_t maxposs) const;
    size_t GetSizeOfDPDiagScores(size_t maxdbposs) const;
    size_t GetSizeOfDPBottomScores(size_t maxdbposs) const;
    size_t GetSizeOfDPAlignedPoss(size_t maxdbposs) const;
    size_t GetSizeOfDPMaxCoords(size_t maxdbposs) const;
    size_t GetSizeOfDPBackTckData(size_t totqrsposs, size_t maxdbposs) const;
    // a section of nper floats a query-reference pair (the working memory sections), aligned
    size_t GetSizeOfPairSection(size_t ndbstrs, size_t nper) const {
        return ALIGN_UP(GetMaxQueriesPerPortion() * (ndbstrs * nper) * sizeof(float), GetMemAlignment());
    }
public:
    size_t GetSizeOfTfmMatrices(size_t nqystrs, size_t ndbstrs) const;
    size_t GetSizeOfDP2AlnData(size_t nqystrs, size_t ndbstrs) const;
    size_t GetSizeOfDP2Alns(
        size_t nqystrs, size_t totqrsposs, size_t ndbposs, size_t ndbstrs, bool sssinuse = true) const;
protected:
    size_t GetSizeOfDP2AlnData(size_t ndbstrs) const;
    size_t GetSizeOfDP2Alns(
        size_t totqrsposs, size_t ndbposs, size_t ndbstrs, bool sssinuse = true) const;
    size_t GetSizeOfGlobVariables(size_t ndbstrs) const;

    size_t GetMaxAllowedNumberDbPositions(size_t totqrsposs, bool sssinuse = true) const;

    void GetTotalMemoryReqs(
        size_t totqrsposs, size_t maxdbposs, size_t maxsizefordbstrs,
        // {{query db positions
        size_t* maxsizeqrsindex,
        size_t* maxsizeqrsposs,
        // }}{{target db positions
        size_t* maxsizedbsindex,
        size_t* maxsizedbposs,
        // }}{{transformations
        size_t* sztfmmtcs,
        // }}{{scores
        size_t* szsmatrix,
        // }}{{division
        size_t* szdpdiag, size_t* szdpbottom, size_t* szdpalnposs,
        size_t* szdpmaxcoords, size_t* szdpbtckdat,
        size_t* maxdbposspass2, size_t* maxdbstrspass2,
        size_t* szwrkmem, size_t* szwrkmemccd,
        size_t* szwrkmemtmalt, size_t* szwrkmemtm, size_t* szwrkmemtmibest,
        size_t* szauxwrkmem, size_t* szwrkmem2,
        size_t* szdp2alndata, size_t* szdp2alns,
        // }}{{variables
        size_t* szglbvars,
        // }}{{overall size
        size_t* szovlpos
        // }}
    ) const;

    void MsgAddressTable(const std::string preamb, const int level) const;

private:
    size_t totqrslength_;// (total) length of queries to adjust memory configuration to
    size_t deviceallocsize_;// allocated size for device (max limit of memory used for device)
    int nbuffers_;// device buffers of the packed pairset loop (kMaxBuffers at most)
    size_t portionshift_[kMaxBuffers];// buffer s's portion sections: the sections' offsets plus this (0 for buffer 0)
    size_t resultshift_[kMaxBuffers];// buffer s's results sections, likewise
    size_t curmaxdbpos_;// current maximum number of db structure positions that can be used for calculations
    size_t curmaxndbstrs_;// current maximum number of db structures that can be processed
    size_t curmaxdbposspass2_;// maximum number of positions of significant db structures
    size_t curmaxdbstrspass2_;// maximum number of significant db structures
protected:
    // {{device data the sections' offsets in the arena
    size_t sz_arenasections_[nDevDataSections];
    // }}
};

// INLINES ...
inline
size_t CuMemoryBase::GetArenaSectionOffset(int s, int buffer) const
{
    size_t offset = sz_arenasections_[s];
    if(buffer) {
        // the portion sections run from ddsBegOfQrsPortion (the first section) to ddsEndOfDbsIndex, the results
        // sections from ddsBegOfDP2AlnData to ddsEndOfDP2Alns; each run is copied whole, so its ends move too
        if(s <= ddsEndOfDbsIndex) offset += portionshift_[buffer];
        else if(ddsBegOfDP2AlnData <= s && s <= ddsEndOfDP2Alns) offset += resultshift_[buffer];
    }
    return offset;
}

// MsgAddressTable: print as message the address table of the sections
inline
void CuMemoryBase::MsgAddressTable(const std::string preamb, const int level) const
{
    MYMSGBEGl(level)
        char msgbuf[BUF_MAX];
        sprintf(msgbuf, "Address table: %p", GetArena());
        MYMSGnonl((preamb + msgbuf).c_str(),level);
        for(int s = 1; s < nDevDataSections; s++) {
            sprintf(msgbuf, "%7c section %d ends at +%zu (sz %zu)",' ', s,
                sz_arenasections_[s], sz_arenasections_[s] - sz_arenasections_[s-1]);
            MYMSGnonl((preamb + msgbuf).c_str(),level);
        }
    MYMSGENDl

    if(deviceallocsize_ < sz_arenasections_[nDevDataSections-1])
        throw MYRUNTIME_ERROR(preamb + "Out of range of allocated memory.");
}


// GetMaxAlnLength
inline
size_t CuMemoryBase::GetMaxAlnLength()
{
    MYMSG("CuMemoryBase::GetMaxAlnLength", 8);
    // max total length of queries, which is used here as max query length
    const size_t maxqres = CLOptions::GetDEV_QRES_PER_PORTION();
    // max reference length
    const size_t maxrlen = CLOptions::GetDEV_MAXRLEN();
    // the longest query, when the caller knows it (--dev-max-alignment-length): no alignment is longer
    const size_t longest = (size_t)CLOptions::GetDEV_MAXALN();
    return longest? mymin(longest, mymin(maxqres, maxrlen)): mymin(maxqres, maxrlen);
}

// GetMaxNFragSteps: get max number of steps to calculate superposition for an alignment of maximum length given the
// smallest fragment length and step size
inline
size_t CuMemoryBase::GetMaxNFragSteps()
{
    MYMSG("CuMemoryBase::GetMaxNFragSteps", 8);
    const size_t maxalnmax = GetMaxAlnLength();
    constexpr size_t sfragstep = FRAGREF_SFRAGSTEP;
    int minfraglen = GetMinFragLengthForAln(maxalnmax);
    if(minfraglen < 1)
        throw MYRUNTIME_ERROR("Invalid minimum fragment length obtained: " +
            std::to_string(minfraglen));
    // max number of steps for an alignment of size maxalnmax using a fragment of length minfraglen and a step of
    // sfragstep
    size_t maxnsteps = ::GetMaxNFragSteps(maxalnmax, sfragstep, minfraglen);
    maxnsteps *= FRAGREF_NMAXSUBFRAGS;// total number across all fragment lengths
    // consider max #fragment factors in the final stage of alignment refinement (cusupsearch_fin.cu,
    // supsearchfin_produce_output_scores)
    size_t maxnfragfcts = mymin((size_t)CUSFN_TBSP_FIN_REFINEMENT_MAX_NPOSITIONS, 2 * maxalnmax);
    maxnfragfcts = (maxnfragfcts + FRAGREF_SFRAGSTEP_mini - 1) / FRAGREF_SFRAGSTEP_mini;
    maxnsteps = mymax(maxnfragfcts, maxnsteps);

    constexpr size_t fixedfields =
        (size_t)CUS1_TBSP_DPSCORE_TOP_N * CUS1_TBSP_DPSCORE_TOP_N_MAX_CONFIGS +
        2 * (size_t)CUS1_TBSP_DPSCORE_TOP_N;
    maxnsteps = mymax(fixedfields, maxnsteps);
    // what the old floor of 1024 bought was parallelism, not correctness
    constexpr size_t lanes = CUS1_TBSP_SCORE_MAX_YDIM;
    maxnsteps = ((maxnsteps + lanes - 1) / lanes) * lanes;
    MYMSGBEGl(1)
        static size_t reported = 0;// the count last reported: once a process, or when a call's options change it
        if(reported != maxnsteps) {
            reported = maxnsteps;
            char msgbuf[256];
            sprintf(msgbuf, "Fragment steps per query-reference pair: %zu "
                "(max alignment length %zu, refinement %d)",
                maxnsteps, maxalnmax, CLOptions::GetC_REFINEMENT());
            MYMSG(msgbuf, 1);
        }
    MYMSGENDl
    return maxnsteps;
}


// GetSizeOfTfmMatrices: get the size of transformation matrices over all query-target structure pairs
inline
size_t CuMemoryBase::GetSizeOfTfmMatrices(size_t nqystrs, size_t ndbstrs) const
{
    MYMSG("CuMemoryBase::GetSizeOfTfmMatrices", 8);
    const size_t cszalnment = GetMemAlignment();
    size_t sztfmmtcs =
            // calculated for each query-target structure pair:
            nqystrs *
            (ndbstrs * nTTranformMatrix) *
            sizeof(float);
    sztfmmtcs = ALIGN_UP(sztfmmtcs, cszalnment);
    return sztfmmtcs;
}

// GetSizeOfTfmMatrices: get the size of transformation matrices
inline
size_t CuMemoryBase::GetSizeOfTfmMatrices(size_t ndbstrs) const
{
    // MYMSG("CuMemoryBase::GetSizeOfTfmMatrices", 9);
    const size_t maxnqrsperportion = GetMaxQueriesPerPortion();
    return GetSizeOfTfmMatrices(maxnqrsperportion, ndbstrs);
}

// GetSizeOfPowerSpectrum: get the size of the buffers required to store the whole spectrum at each query or reference
// position; maxposs, max number of positions over all queries/reference structures in the portion;
inline
size_t CuMemoryBase::GetSizeOfPowerSpectrum(size_t maxposs) const
{
    MYMSG("CuMemoryBase::GetSizeOfPowerSpectrum", 8);
    const size_t cszalnment = GetMemAlignment();
    const size_t padding =
        ((CUL2CLINESIZE < CUDP_2DCACHE_DIM_D_BASE)? CUDP_2DCACHE_DIM_D_BASE: CUL2CLINESIZE) * 2;
    size_t ndatpnts = CUSA2_SPECAN_MAX_NDSTS * pmv2DNoElems + 1;
    size_t ndatpnts3 = C3MAXNCMPL * CUSA3_SPECAN_MAX_NSSSTATES;
    size_t ndatpnts32 = C3MAXNCMPL32 * CUSA32_SPECAN_MAX_NSSSTATES;
    size_t ndatpnts7 = nTSASEQSEPDIM * CUSA7_SPECAN_MAX_NSSSTATES;
    ndatpnts = mymax(ndatpnts, (size_t)SPECAN_TOT_NSMPL_POINTS);
    ndatpnts = mymax(ndatpnts, ndatpnts3);
    ndatpnts = mymax(ndatpnts, ndatpnts32);
    ndatpnts = mymax(ndatpnts, ndatpnts7);
    size_t szpspec =
            (maxposs + padding) *
            ( ndatpnts
            ) * sizeof(float);
    szpspec = ALIGN_UP(szpspec, cszalnment);
    return szpspec;
}

// GetSizeOfDPDiagScores: get the size of the buffers of diagonal scores used for dynamic programming
inline
size_t CuMemoryBase::GetSizeOfDPDiagScores(size_t maxdbposs) const
{
    MYMSG("CuMemoryBase::GetSizeOfDPDiagScores", 8);
    const size_t cszalnment = GetMemAlignment();
    const size_t maxnqrsperportion = GetMaxQueriesPerPortion();
    const size_t maxnsteps = GetMaxNFragSteps();
    const size_t padding =
        ((CUL2CLINESIZE < CUDP_2DCACHE_DIM_D_BASE)? CUDP_2DCACHE_DIM_D_BASE: CUL2CLINESIZE) * 2;
    // tmpdpdiagbuffers will also be used as a tmp buffer for copying selected candidates
    constexpr size_t nsubsections = nTDPDiagScoreSubsections;// nTDPAGCDiagScoreSubsections
    // NOTE
    size_t szdpdiag =
            // diagonal buffers are required for each query structure:
            maxnqrsperportion *
            maxnsteps *
            (maxdbposs + padding) *
            ( nTDPDiagScoreSections * nsubsections
            ) * sizeof(float);
    szdpdiag = ALIGN_UP(szdpdiag, cszalnment);
    return szdpdiag;
}

// GetSizeOfDPBottomScores: get the size of the buffer of bottom scores used for dynamic programming
inline
size_t CuMemoryBase::GetSizeOfDPBottomScores(size_t maxdbposs) const
{
    MYMSG("CuMemoryBase::GetSizeOfDPBottomScores", 8);
    const size_t cszalnment = GetMemAlignment();
    const size_t maxnqrsperportion = GetMaxQueriesPerPortion();
    // NOTE: the kernels index this buffer as (qryndx * maxnsteps + sfragfct) * dblen with the NOTE: maxnsteps CuBatch
    // passes them, which is GetMaxNFragSteps() uncapped.
    const size_t maxnsteps = GetMaxNFragSteps();
    const size_t padding =
        ((CUL2CLINESIZE < CUDP_2DCACHE_DIM_D_BASE)? CUDP_2DCACHE_DIM_D_BASE: CUL2CLINESIZE) * 2;
    // NOTE: nTDPAGCDiagScoreSubsections when spectral score and affine gap costs are in use
    constexpr size_t nsubsections = nTDPDiagScoreSubsections;// nTDPAGCDiagScoreSubsections
    size_t szdpbottom =
            // buffers are required for each query structure:
            maxnqrsperportion *
            maxnsteps *
            (maxdbposs + padding) *
            ( nsubsections/* dpbssBottm */
            ) * sizeof(float);
    szdpbottom = ALIGN_UP(szdpbottom, cszalnment);
    return szdpbottom;
}

// GetSizeOfDPAlignedPoss: get the size of the buffer of positions, along with respective coordinates, aligned using
// dynamic programming
inline
size_t CuMemoryBase::GetSizeOfDPAlignedPoss(size_t maxdbposs) const
{
    MYMSG("CuMemoryBase::GetSizeOfDPAlignedPoss", 8);
    const size_t cszalnment = GetMemAlignment();
    const size_t maxnqrsperportion = GetMaxQueriesPerPortion();
    const size_t maxnsteps = GetMaxNFragSteps();
    const size_t padding =
        ((CUL2CLINESIZE < CUDP_2DCACHE_DIM_D_BASE)? CUDP_2DCACHE_DIM_D_BASE: CUL2CLINESIZE) * 2;
    size_t szdpalnposs =
            // buffers are required for each query structure:
            maxnqrsperportion *
            maxnsteps *
            (maxdbposs + padding) *
            ( nTDPAlignedPoss
            ) * sizeof(float);
    szdpalnposs = ALIGN_UP(szdpalnposs, cszalnment);
    return szdpalnposs;
}

// GetSizeOfDPMaxCoords: get the size of the buffer of the coordinates of maximum alignment scores calculated by dynamic
// programming
inline
size_t CuMemoryBase::GetSizeOfDPMaxCoords(size_t maxdbposs) const
{
    MYMSG("CuMemoryBase::GetSizeOfDPMaxCoords", 8);
    const size_t cszalnment = GetMemAlignment();
    const size_t maxnqrsperportion = GetMaxQueriesPerPortion();
    const size_t padding =
        ((CUL2CLINESIZE < CUDP_2DCACHE_DIM_D_BASE)? CUDP_2DCACHE_DIM_D_BASE: CUL2CLINESIZE) * 2;
    size_t szdpdiagcoords =
            // buffers are required for each query structure:
            maxnqrsperportion *
            (maxdbposs + padding) *
            sizeof(uint);
    szdpdiagcoords = ALIGN_UP(szdpdiagcoords, cszalnment);
    return szdpdiagcoords;
}

// GetSizeOfDPBackTckData: get the size of the buffer of backtracking information obtained from dynamic programming
inline
size_t CuMemoryBase::GetSizeOfDPBackTckData(size_t totqrsposs, size_t maxdbposs) const
{
    MYMSG("CuMemoryBase::GetSizeOfDPBackTckData", 8);
    const size_t cszalnment = GetMemAlignment();
    const size_t padding =
        ((CUL2CLINESIZE < CUDP_2DCACHE_DIM_D_BASE)? CUDP_2DCACHE_DIM_D_BASE: CUL2CLINESIZE) * 2;
    size_t szdpbtckdat =
            ((maxdbposs  + padding ) * totqrsposs) *
            sizeof(char);
    szdpbtckdat = ALIGN_UP(szdpbtckdat, cszalnment);
    return szdpbtckdat;
}


// GetSizeOfDP2AlnData: get the size of statistics of obtained alignments
inline
size_t CuMemoryBase::GetSizeOfDP2AlnData(size_t nqystrs, size_t ndbstrs) const
{
    MYMSG("CuMemoryBase::GetSizeOfDP2AlnData", 8);
    const size_t cszalnment = GetMemAlignment();
    size_t szdp2alndat =
            // calculated for each query-target structure pair:
            nqystrs *
            (ndbstrs * nTDP2OutputAlnData) *
            sizeof(float);
    szdp2alndat = ALIGN_UP(szdp2alndat, cszalnment);
    return szdp2alndat;
}

// GetSizeOfDP2AlnData: get the size of statistics of obtained alignments
inline
size_t CuMemoryBase::GetSizeOfDP2AlnData(size_t ndbstrs) const
{
    // MYMSG("CuMemoryBase::GetSizeOfDP2AlnData", 9);
    const size_t maxnqrsperportion = GetMaxQueriesPerPortion();
    return GetSizeOfDP2AlnData(maxnqrsperportion, ndbstrs);
}

// GetSizeOfDP2Alns: get the size of the buffer for alignments themselves
inline
size_t CuMemoryBase::GetSizeOfDP2Alns(
    size_t nqystrs, size_t totqrsposs, size_t ndbposs, size_t ndbstrs, bool sssinuse) const
{
    MYMSG("CuMemoryBase::GetSizeOfDP2Alns", 8);
    const size_t cszalnment = GetMemAlignment();
    // maximum alignment length: l_query + l_target
    size_t szdp2alns =
            // configuration for multiple query-target pairs over all queries and targets in the portion:
            ((ndbposs * nqystrs +
                ndbstrs * (totqrsposs + nqystrs)) *
             (sssinuse? nTDP2OutputAlignmentSSS: nTDP2OutputAlignment)
            ) * sizeof(char);
    szdp2alns = ALIGN_UP(szdp2alns, cszalnment);
    return szdp2alns;
}

// GetSizeOfDP2Alns: get the size of the buffer for alignments themselves
inline
size_t CuMemoryBase::GetSizeOfDP2Alns(
    size_t totqrsposs, size_t ndbposs, size_t ndbstrs, bool sssinuse) const
{
    // MYMSG("CuMemoryBase::GetSizeOfDP2Alns", 9);
    const size_t maxnqrsperportion = GetMaxQueriesPerPortion();
    return GetSizeOfDP2Alns(maxnqrsperportion, totqrsposs, ndbposs, ndbstrs, sssinuse);
}


// GetSizeOfGlobVariables: get the size of the global variables section
inline
size_t CuMemoryBase::GetSizeOfGlobVariables(size_t ndbstrs) const
{
    MYMSG( "CuMemoryBase::GetSizeOfGlobVariables", 8 );
    const size_t cszalnment = GetMemAlignment();
    size_t szglbvars =
        ndbstrs * nTFilterData * sizeof(int);
    szglbvars = ALIGN_UP(szglbvars, cszalnment);
    return szglbvars;
}


// GetMaxAllowedNumberDbPositions: get the maximum allowed number of Db positions given total length of queries to avoid
// overflow
inline
size_t CuMemoryBase::GetMaxAllowedNumberDbPositions(
    size_t totqrsposs, bool sssinuse ) const
{
    MYMSG("CuMemoryBase::GetMaxAllowedNumberDbPositions", 7);

    const size_t maxnqrsperportion = GetMaxQueriesPerPortion();
    const size_t maxnsteps = GetMaxNFragSteps();
    const size_t padding =
        ((CUL2CLINESIZE < CUDP_2DCACHE_DIM_D_BASE)? CUDP_2DCACHE_DIM_D_BASE: CUL2CLINESIZE) * 2;

    // dependent maximum length derived from backtracking/score matrix size requirements
    size_t deplen1 =
        (size_t)LLONG_MAX / totqrsposs - padding;

    // maximum length dependent on and derived from the number of alignments: (ndbstr*expct_dbprolen=ndbposs) NOTE:
    // multiple queries do have effect on #db positions
    size_t deplen2 = (size_t)(
        (float)INT_MAX / (sssinuse? nTDP2OutputAlignmentSSS: nTDP2OutputAlignment) /
        ((float)/* 1.0f */maxnqrsperportion +
            (float)(QueryRows(totqrsposs) + maxnqrsperportion + 1/* rounding */) /
            (float)CLOptions::GetDEV_EXPCT_DBPROLEN()
        )
    );

    // independent maximum length derived from working memory requirements: (evidently large)
    size_t indeplen0 =
       (size_t)INT_MAX * CLOptions::GetDEV_EXPCT_DBPROLEN() /
           (/* 1 */maxnqrsperportion * maxnsteps * nTWorkingMemoryVars);

    // independent maximum length derived from alignment statistics size requirements

    // independent maximum length derived from the number of transformation matrices

    // NOTE: nTDPAGCDiagScoreSubsections when spectral score and affine gap costs are in use
    constexpr size_t nsubsections = nTDPDiagScoreSubsections;// nTDPAGCDiagScoreSubsections
    // independent maximum length derived from #DP diagonal scores:
    size_t indeplen3 =
        (size_t)LLONG_MAX /
            (maxnqrsperportion * maxnsteps *
                (nTDPDiagScoreSections * nsubsections)
            )
        - padding;

    // independent maximum length derived from #DP-aligned positions and coordinates:
    size_t indeplen4 =
        (size_t)LLONG_MAX / (maxnqrsperportion * maxnsteps * (nTDPAlignedPoss))
        - padding;

    // independent maximum length derived from #spectrum scores:
    size_t ndatpnts = CUSA2_SPECAN_MAX_NDSTS * pmv2DNoElems + 1;
    size_t ndatpnts3 = C3MAXNCMPL * CUSA3_SPECAN_MAX_NSSSTATES;
    size_t ndatpnts32 = C3MAXNCMPL32 * CUSA32_SPECAN_MAX_NSSSTATES;
    size_t ndatpnts7 = nTSASEQSEPDIM * CUSA7_SPECAN_MAX_NSSSTATES;
    ndatpnts = mymax(ndatpnts, (size_t)SPECAN_TOT_NSMPL_POINTS);
    ndatpnts = mymax(ndatpnts, ndatpnts3);
    ndatpnts = mymax(ndatpnts, ndatpnts32);
    ndatpnts = mymax(ndatpnts, ndatpnts7);
    size_t indeplen5 =
        (size_t)INT_MAX / (ndatpnts)
        - padding;

    // take minimum:
    size_t maxallwdposs = PCMIN(deplen1, deplen2);
    maxallwdposs = PCMIN(maxallwdposs, indeplen0);
    // maxallwdposs = PCMIN(maxallwdposs, indeplen1); maxallwdposs = PCMIN(maxallwdposs, indeplen2);
    maxallwdposs = PCMIN(maxallwdposs, indeplen3);
    maxallwdposs = PCMIN(maxallwdposs, indeplen4);
    maxallwdposs = PCMIN(maxallwdposs, indeplen5);
    return maxallwdposs;
}


// overall memory requirements GetTotalMemoryReqs
inline
void CuMemoryBase::GetTotalMemoryReqs(
    size_t totqrsposs, size_t maxdbposs, size_t /* maxsizefordbstrs */,
    // {{query db positions
    size_t* maxsizeqrsindex,
    size_t* maxsizeqrsposs,
    // }}{{target db positions
    size_t* maxsizedbsindex,
    size_t* maxsizedbposs,
    // }}{{transformations
    size_t* sztfmmtcs,
    // }}{{scores
    size_t* szsmatrix,
    // }}{{DP division
    size_t* szdpdiag, size_t* szdpbottom, size_t* szdpalnposs,
    size_t* szdpmaxcoords, size_t* szdpbtckdat,
    size_t* maxdbposspass2, size_t* maxdbstrspass2,
    size_t* szwrkmem, size_t* szwrkmemccd,
    size_t* szwrkmemtmalt, size_t* szwrkmemtm, size_t* szwrkmemtmibest,
    size_t* szauxwrkmem, size_t* szwrkmem2,
    size_t* szdp2alndata, size_t* szdp2alns,
    // }}{{variables
    size_t* szglbvars,
    // }}{{overall size
    size_t* szovlpos
    // }}
    ) const
{
    MYMSG("CuMemoryBase::GetTotalMemoryReqs", 7);
    const size_t cszalnment = GetMemAlignment();
    const float pass2memperc = CLOptions::GetDEV_PASS2MEMP();
    size_t maxdbstrs = maxdbposs / CLOptions::GetDEV_EXPCT_DBPROLEN();
    // {{memory for structure data of queries
    *maxsizeqrsindex = TPM2DIndexFieldSize::DataSize(totqrsposs);
    *maxsizeqrsindex += pmv2DTotIndexFlds * cszalnment;// all fields aligned
    *maxsizeqrsposs = PMBatchStrData::GetPMDataSizeUB(totqrsposs);
    *maxsizeqrsposs += pmv2DTotFlds * cszalnment;// all fields aligned
    // }}{{memory for db structure data itself
    *maxsizedbsindex = TPM2DIndexFieldSize::DataSize(maxdbposs);
    *maxsizedbsindex += pmv2DTotIndexFlds * cszalnment;// all fields aligned
    *maxsizedbposs = PMBatchStrData::GetPMDataSizeUB(maxdbposs);
    // *maxsizedbposs = SLC_MIN(*maxsizedbposs, maxsizefordbstrs);//NOTE:maxdbposs unchanged
    *maxsizedbposs += pmv2DTotFlds * cszalnment;// all fields aligned
    // }}{{memory for transformation matrices
    *sztfmmtcs = GetSizeOfTfmMatrices(maxdbstrs);
    // }}{{memory for scores NOTE: scores are calculated on-the-fly during DP; NOTE: still they're needed for spectrum
    // analysis:
    *szsmatrix = 0;// /GetSizeOfMtxScores(totqrsposs, maxdbposs);//NOTE: unused when 0
    // }}{{memory requirements for DP
    *szdpdiag = GetSizeOfDPDiagScores(maxdbposs);
    // NOTE: take max between diagonal and spectrum scores used independently:
    *szdpdiag = mymax(*szdpdiag, GetSizeOfPowerSpectrum(maxdbposs));
    *szdpbottom = GetSizeOfDPBottomScores(maxdbposs);
    // NOTE: take max between bottom and (query) spectrum scores used independently:
    *szdpbottom = mymax(*szdpbottom, GetSizeOfPowerSpectrum(totqrsposs));
    *szdpalnposs = GetSizeOfDPAlignedPoss(maxdbposs);
    *szdpmaxcoords = GetSizeOfDPMaxCoords(maxdbposs);
    *szdpbtckdat = GetSizeOfDPBackTckData(QueryRows(totqrsposs), maxdbposs);
    // }}{{alignment data memory requirements
    *maxdbposspass2 = (size_t)(maxdbposs * pass2memperc);
    *maxdbposspass2 = ALIGN_DOWN(*maxdbposspass2, CUL2CLINESIZE);
    *maxdbstrspass2 = *maxdbposspass2 / CLOptions::GetDEV_EXPCT_DBPROLEN();
    const size_t maxnsteps = GetMaxNFragSteps();
    *szwrkmem = GetSizeOfPairSection(maxdbstrs, maxnsteps * nTWorkingMemoryVars);
    *szwrkmemccd = GetSizeOfPairSection(maxdbstrs, maxnsteps * nTWorkingMemoryVars);
    *szwrkmemtmalt = GetSizeOfPairSection(maxdbstrs, CUS1_TBSP_DPSCORE_TOP_N_REFINEMENTxMAX_CONFIGS * nTTranformMatrix);
    *szwrkmemtm = GetSizeOfPairSection(maxdbstrs, maxnsteps * nTTranformMatrix);
    *szwrkmemtmibest = GetSizeOfPairSection(maxdbstrs, maxnsteps * nTTranformMatrix);
    *szauxwrkmem = GetSizeOfPairSection(maxdbstrs, maxnsteps * nTAuxWorkingMemoryVars);
    *szwrkmem2 = GetSizeOfPairSection(maxdbstrs, maxnsteps * nTWorkingMemory2Vars);
    // *szdp2alndata = GetSizeOfDP2AlnData(*maxdbstrspass2); *szdp2alns = GetSizeOfDP2Alns(totqrsposs, *maxdbposspass2,
    // *maxdbstrspass2);
    *szdp2alndata = GetSizeOfDP2AlnData(maxdbstrs);// use org. size
    *szdp2alns = GetSizeOfDP2Alns(QueryRows(totqrsposs), maxdbposs, maxdbstrs);// use org. size
    *szglbvars = GetSizeOfGlobVariables(maxdbstrs);
    // }}
    *szovlpos =
        *maxsizeqrsposs + *maxsizeqrsindex +
        *maxsizedbposs + *maxsizedbsindex +
        *sztfmmtcs +
        *szsmatrix +
        *szdpdiag + *szdpbottom + *szdpalnposs + *szdpmaxcoords + *szdpbtckdat +
        *szwrkmem + *szwrkmemccd + *szwrkmemtmalt + *szwrkmemtm + *szwrkmemtmibest +
        *szauxwrkmem + *szwrkmem2 + *szdp2alndata + *szdp2alns +
        *szglbvars;
}

#endif// __CuMemoryBase_h__
