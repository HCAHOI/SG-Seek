// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2023 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#include <string>
#include <vector>
#include <map>

#include "libutil/cnsts.h"
#include "libutil/macros.h"
#include "libutil/CLOptions.h"
#include "libgenp/gproc/gproc.h"
#include "libgenp/gproc/PairMask.h"
#include "libgenp/gproc/dputils.h"
#include "libgenp/gdats/PM2DVectorFields.h"

#include "libmycu/cucom/cucommon.h"
#include "libmycu/cucom/gputimer.h"
#include "libmycu/cucom/warpscan.cuh"
#include "libmycu/cucom/cugraphs.cuh"
#include "libmycu/cuproc/cuprocconf.h"
#include "libmycu/culayout/cuconstant.cuh"

#include "libmycu/custages/fragment.cuh"
#include "libmycu/custages/stagecnsts.cuh"
#include "libmycu/custages/covariance.cuh"
#include "libmycu/custages/covariance_plus.cuh"
#include "libmycu/custages/covariance_refn.cuh"
#include "libmycu/custages/covariance_dp_refn.cuh"
#include "libmycu/curefine/covariance_complete.cuh"
#include "libmycu/curefine/covariance_refn_complete.cuh"
#include "libmycu/curefine/covariance_dp_refn_complete.cuh"
#include "libmycu/custages/transform.cuh"
#include "libmycu/custages/scoring.cuh"
#include "libmycu/cudp/tile_dp.cuh"
#include "libmycu/cudp/btck2match.cuh"
#include "cusupsearch.cuh"

// preinitialize1: initialize memory before starting calculations
void supsearch::preinitialize1(const Buffer& b)
{
    // execution configuration for tfm matrix initialization: each block processes one query and
    // CUS1_TBINITSP_TFMINIT_XFCT references:
    dim3 nthrds_tfminitibest(CUS1_TBINITSP_TFMINIT_XDIM,1,1);
    dim3 nblcks_tfminitibest(
        (b.ndbCstrs + CUS1_TBINITSP_TFMINIT_XFCT - 1)/CUS1_TBINITSP_TFMINIT_XFCT,
        b.nqystrs, b.maxnsteps);

    dim3 nthrds_tfminit(CUS1_TBINITSP_TFMINIT_XDIM,1,1);
    dim3 nblcks_tfminit(
        (b.ndbCstrs + CUS1_TBINITSP_TFMINIT_XFCT - 1)/CUS1_TBINITSP_TFMINIT_XFCT,
        b.nqystrs, 1);

    // execution configuration for scores initialization: each block processes one query and CUS1_TBSP_SCORE_SET_XDIM
    // references:
    dim3 nthrds_scinit(CUS1_TBSP_SCORE_SET_XDIM,1,1);
    dim3 nblcks_scinit(
        (b.ndbCstrs + CUS1_TBSP_SCORE_SET_XDIM - 1)/CUS1_TBSP_SCORE_SET_XDIM,
        b.nqystrs, b.maxnsteps);

    // initialize memory for scores (once in the stage);
    InitWithTypeCompatibility<<<nblcks_scinit,nthrds_scinit,0,b.streamproc>>>(CTPAIRSET, b);
        // InitScores<INITOPT_ALL><<<nblcks_scinit,nthrds_scinit,0,streamproc>>>( ndbCstrs, maxnsteps, minfraglen,
        // false/*checkfragos*/, wrkmemaux);
    MYCUDACHECKLAST;

    // initialize memory for transformation matrices (once in the stage);
    InitTfmMatrices<<<nblcks_tfminitibest,nthrds_tfminitibest,0,b.streamproc>>>(CTPAIRSET, b, FRAGREF_SFRAGSTEP,
        false/* checkfragos */);
    MYCUDACHECKLAST;

    // initialize memory for final transformation matrices;
    InitGTfmMatricesAndAData<<<nblcks_tfminit,nthrds_tfminit,0,b.streamproc>>>(b);
    MYCUDACHECKLAST;
 }

// run_supsearch
void supsearch::run_supsearch(
    const Buffer& b,
    std::map<CGKey,MyCuGraph>& stgraphs,
    const int maxndpiters,
    const float /* scorethld */)
{
    // find best scoring aligned gapless fragment
    {
        GpuTimer gputimer(b.streamproc);

        // NOTE: minlen, minimum of the largest structures to compare, assumed >=3 minimum length among largest
        int minlenmax = myhdmin(b.qystr1len, b.dbstr1len);
        // minimum length among smallest
        int minlenmin = myhdmin(b.qystrnlen, b.dbstrnlen);
        int minalnmin = myhdmax(minlenmin >> 1, 5);
        int n1 = minalnmin - b.dbstr1len;
        int n2 = b.qystr1len - minalnmin;

        uint maxnsteps1 = 0;

        // the grid's z dimension packs (query, fragment step) and caps at 65535, so a portion with many queries
        // processes fewer steps per launch and loops more times instead.
        uint stepsperlaunch = b.maxnsteps;
        if(b.nqystrs && 65535u / b.nqystrs < stepsperlaunch) stepsperlaunch = 65535u / b.nqystrs;
        if(stepsperlaunch < 1) stepsperlaunch = 1;
        const int maxlocsteps = (int)stepsperlaunch;

        // launch kernels to process a bulk of maxlocsteps fragments over all query-reference pairs in the portion:
        int firstround = 1;
        for(; n1 <= n2; n1 += maxlocsteps)
        {
            // reduce #thread blocks to be launched if maxlocsteps implies exceeding the limit
            int nlocsteps =
                (n1 + maxlocsteps <= n2)? maxlocsteps: n2 - n1 + 1;

            if(!maxnsteps1) maxnsteps1 = nlocsteps;

            // execution configuration for complete fragment identification
            dim3 nthrds_ficmpl(CUS1_TBINITSP_FRAGLANE_XDIM,1,1);
            dim3 nblcks_ficmpl(b.ndbCstrs,
                (nlocsteps + CUS1_TBINITSP_FRAGLANE_XDIM - 1) / CUS1_TBINITSP_FRAGLANE_XDIM,
                b.nqystrs);
            const int arg3 = nlocsteps;

            FindGaplessAlignedFragment<false/* TFM_DINV */>
                <<<nblcks_ficmpl,nthrds_ficmpl,0,b.streamproc>>>(CTPAIRSET, b, n1/* arg1 */, 1/* arg2: the fragment step */,
                    arg3, firstround);
            firstround = 0;
        }

        // execution configuration for finding the maximum among scores calculated for each fragment factor: each block
        // processes one query and CUS1_TBSP_SCORE_MAX_XDIM references:
        dim3 nthrds_scmax(CUS1_TBSP_SCORE_MAX_XDIM,CUS1_TBSP_SCORE_MAX_YDIM,1);
        dim3 nblcks_scmax(
            (b.ndbCstrs + CUS1_TBSP_SCORE_MAX_XDIM - 1)/CUS1_TBSP_SCORE_MAX_XDIM,
            b.nqystrs, 1);

        // SGSEEK_FRAGTOPK keeps the k candidates the windowed ranking puts first and scores only those. The ranking
        // costs one pass over each diagonal; the scoring it replaces costs six.
        SaveBestScoreAmongBests<<<nblcks_scmax,nthrds_scmax,0,b.streamproc>>>(b, maxnsteps1);
        MYCUDACHECKLAST;
        gputimer.Mark("fragment-search");

    }

    // refine fragment boundaries to improve scores
    supsearch_refinefrag<false/* CONDITIONAL */>(b,
        stgraphs,
        stg1REFINE_INITIAL/* fragments identified initially */,
        FRAGREF_NMAXCONVIT/* #iterations until convergence */);

    // refine alignment boundaries identified in the previous substage by applying DP
    supsearch_dprefine<true/* GAP0 */>(b,
        stgraphs,
        maxndpiters);
}


// supsearch_refinefrag
template<bool CONDITIONAL, int SECONDARYUPDATE>
void supsearch::supsearch_refinefrag(
    const Buffer& b,
    std::map<CGKey,MyCuGraph>& /* stgraphs */,
    const int fragbydp,
    const int nmaxconvit)
{
    GpuTimer gputimer(b.streamproc);

// if(fragbydp == stg1REFINE_INITIAL) // NOTE
        supsearch_refinefrag_helper2<CONDITIONAL,SECONDARYUPDATE>(b,
        fragbydp,
        nmaxconvit);
    gputimer.Mark("superposition-refine");

}

// Instantiations
#define INSTANTIATE_supsearch__supsearch_refinefrag(tpCONDITIONAL,SECONDARYUPDATE) \
    template void supsearch::supsearch_refinefrag<tpCONDITIONAL,SECONDARYUPDATE>( \
        const Buffer& b, \
        std::map<CGKey,MyCuGraph>& stgraphs, \
        const int fragbydp, \
        const int nmaxconvit);

INSTANTIATE_supsearch__supsearch_refinefrag(true,SECONDARYUPDATE_NOUPDATE);
INSTANTIATE_supsearch__supsearch_refinefrag(false,SECONDARYUPDATE_NOUPDATE);
INSTANTIATE_supsearch__supsearch_refinefrag(false,SECONDARYUPDATE_UNCONDITIONAL);
INSTANTIATE_supsearch__supsearch_refinefrag(false,SECONDARYUPDATE_CONDITIONAL);

// supsearch_refinefrag_helper2
template<bool CONDITIONAL, int SECONDARYUPDATE>
void supsearch::supsearch_refinefrag_helper2(
    const Buffer& b,
    const int fragbydp,
    const int nmaxconvit)
{
    static std::string preamb = "supsearch::supsearch_refinefrag_helper2: ";
    // NOTE: minimum of the largest structures to compare is assumed >=3 minimum length among largest
    int minlenmax = myhdmin(b.qystr1len, b.dbstr1len);
// //minimum length among smallest int minlenmin = myhdmin(qystrnlen, dbstrnlen); int minalnmin = myhdmax(minlenmin >>
// 1, 5);
    // maximum alignment length can be minimum of the lengths
    int maxalnmax = minlenmax;
// int n1 = minalnmin - dbstr1len; int n2 = qystr1len - minalnmin;

    // maximum number of subdivisions of identified fragments (for all structures in the portion)
    const int nmaxsubfrags = FRAGREF_NMAXSUBFRAGS;
    // sfragstep, step to traverse subfragments;
    const int sfragstep = FRAGREF_SFRAGSTEP;
    // NOTE: frag info is written only at the stage of final refinement (before production); this saves a lot of simple
    // writes to gmem!
    constexpr bool WRITEFRAGINFO = false;// true

    if(fragbydp == stg1REFINE_INITIAL) {
        // execution configuration for scores initialization: each block processes one query and
        // CUS1_TBSP_SCORE_SET_XDIM references:
        dim3 nthrds_scinit(CUS1_TBSP_SCORE_SET_XDIM,1,1);
        dim3 nblcks_scinit(
            (b.ndbCstrs + CUS1_TBSP_SCORE_SET_XDIM - 1)/CUS1_TBSP_SCORE_SET_XDIM,
            b.nqystrs, b.maxnsteps);

        // initialize memory for best scores only;
        InitScores<INITOPT_BEST><<<nblcks_scinit,nthrds_scinit,0,b.streamproc>>>(b, b.minfraglen, false/* checkfragos */);
        MYCUDACHECKLAST;
    }

// //reset convergence flag

    int nlocsteps = 0;
// / for(int sfragndx = 0
    nlocsteps = GetMaxNFragSteps(maxalnmax, sfragstep, b.minfraglen);
    nlocsteps *= nmaxsubfrags;// total number across all fragment lengths

    // --soft-refinement: the DP iterations' refinement as the soft search (--soft-starts starts, fixed iterations;
    // quantization logs 39-42); 0: the fragment grid
    const int softiters = CLOptions::GetC_SOFTREFINE();
    const bool softly = 0 < softiters && fragbydp != stg1REFINE_INITIAL;
    if(softly) nlocsteps = myhdmin(nlocsteps, FbrSoftStarts());

    if(nlocsteps < 1 || (int)b.maxnsteps < nlocsteps)
        throw MYRUNTIME_ERROR(preamb +
        "Invalid number of superposition tests: "+std::to_string(nlocsteps));


    // execution configuration for complete refinement: block processes one subfragment of a certain length of one
    // query-reference pair: NOTE: ndbCstrs and nqystrs cannot be greater than 65535: ensured by JobDispatcher
    dim3 nthrds_arcmpl(CUS1_TBINITSP_COMPLETEREFINE_XDIM,1,1);
    dim3 nblcks_arcmpl(b.ndbCstrs, nlocsteps, b.nqystrs);

    if(fragbydp == stg1REFINE_INITIAL) {
        FragmentBasedAlignmentRefinement<WRITEFRAGINFO,false/* TFM_DINV */>
            <<<nblcks_arcmpl,nthrds_arcmpl,0,b.streamproc>>>(CTPAIRSET, nmaxconvit, b, nmaxsubfrags, sfragstep,
                maxalnmax);
    } else if(fragbydp == stg1REFINE_INITIAL_DP) {
        FragmentBasedDPAlignmentRefinement<fbrIterative,WRITEFRAGINFO,CONDITIONAL>
            <<<nblcks_arcmpl,nthrds_arcmpl,0,b.streamproc>>>(CTPAIRSET, false/* readlocalconv */, nmaxconvit, b,
                nmaxsubfrags, 0/* maxnfragfcts */, sfragstep, softly? softiters: 0);
    } else if(fragbydp == stg1REFINE_ITERATIVE_DP) {
        FragmentBasedDPAlignmentRefinement<fbrIterative,WRITEFRAGINFO,CONDITIONAL>
            <<<nblcks_arcmpl,nthrds_arcmpl,0,b.streamproc>>>(CTPAIRSET, true/* readlocalconv */, nmaxconvit, b,
                nmaxsubfrags, 0/* maxnfragfcts */, sfragstep, softly? softiters: 0);
    } else
        throw MYRUNTIME_ERROR(preamb +
        "Unknown alignment refinement strategy: "+std::to_string(fragbydp));


    // execution configuration for finding the maximum among scores calculated for each fragment factor: each block
    // processes one query and CUS1_TBSP_SCORE_MAX_XDIM references:
    dim3 nthrds_scmax(CUS1_TBSP_SCORE_MAX_XDIM,CUS1_TBSP_SCORE_MAX_YDIM,1);
    dim3 nblcks_scmax(
        (b.ndbCstrs + CUS1_TBSP_SCORE_MAX_XDIM - 1)/CUS1_TBSP_SCORE_MAX_XDIM,
        b.nqystrs, 1);

    // SGSEEK_REFNTOPK: keep only the k candidates the first-superposition ranking puts first,

    SaveBestScoreAndTMAmongBests
        <WRITEFRAGINFO,true/* GRANDUPDATE */,false/* FORCEWRITEFRAGINFO */,SECONDARYUPDATE>
        <<<nblcks_scmax,nthrds_scmax,0,b.streamproc>>>(
            b.ndbCstrs,  b.maxnsteps, nlocsteps,
            b.wrkmemtmibest, b.tfmmem, b.wrkmemaux,  b.wrkmemtm);
    MYCUDACHECKLAST;
}


// supsearch_dprefine
template<bool GAP0, bool WRKMEMTM1>
void supsearch::supsearch_dprefine(
    const Buffer& b,
    std::map<CGKey,MyCuGraph>& stgraphs,
    const int maxndpiters)
{
    // NOTE
// //maximum alignment length can be minimum of the lengths int maxalnmax = minlenmax; int n1 = minalnmin - dbstr1len;
// int n2 = qystr1len - minalnmin;

// enum{ncosts = 2}; static const float gcosts[ncosts] = {-0.6f, 0.0f};
    enum{ncosts = 1};
    static const float gcosts[ncosts] = {GAP0? 0.0f: -0.6f};

    constexpr bool vANCHORRGN = false;// using anchor region
    constexpr bool vBANDED = false;// banded alignment

    // execution configuration for scores initialization: each block processes one query and CUS1_TBSP_SCORE_SET_XDIM
    // references:
    dim3 nthrds_scinit(CUS1_TBSP_SCORE_SET_XDIM,1,1);
    dim3 nblcks_scinit(
        (b.ndbCstrs + CUS1_TBSP_SCORE_SET_XDIM - 1)/CUS1_TBSP_SCORE_SET_XDIM,
        b.nqystrs, b.maxnsteps);

    // execution configuration for operating on scores at a fragment factor position of 0: each block processes one
    // query and CUS1_TBSP_SCORE_SET_XDIM references:
    dim3 nthrds_scinit0(CUS1_TBSP_SCORE_SET_XDIM,1,1);
    dim3 nblcks_scinit0(
        (b.ndbCstrs + CUS1_TBSP_SCORE_SET_XDIM - 1)/CUS1_TBSP_SCORE_SET_XDIM,
        b.nqystrs, 1);

    // execution configuration for extracting matched positions identified during DP:
    dim3 nthrds_mtch(CUDP_MATCHED_DIM_X,CUDP_MATCHED_DIM_Y,1);
    dim3 nblcks_mtch(b.ndbCstrs, b.nqystrs, 1);


    // initialize memory for best scores only;
    InitScores<INITOPT_BEST><<<nblcks_scinit,nthrds_scinit,0,b.streamproc>>>(b, b.minfraglen, false/* checkfragos */);
    MYCUDACHECKLAST;


    for(int gi = 0; gi < ncosts; gi++)
    {
        // reset the score convergence flag first;
        InitScores<INITOPT_CONVFLAG_FRAGREF|INITOPT_CONVFLAG_SCOREDP>
            <<<nblcks_scinit,nthrds_scinit,0,b.streamproc>>>(b, b.minfraglen, false/* checkfragos */);
        MYCUDACHECKLAST;

        for(int dpi = 0; dpi < maxndpiters; dpi++)
        {
            // the first DP of the first cost reads its transforms from wrkmemtm (WRKMEMTM1)
            Buffer dp = b;
            if(WRKMEMTM1 && gi < 1 && dpi < 1) dp.wrkmemtmibest = b.wrkmemtm;
            RunDP<GAP0>(dp, gcosts[gi]);

            // proces the result of DP; stepnumber==0: write aligned positions at field 0:
            GpuTimer btcktimer(b.streamproc);
            BtckToMatched32x<vANCHORRGN,vBANDED>
                <<<nblcks_mtch,nthrds_mtch,0,b.streamproc>>>(CTPAIRSET, b, 0/* stepnumber */);
            MYCUDACHECKLAST;
            btcktimer.Mark("dp-backtrack");


            supsearch_refinefrag<false/* CONDITIONAL */>(b,
                stgraphs,
                stg1REFINE_ITERATIVE_DP/* fragments identified by DP */,
                FRAGREF_NMAXCONVIT/* #iterations until convergence */);


            if(0 < dpi)
                CheckScoreConvergence<<<nblcks_scinit,nthrds_scinit,0,b.streamproc>>>(b);
            MYCUDACHECKLAST;


            if(dpi+1 < maxndpiters)
                SaveLastScore0<<<nblcks_scinit0,nthrds_scinit0,0,b.streamproc>>>(b);
            MYCUDACHECKLAST;
        }
    }

    // reset the score convergence flag for the steps to follow not to halt
    InitScores<INITOPT_CONVFLAG_SCOREDP>
        <<<nblcks_scinit,nthrds_scinit,0,b.streamproc>>>(b, b.minfraglen, false/* checkfragos */);
    MYCUDACHECKLAST;
}

// Instantiations
#define INSTANTIATE_supsearch__supsearch_dprefine(tpGAP0,tpWRKMEMTM1) \
    template void supsearch::supsearch_dprefine<tpGAP0,tpWRKMEMTM1>( \
        const Buffer& b, \
        std::map<CGKey,MyCuGraph>& stgraphs, \
        const int maxndpiters);

INSTANTIATE_supsearch__supsearch_dprefine(true,false);
INSTANTIATE_supsearch__supsearch_dprefine(false,false);
INSTANTIATE_supsearch__supsearch_dprefine(false,true);

// RunDP: the DP over the buffer's pairs (tile_dp), each from its iteration-best transform (wrkmemtmibest)
template<bool GAP0>
void supsearch::RunDP(const Buffer& b, const float gapcost)
{
    // Timed from the inside, so the group covers every call site. They do not nest: supsearch_refinefrag does not run
    // DP.
    GpuTimer gputimer(b.streamproc);
    TileDP tdp = TileDPOf(b, b.wrkmemtmibest);
    tdp.convmask = CONVERGED_SCOREDP_bitval | CONVERGED_NOTMPRG_bitval | CONVERGED_LOWTMSC_bitval;
    tdp.gapcost = gapcost;
    RunTileDP<tdpTrace,tdpSup,GAP0,D02IND_SEARCH>(CTPAIRSET, tdp, b.streamproc);
    gputimer.Mark("dp-recurrence");
}
