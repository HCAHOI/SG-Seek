// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2023 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#include <string>
#include <vector>

#include "libutil/cnsts.h"
#include "libutil/macros.h"
#include "libutil/CLOptions.h"
#include "libgenp/gproc/gproc.h"
#include "libgenp/gproc/dputils.h"
#include "libgenp/gdats/PM2DVectorFields.h"

#include "libmycu/cucom/cucommon.h"
#include "libmycu/cucom/gputimer.h"
#include "libmycu/cucom/warpscan.cuh"
#include "libmycu/cuproc/cuprocconf.h"
#include "libmycu/culayout/cuconstant.cuh"

#include "libmycu/custages/stagecnsts.cuh"
#include "libmycu/custages/scoring.cuh"
#include "libmycu/custages/transform.cuh"
#include "libmycu/curefine/covariance_dp_refn_complete.cuh"

#include "libmycu/cudp/tile_dp.cuh"
#include "libmycu/cudp/btck2match.cuh"
#include "libmycu/cudp/constrained_btck2match.cuh"
#include "libmycu/cudp/production_match2aln.cuh"

#include "libmycu/cusupsearch/cusupsearch.cuh"
#include "cusupsearch_fin.cuh"

// --soft-refinement: the soft search's iterations, here for the final and production refinements; 0: their grids
static int SoftFinIters() { return CLOptions::GetC_SOFTREFINE(); }

// run_supsearchfin
void supsearchfin::run_supsearchfin(
    const Buffer& b,
    const float d2equiv,
    const float /* scorethld */)
{
    GpuTimer gputimer(b.streamproc);

    MYMSG("supsearchfin::run_supsearchfin", 4);
    static std::string preamb = "supsearchfin::run_supsearchfin: ";

    // produce alignment to refine superposition on:
    supsearchfin_align(b,
        false/* constrainedbtck */);

    // refine superposition at the finest scale
    {
        MYMSG("supsearchfin::supsearchfin_refine", 5);
        static std::string preamb = "supsearchfin::supsearchfin_refine: ";

        // const float scorethld = CLOptions::GetO_S();

        // minimum length among largest
        int minlenmax = myhdmin(b.qystr1len, b.dbstr1len);
        int maxalnmax = minlenmax;// maximum alignment length

        // maximum number of fragment subdivisions
        const int nmaxsubfrags = FRAGREF_NMAXSUBFRAGS;
        // sfragstep, step to traverse subfragments;
        constexpr int sfragstep = FRAGREF_SFRAGSTEP;

        uint nlocsteps = 0;
        nlocsteps = (uint)GetMaxNFragSteps(maxalnmax, sfragstep, b.minfraglen);
        nlocsteps *= nmaxsubfrags;// total number across all fragment lengths

        if(nlocsteps < 1 || b.maxnsteps < nlocsteps)
            throw MYRUNTIME_ERROR(preamb +
            "Invalid number of superposition tests: "+std::to_string(nlocsteps));

        // NOTE: minimum of the largest structures to compare is assumed >=3; step for the SECOND phase to final
        // (finer-scale) refinement;
        constexpr int sfragstepmini = FRAGREF_SFRAGSTEP_mini;
        // max #fragment position factors around an identified position NOTE: multiply maxalnmax by 2 since sub-optimal
        // (first-phase) alignment NOTE: position can be identified, e.g., at the end of alignment!
        uint maxnfragfcts = myhdmin(2 * maxalnmax, CUSFN_TBSP_FIN_REFINEMENT_MAX_NPOSITIONS);
        maxnfragfcts = (maxnfragfcts + sfragstepmini-1) / sfragstepmini;
        uint nlocsteps2 = maxnfragfcts;// total number for ONE fragment length

        if(nlocsteps2 < 1 || b.maxnsteps < nlocsteps2)
            throw MYRUNTIME_ERROR(preamb +
            "Invalid number of superposition tests: "+std::to_string(nlocsteps2));


        // execution configuration for scores initialization: each block processes one query and
        // CUS1_TBSP_SCORE_SET_XDIM references:
        dim3 nthrds_scinit(CUS1_TBSP_SCORE_SET_XDIM,1,1);
        dim3 nblcks_scinit(
            (b.ndbCstrs + CUS1_TBSP_SCORE_SET_XDIM - 1)/CUS1_TBSP_SCORE_SET_XDIM,
            b.nqystrs, myhdmax(nlocsteps, nlocsteps2)/* maxnsteps */);

        // initialize memory for best scores only; if(0.0f < scorethld) {
            InitScores<INITOPT_BEST><<<nblcks_scinit,nthrds_scinit,0,b.streamproc>>>(b, b.minfraglen, false/* checkfragos */);
            MYCUDACHECKLAST;
        // }


        // execution configuration for complete refinement: block processes one subfragment of a certain length of one
        // query-reference pair: NOTE: ndbCstrs and nqystrs cannot be greater than 65535: ensured by JobDispatcher
        // --soft-refinement: the final and production refinements as the soft search (quantization log 41); 0: the
        // fragment grids
        if(0 < SoftFinIters()) nlocsteps = myhdmin(nlocsteps, (uint)FbrSoftStarts());
        dim3 nthrds_arcmpl(CUS1_TBINITSP_COMPLETEREFINE_XDIM,1,1);
        dim3 nblcks_arcmpl(b.ndbCstrs, nlocsteps, b.nqystrs);

        // refine alignment boundaries to improve scores
        FragmentBasedDPAlignmentRefinement<fbrFinal,true/* WRITEFRAGINFO */,false/* CONDITIONAL */>
            <<<nblcks_arcmpl,nthrds_arcmpl,0,b.streamproc>>>(CTPAIRSET, false/* readlocalconv */,
                FRAGREF_NMAXCONVIT/* #iterations until convergence */, b, nmaxsubfrags, 0/* maxnfragfcts */, sfragstep,
                SoftFinIters());
        MYCUDACHECKLAST;

        // execution configuration for finding the maximum among scores calculated for each fragment factor: each block
        // processes one query and CUS1_TBSP_SCORE_MAX_XDIM references:
        dim3 nthrds_scmax(CUS1_TBSP_SCORE_MAX_XDIM,CUS1_TBSP_SCORE_MAX_YDIM,1);
        dim3 nblcks_scmax(
            (b.ndbCstrs + CUS1_TBSP_SCORE_MAX_XDIM - 1)/CUS1_TBSP_SCORE_MAX_XDIM,
            b.nqystrs, 1);

        SaveBestScoreAndTMAmongBests<true/* WRITEFRAGINFO */,true/* GRANDUPDATE */,true/* FORCEWRITEFRAGINFO */>
            <<<nblcks_scmax,nthrds_scmax,0,b.streamproc>>>(
                b.ndbCstrs,  b.maxnsteps, nlocsteps,  b.wrkmemtmibest, b.tfmmem, b.wrkmemaux);
        MYCUDACHECKLAST;
    }

    // produce final alignment of matched positions:
    supsearchfin_align(b,
        true/* constrainedbtck */);

    // produce full alignments for output:
    {
        MYMSG("supsearchfin::supsearchfin_produce_output_alignment", 5);
        static std::string preamb = "supsearchfin::supsearchfin_produce_output_alignment: ";
        static const bool nodeletions = CLOptions::GetO_NO_DELETIONS();

        // execution configuration for producing alignment from matched positions:
        dim3 nthrds_mtch2aln(CUDP_PRODUCTION_ALN_DIM_X,CUDP_PRODUCTION_ALN_DIM_Y,1);
        dim3 nblcks_mtch2aln(b.ndbCstrs,b.nqystrs,1);

        ProductionMatchToAlignment32x<<<nblcks_mtch2aln,nthrds_mtch2aln,0,b.streamproc>>>(CTPAIRSET, nodeletions, d2equiv,
            b);
        MYCUDACHECKLAST;

        // --rank-region-tm: the region of the same matched positions, before anything rewrites them
        if(CLOptions::GetC_REGIONTM()) {
            dim3 nthrds_region(CUDP_REGION_DIM,1,1);
            ProductionRegion<<<nblcks_mtch2aln,nthrds_region,0,b.streamproc>>>(CTPAIRSET, b);
            MYCUDACHECKLAST;
        }
    }

    // refine using production thresholds and calculate final scores for output
    {
        MYMSG("supsearchfin::supsearchfin_produce_output_scores", 5);
        static std::string preamb = "supsearchfin::supsearchfin_produce_output_scores: ";

        // minimum length among largest
        int minlenmax = myhdmin(b.qystr1len, b.dbstr1len);
        int maxalnmax = minlenmax;// maximum alignment length

        // maximum number of fragments subdivisions
        const uint nmaxsubfrags = FRAGREF_NMAXSUBFRAGS;
        // sfragstep, step to traverse subfragments;
        int sfragstep = FRAGREF_SFRAGSTEP;

        uint nlocsteps = 0;
        nlocsteps = (uint)GetMaxNFragSteps(maxalnmax, sfragstep, b.minfraglen);
        nlocsteps *= nmaxsubfrags;// total number across all fragment lengths

        if(nlocsteps < 1 || b.maxnsteps < nlocsteps)
            throw MYRUNTIME_ERROR(preamb +
            "Invalid number of superposition tests: "+std::to_string(nlocsteps));

        // NOTE: minimum of the largest structures to compare is assumed >=3; step for the SECOND phase to production
        // (finer-scale) refinement;
        constexpr int sfragstepmini = FRAGREF_SFRAGSTEP_mini;
        // max #fragment position factors around an identified position NOTE: multiply maxalnmax by 2 since sub-optimal
        // (first-phase) alignment NOTE: position can be identified at the end of alignment!
        uint maxnfragfcts = myhdmin(2 * maxalnmax, CUSFN_TBSP_FIN_REFINEMENT_MAX_NPOSITIONS);
        maxnfragfcts = (maxnfragfcts + sfragstepmini-1) / sfragstepmini;
        uint nlocsteps2 = maxnfragfcts;// total number for ONE fragment length (--refinement=0)

        if(nlocsteps2 < 1 || b.maxnsteps < nlocsteps2)
            throw MYRUNTIME_ERROR(preamb +
            "Invalid number of superposition tests: "+std::to_string(nlocsteps2));

        // execution configuration for scores initialization: each block processes one query and
        // CUS1_TBSP_SCORE_SET_XDIM references:
        dim3 nthrds_scinit(CUS1_TBSP_SCORE_SET_XDIM,1,1);
        dim3 nblcks_scinit(
            (b.ndbCstrs + CUS1_TBSP_SCORE_SET_XDIM - 1)/CUS1_TBSP_SCORE_SET_XDIM,
            b.nqystrs, myhdmax(nlocsteps, nlocsteps2)/* maxnsteps */);

        // initialize memory for best scores only;
        InitScores<INITOPT_BEST><<<nblcks_scinit,nthrds_scinit,0,b.streamproc>>>(b, b.minfraglen, false/* checkfragos */);
        MYCUDACHECKLAST;


        // execution configuration for complete refinement: block processes one subfragment of a certain length of one
        // query-reference pair: NOTE: ndbCstrs and nqystrs cannot be greater than 65535: ensured by JobDispatcher
        if(0 < SoftFinIters()) nlocsteps = myhdmin(nlocsteps, (uint)FbrSoftStarts());
        dim3 nthrds_arcmpl(CUS1_TBINITSP_COMPLETEREFINE_XDIM,1,1);
        dim3 nblcks_arcmpl(b.ndbCstrs, nlocsteps, b.nqystrs);

        FragmentBasedDPAlignmentRefinement<fbrProduction1,true/* WRITEFRAGINFO */,false/* CONDITIONAL */>
            <<<nblcks_arcmpl,nthrds_arcmpl,0,b.streamproc>>>(CTPAIRSET, false/* readlocalconv */,
                FRAGREF_NMAXCONVIT/* #iterations until convergence */, b, nmaxsubfrags, 0/* maxnfragfcts */, sfragstep,
                SoftFinIters());
        MYCUDACHECKLAST;

        // execution configuration for finding the maximum among scores calculated for each fragment factor: each block
        // processes one query and CUS1_TBSP_SCORE_MAX_XDIM references:
        dim3 nthrds_scmax(CUS1_TBSP_SCORE_MAX_XDIM,CUS1_TBSP_SCORE_MAX_YDIM,1);
        dim3 nblcks_scmax(
            (b.ndbCstrs + CUS1_TBSP_SCORE_MAX_XDIM - 1)/CUS1_TBSP_SCORE_MAX_XDIM,
            b.nqystrs, 1);

        ProductionSaveBestScoresAndTMAmongBests
            <true/* WRITEFRAGINFO */, false/* CONDITIONAL */>
                <<<nblcks_scmax,nthrds_scmax,0,b.streamproc>>>(CTPAIRSET, b, nlocsteps);
        MYCUDACHECKLAST;


        // second phase to production (finer-scale) refinement; none after the soft search
        if(0 < SoftFinIters()) {
            gputimer.Mark("final-output");
            return;
        }
        nthrds_arcmpl = dim3(CUS1_TBINITSP_COMPLETEREFINE_XDIM,1,1);
        nblcks_arcmpl = dim3(b.ndbCstrs, nlocsteps2, b.nqystrs);

        FragmentBasedDPAlignmentRefinement<fbrProduction2,false/* WRITEFRAGINFO */,false/* CONDITIONAL */>
            <<<nblcks_arcmpl,nthrds_arcmpl,0,b.streamproc>>>(CTPAIRSET, false/* readlocalconv */,
                FRAGREF_NMAXCONVIT/* #iterations until convergence */, b, nmaxsubfrags, maxnfragfcts, sfragstepmini);
        MYCUDACHECKLAST;

        // repeat finding the maximum among scores calculated for each fragment factor:
        ProductionSaveBestScoresAndTMAmongBests
            <false/* WRITEFRAGINFO */, true/* CONDITIONAL */>
                <<<nblcks_scmax,nthrds_scmax,0,b.streamproc>>>(CTPAIRSET, b, nlocsteps2);
        MYCUDACHECKLAST;
    }


    gputimer.Mark("final-output");

}


// supsearchfin_align
void supsearchfin::supsearchfin_align(
    const Buffer& b,
    const bool constrainedbtck)
{
    MYMSG("supsearchfin::supsearchfin_align", 5);
    static std::string preamb = "supsearchfin::supsearchfin_align: ";

    // execution configuration for extracting matched positions identified during DP:
    dim3 nthrds_mtch(CUDP_MATCHED_DIM_X,CUDP_MATCHED_DIM_Y,1);
    dim3 nblcks_mtch(b.ndbCstrs,b.nqystrs,1);

    dim3 nthrds_const_mtch(CUDP_CONST_MATCH_DIM_X,CUDP_CONST_MATCH_DIM_Y,1);
    dim3 nblcks_const_mtch(b.ndbCstrs,b.nqystrs,1);


    // the DP from each pair's globally best transform (tfmmem), no gap cost
    TileDP tdp = TileDPOf(b, b.tfmmem);
    tdp.tfmsteps = 1;
    RunTileDP<tdpTrace,tdpSup,true,D02IND_SEARCH>(CTPAIRSET, tdp, b.streamproc);

    // produce alignment for superposition
    GpuTimer btcktimer(b.streamproc);
    if(constrainedbtck)
        ConstrainedBtckToMatched32x
            <<<nblcks_const_mtch,nthrds_const_mtch,0,b.streamproc>>>(CTPAIRSET, b);
    else
        BtckToMatched32x<false/* ANCHORRGN */,false/* BANDED */>
            <<<nblcks_mtch,nthrds_mtch,0,b.streamproc>>>(CTPAIRSET, b, 0/* stepnumber */);
    MYCUDACHECKLAST;
    btcktimer.Mark("dp-backtrack");
}
