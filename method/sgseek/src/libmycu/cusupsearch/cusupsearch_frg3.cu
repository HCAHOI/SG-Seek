// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2026 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#include <math.h>

#include <string>
#include <vector>
#include <map>

#include "libutil/cnsts.h"
#include "libutil/macros.h"
#include "libutil/CLOptions.h"
#include "libgenp/gproc/gproc.h"
#include "libgenp/gproc/dputils.h"
#include "libgenp/gdats/PM2DVectorFields.h"

#include "libmycu/cucom/cucommon.h"
#include "libmycu/cucom/gputimer.h"
#include "libmycu/cucom/warpscan.cuh"
#include "libmycu/cucom/cugraphs.cuh"
#include "libmycu/cuproc/cuprocconf.h"
#include "libmycu/culayout/cuconstant.cuh"

#include "libmycu/custages/stagecnsts.cuh"
#include "libmycu/custages/scoring.cuh"
#include "libmycu/custages/covariance.cuh"
#include "libmycu/custages/covariance_plus.cuh"
#include "libmycu/custages/covariance_swift_scan.cuh"
#include "libmycu/cusupsearch/cusupsearch.cuh"

#include "libmycu/custgfrg/local_similarity02.cuh"
#include "libmycu/custgfrg/linear_scoring.cuh"
#include "libmycu/custgfrg/linear_scoring2.cuh"
#include "libmycu/custgfrg2/linear_scoring2_complete.cuh"

#include "libmycu/cudp/tile_dp.cuh"
#include "libmycu/cudp/btck2match.cuh"

#include "cusupsearch_frg3.cuh"

// run_supsearchfrg3
void supsearchfrg3::run_supsearchfrg3(
    const Buffer& b,
    std::map<CGKey,MyCuGraph>& stgraphs,
    const int maxndpiters,
    const float /* scorethld */)
{
    MYMSG("supsearchfrg3::run_supsearchfrg3", 4);

    {
        GpuTimer gputimer(b.streamproc);

        MYMSG("supsearchfrg3::supsearchfrg3_extensive_frg_swift", 4);
        static const std::string preamb = "supsearchfrg3::supsearchfrg3_extensive_frg_swift: ";

        const int simthreshold = CLOptions::GetC_TRIGGER();
        static const int startapproachstruct = CLOptions::GetC_StartRuleValue();

        // #iterations on alignment pairs to perform excluding the initial (tfm) and final (score) kernels: 1, 2, or 3:
        static const int napiterations = 2;
        static const bool scoreachiteration = false;
        static const float thrsimilarityperc = (float)simthreshold / 100.0f;
        static const float thrscorefactor = 1.0f;
        static const float locgapcost = CLOptions::GetC_GapCost();

        enum{nfrags = 2};// number of fragments of different length used
        static const int frags[nfrags] = {20, 100};
        // static const int fragndx = 1;//should be the longest!
        static const int fragndx = startapproachstruct? 0: 1;
        // int fraglen = GetNAlnPoss_frg( qystr1len, dbstr1len, 0/*qrypos,unsed*/, 0/*rfnpos,unused*/,
        // 0/*qryfragfct,unsed*/, 0/*rfnfragfct,unused*/, 0/*fraglen index*/);

        const int minnsteps = 10;
        const int qrystepsz = GetFragStepSize_frg_medium(b.qystr1len);
        const int rfnstepsz = GetFragStepSize_frg_medium(b.dbstr1len);
        // set minimum #steps to 10 since length 150 leads to 150/15=10, the largest among #steps for medium-sized
        // structures:
        const int nstepsy = myhdmax(minnsteps, (int)b.qystr1len/qrystepsz + 1);
        const int nstepsx = myhdmax(minnsteps, (int)b.dbstr1len/rfnstepsz + 1);


        // configuration for DP SS: fill in DP matrices for local alignment based on SS match; this will be used for
        // screening for plausible local similarities
        TileDP tdpss = TileDPOf(b, nullptr);
        tdpss.conv0mask = CONVERGED_SCOREDP_bitval | CONVERGED_NOTMPRG_bitval | CONVERGED_LOWTMSC_bitval;
        tdpss.gapcost = locgapcost;
        RunTileDP<tdpLocal,tdpSS,false,D02IND_SEARCH>(CTPAIRSET, tdpss, b.streamproc);

        // One mark named `fragment-swift-scan` covered this whole function, so the group's 4.7 s had no attribution
        // inside it: the profile names ten kernels here and none is worth more than 3.5%.
        gputimer.Mark("frg3-ss-dp");


        // NOTE: InitScores<INITOPT_BEST>...

        // //initialize memory for best scores; InitScores<INITOPT_BEST><<<nblcks_scinit,nthrds_scinit,0,streamproc>>>(
        // ndbCstrs, maxnsteps, 0/*minfraglen(unused)*/, false/*checkfragos*/, wrkmemaux); MYCUDACHECKLAST;


    // //{{the code below unused


        // execution configuration for finding the maximum among scores calculated for each fragment factor: each block
        // processes one query and CUS1_TBSP_SCORE_MAX_XDIM references:
        dim3 nthrds_scmax(CUS1_TBSP_SCORE_MAX_XDIM,CUS1_TBSP_SCORE_MAX_YDIM,1);
        dim3 nblcks_scmax(
            (b.ndbCstrs + CUS1_TBSP_SCORE_MAX_XDIM - 1)/CUS1_TBSP_SCORE_MAX_XDIM,
            b.nqystrs, 1);

        // step number (<=maxnsteps) for efficiently launching numerous processing kernels and calculating scores on the
        // query-reference dimensions:
        int stepnumber = 0;
        int ysndxproc = 0, xsndxproc = 0;// processed indices

        // there are fragment variants; divide max allowed accommodation by 2:
        const uint stepmult = startapproachstruct? 0: 1;
        const uint maxnstepso2 = (b.maxnsteps >> stepmult);
        // the fragment matching below takes wrkmemccd for its wrkmemtm
        Buffer ccd = b;
        ccd.wrkmemtm = b.wrkmemccd;

        for(int ysndx = 0; ysndx < nstepsy; ysndx++)
        {
            // increase #step indices over query and reference structures; maxnsteps is max allowed steps to be
            // processed in parallel simultaneously
            for(int xsndx = 0; xsndx < nstepsx; xsndx++)
            {
                bool lastiteration = (nstepsy <= ysndx + 1) && (nstepsx <= xsndx + 1);

                stepnumber++;

                if(stepnumber < (int)maxnstepso2 && !lastiteration)
                    continue;

                // wrkmemtmibest contains best tfms over all recurses
                supsearchfrg3_score_based_on_fragmatching3_helper(ccd,
                    napiterations,
                    scoreachiteration,
                    thrsimilarityperc,
                    thrscorefactor,
                    frags[fragndx],
                    ysndxproc,
                    xsndxproc,
                    fragndx,
                    (stepnumber << stepmult),
                    b.btckdata);

                // the sweep above is timed from the inside; do not count it twice
                gputimer.Skip();

                gputimer.Mark("frg3-fm-savetop");

                stepnumber = 0;
                ysndxproc = ysndx;
                xsndxproc = ysndx * nstepsx + xsndx + 1;

            }// reference positions
        }// query positions

        gputimer.Mark("frg3-fragmatch");

        // save top CUS1_TBSP_DPSCORE_TOP_N linear-alignment-based superposition configurations for selecting the
        // currently best order-dependent superposition
        SaveTopNScoresAndTMsAmongBests<<<nblcks_scmax,nthrds_scmax,0,b.streamproc>>>(b);
        MYCUDACHECKLAST;
        gputimer.Mark("frg3-topn");


        // configuration for swift DP: calculate optimal order-dependent scores:
        const uint nconfigs = CUS1_TBSP_DPSCORE_TOP_N;
        TileDP tdpsw = TileDPOf(b, b.wrkmemtm);
        tdpsw.btck = nullptr;
        tdpsw.nconfigs = nconfigs;
        tdpsw.ysteps = b.maxnsteps;
        tdpsw.convmask = ~0;// any flag of the configuration's own step
        RunTileDP<tdpScore,tdpSup,true,D02IND_SEARCH>(CTPAIRSET, tdpsw, b.streamproc);

        gputimer.Mark("frg3-swift-dp");

        // (CUS1_TBSP_DPSCORE_TOP_N_REFINEMENT)
        const int nbranches = CLOptions::GetC_NBRANCHES();

        // execution configuration for finding the maximum among dp scores: each block processes one query and
        // CUS1_TBSP_DPSCORE_MAX_XDIM references:
        dim3 nthrds_dpscmax(CUS1_TBSP_DPSCORE_MAX_XDIM,CUS1_TBSP_DPSCORE_MAX_YDIM,1);
        dim3 nblcks_dpscmax(
            (b.ndbCstrs + CUS1_TBSP_DPSCORE_MAX_XDIM - 1)/CUS1_TBSP_DPSCORE_MAX_XDIM,
            b.nqystrs, 1/* one configuration section at the medium depth */);

        // sort the best of the order-dependent scores and save the corresponding tfms:
        SortBestDPscoresAndTMsAmongDPswifts
            <<<nblcks_dpscmax,nthrds_dpscmax,0,b.streamproc>>>(CTPAIRSET, nbranches, b, b.wrkmemtmalt/* out */);
        MYCUDACHECKLAST;
        gputimer.Mark("frg3-swift-sort");

    }

    // process top N best-performing tfms found from the extensive application of spatial index:
    {
        GpuTimer gputimer(b.streamproc);

        MYMSG("supsearchfrg3::supsearchfrg3_refinement_tfmaltconfig", 4);
        static const std::string preamb = "supsearchfrg3::supsearchfrg3_refinement_tfmaltconfig: ";


        // execution configuration for DP-matched positions:
        dim3 nthrds_mtch(CUDP_MATCHED_DIM_X,CUDP_MATCHED_DIM_Y,1);
        dim3 nblcks_mtch(b.ndbCstrs,b.nqystrs,1);


        // configurations to verfy alternatively: (CUS1_TBSP_DPSCORE_TOP_N_REFINEMENT)
        const int nconfigs = CLOptions::GetC_NBRANCHES();

        // process top N best-performing tfms found from the extensive application of spatial index:
        for(int rci = 0; rci < nconfigs; rci++)
        {
            // the DP from configuration rci's transform (wrkmemtmalt), stopped on that configuration's flags too
            TileDP tdpalt = TileDPOf(b, b.wrkmemtmalt);
            tdpalt.tfmsteps = CUS1_TBSP_DPSCORE_TOP_N_REFINEMENTxMAX_CONFIGS;
            tdpalt.tfmstep = tdpalt.convstep = rci;
            tdpalt.convmask = CONVERGED_SCOREDP_bitval | CONVERGED_NOTMPRG_bitval | CONVERGED_LOWTMSC_bitval;
            RunTileDP<tdpTrace,tdpSup,true,D02IND_SEARCH>(CTPAIRSET, tdpalt, b.streamproc);

            // process DP result; split the enclosing interval, never nest inside it
            gputimer.Mark("tfm-alt-refine");
            BtckToMatched32x<false/* ANCHORRGN */,false/* BANDED */>
                <<<nblcks_mtch,nthrds_mtch,0,b.streamproc>>>(CTPAIRSET, b, rci/* stepnumber */);
            MYCUDACHECKLAST;
            gputimer.Mark("dp-backtrack");


            if(rci < 1) {
                supsearch::supsearch_refinefrag<false,SECONDARYUPDATE_UNCONDITIONAL>(b, stgraphs,
                    stg1REFINE_INITIAL_DP/* fragments identified by DP */, FRAGREF_NMAXCONVIT);
            } else {
                supsearch::supsearch_refinefrag<false,SECONDARYUPDATE_CONDITIONAL>(b, stgraphs,
                    stg1REFINE_INITIAL_DP/* fragments identified by DP */, FRAGREF_NMAXCONVIT);
            }
        }// rci
        gputimer.Mark("tfm-alt-refine");

    }

    // refine alignment boundaries identified in the previous substage by applying DP; 1. With a gap cost:
    supsearch_dprefine<false/* GAP0 */,true/* WRKMEMTM1 */>(b,
        stgraphs,
        maxndpiters);

    // 2. No gap cost:
    supsearch_dprefine<true/* GAP0 */>(b,
        stgraphs,
        maxndpiters);
}


// supsearchfrg3_refinement_tfmaltconfig


// supsearchfrg3_score_based_on_fragmatching3: helper method to obtain alignments in a couple of iterations for massive
// number of variants obtained by fragment matching between query and reference structures;
void supsearchfrg3::supsearchfrg3_score_based_on_fragmatching3_helper(
    const Buffer& b,
    const int napiterations,
    const bool scoreachiteration,
    const float thrsimilarityperc,
    const float thrscorefactor,
    const int maxfraglen,
    const int qryfragfct,
    const int rfnfragfct,
    const int fragndx,
    const uint actualnsteps,
    const char* __restrict__ dpscoremtx)
{
    static const int windowsize = CLOptions::GetC_WINDOW();
    // max #aligned positions over the pairs in a portion int minlenmax = myhdmin(qystr1len, dbstr1len); alignment
    // length can be >min due to the linear algorithm:
    const int minlenmax = b.dbstr1len;
    // stack size depends on the length of the structure indexed:
    const uint maxlenmax = myhdmax(b.dbstr1len, b.qystr1len);


    // execution configuration for CCM initialization: each block processes one query and CUS1_TBINITSP_CCDINIT_XFCT
    // references:
    dim3 nthrds_init(CUS1_TBINITSP_CCDINIT_XDIM,1,1);
    dim3 nblcks_init(
        (b.ndbCstrs + CUS1_TBINITSP_CCDINIT_XFCT - 1)/CUS1_TBINITSP_CCDINIT_XFCT,
        b.nqystrs, actualnsteps);

    // execution configuration for reduction: block processes CUS1_TBINITSP_CCMCALC_XDIMLGL positions of one
    // query-reference pair: NOTE: ndbCstrs and nqystrs cannot be greater than 65535: ensured by JobDispatcher
    dim3 nthrds_ccmtx_frg(CUS1_TBINITSP_CCMCALC_XDIM,1,1);
    dim3 nblcks_ccmtx_frg(
        (maxfraglen + CUS1_TBINITSP_CCMCALC_XDIMLGL - 1)/CUS1_TBINITSP_CCMCALC_XDIMLGL,
        b.ndbCstrs, b.nqystrs * actualnsteps);

    // execution configuration for reduction: block processes CUS1_TBINITSP_CCMCALC_XDIMLGL positions of one
    // query-reference pair: NOTE: ndbCstrs and nqystrs cannot be greater than 65535: ensured by JobDispatcher
    dim3 nthrds_ccmtx(CUS1_TBINITSP_CCMCALC_XDIM,1,1);
    dim3 nblcks_ccmtx(
        (minlenmax + CUS1_TBINITSP_CCMCALC_XDIMLGL - 1)/CUS1_TBINITSP_CCMCALC_XDIMLGL,
        b.ndbCstrs, b.nqystrs * actualnsteps);

    // execution configuration for reformatting data: each block processes one query and CUS1_TBINITSP_CCMCOPY_N
    // references:
    dim3 nthrds_copyto(CUS1_TBINITSP_CCMCOPY_N,myhdmax(16,(int)twmvEndOfCCDataExt),1);
    dim3 nblcks_copyto(
        (b.ndbCstrs + CUS1_TBINITSP_CCMCOPY_N - 1)/CUS1_TBINITSP_CCMCOPY_N,
        b.nqystrs, actualnsteps);

    // execution configuration for calculating transformation matrices: each block processes one query and
    // CUS1_TBSP_TFM_N references:
    dim3 nthrds_tfm(CUS1_TBSP_TFM_N,1,1);
    dim3 nblcks_tfm(
        (b.ndbCstrs + CUS1_TBSP_TFM_N - 1)/CUS1_TBSP_TFM_N,
        b.nqystrs, actualnsteps);

    // execution configuration for reformatting data: each block processes one query and CUS1_TBINITSP_CCMCOPY_N
    // references:
    dim3 nthrds_copyfrom(CUS1_TBINITSP_CCMCOPY_N,myhdmax(16,(int)nTTranformMatrix),1);
    dim3 nblcks_copyfrom(
        (b.ndbCstrs + CUS1_TBINITSP_CCMCOPY_N - 1)/CUS1_TBINITSP_CCMCOPY_N,
        b.nqystrs, actualnsteps);

    // execution configuration for calculating provisional scores (reduction)
    dim3 nthrds_locsim(CUSF_TBSP_LOCAL_SIMILARITY_XDIM,CUSF_TBSP_LOCAL_SIMILARITY_YDIM,1);
    dim3 nblcks_locsim(b.ndbCstrs, actualnsteps, b.nqystrs);

    // execution configuration for calculating provisional scores (reduction): block processes one fragment-based
    // configuration of a query-reference pair:
    dim3 nthrds_simeval(CUS1_TBSP_SCORE_FRG2_HALT_CHK_XDIM,1,1);
    dim3 nblcks_simeval(b.ndbCstrs, actualnsteps, b.nqystrs);


    // execution configuration for linearly finding best-matching coordinates at each position (no dp)
    dim3 nthrds_linscos(CUSF_TBSP_INDEX_SCORE_XDIM,1,1);
    dim3 nblcks_linscos((myhdmin((uint)windowsize, b.dbstr1len) +
            CUSF_TBSP_INDEX_SCORE_XDIMLGL - 1)/CUSF_TBSP_INDEX_SCORE_XDIMLGL,
        b.ndbCstrs, b.nqystrs * actualnsteps);

    // dynamically determined stack size for the linscos kernel:
    uint stacksize_linscos = 1;
    if(0 < maxlenmax)
        stacksize_linscos = myhdmin((uint)17, (uint)ceilf(log2f(maxlenmax)) + 1);

    // size of dynamically allocted smem for the linscos kernel
    uint szdsmem_linscos = sizeof(float) * nTTranformMatrix;


    // execution configuration for scores initialization: each block processes one query and CUS1_TBSP_SCORE_SET_XDIM
    // references:
    dim3 nthrds_scinit(CUS1_TBSP_SCORE_SET_XDIM,1,1);
    dim3 nblcks_scinit(
        (b.ndbCstrs + CUS1_TBSP_SCORE_SET_XDIM - 1)/CUS1_TBSP_SCORE_SET_XDIM,
        b.nqystrs, actualnsteps);

    // execution configuration for calculating scores (reduction)
    dim3 nthrds_scores(CUS1_TBSP_SCORE_XDIM,1,1);
    dim3 nblcks_scores(
        (minlenmax + CUS1_TBSP_SCORE_XDIMLGL - 1)/CUS1_TBSP_SCORE_XDIMLGL,
        b.ndbCstrs, b.nqystrs * actualnsteps);

    // execution configuration for saving best performing transformation matrices: each block processes one query and
    // CUS1_TBINITSP_TMSAVE_XFCT references:
    dim3 nthrds_savetm(CUS1_TBINITSP_TMSAVE_XDIM,1,1);
    dim3 nblcks_savetm(
        (b.ndbCstrs + CUS1_TBINITSP_TMSAVE_XFCT - 1)/CUS1_TBINITSP_TMSAVE_XFCT,
        b.nqystrs, actualnsteps);

    // execution configuration for minimum score reduction: block processes all positions of one query-reference pair:
    // NOTE: ndbCstrs and nqystrs cannot be greater than 65535: ensured by JobDispatcher
    dim3 nthrds_findd2(CUS1_TBINITSP_FINDD02_ITRD_XDIM,1,1);
    dim3 nblcks_findd2(b.ndbCstrs, b.nqystrs, actualnsteps);


    // frg3-fragmatch was 3.762 s of a 4.7 s group and the profile named three of its dozen kernels.
    GpuTimer fmtimer(b.streamproc);

    // reset alignment lengths;
    InitScores<INITOPT_NALNPOSS|INITOPT_CONVFLAG_SCOREDP>
        <<<nblcks_scinit,nthrds_scinit,0,b.streamproc>>>(b, 0/* minfraglen(unused) */, false/* checkfragos */);
    MYCUDACHECKLAST;

    {
        static const int startapproachstruct = CLOptions::GetC_StartRuleValue();

        // execution configuration for reduction:
        dim3 nthrds_ccmtx_aln(CUS1_TBINITSP_CCMCALC_XDIM,1,1);
        // dim3 nthrds_ccmtx_aln(CUSF_TBSP_INITIAL_ALN_CCM_XDIM,CUSF_TBSP_INITIAL_ALN_CCM_YDIM,1);
        dim3 nblcks_ccmtx_aln(b.ndbCstrs, actualnsteps, b.nqystrs);

        // NOTE: when thrsimilarityperc<=0, the convergence flag is distributed:
        CalcLocalSimilarity2_frg2<<<nblcks_locsim,nthrds_locsim,0,b.streamproc>>>(CTPAIRSET, thrsimilarityperc,
            startapproachstruct, b, qryfragfct, rfnfragfct, fragndx, dpscoremtx);
        MYCUDACHECKLAST;

        // initialize memory for calculating cross covariance matrices
        InitCCData<CHCKCONV_CHECK><<<nblcks_init,nthrds_init,0,b.streamproc>>>(b);
        MYCUDACHECKLAST;

        // calculate cross-covariance matrices with unrolling
        CalcCCMatrices64LocallyAligned64<<<nblcks_ccmtx_aln,nthrds_ccmtx_aln,0,b.streamproc>>>(CTPAIRSET,
            startapproachstruct, (thrsimilarityperc), b, qryfragfct, rfnfragfct, dpscoremtx);
        MYCUDACHECKLAST;

        // copy CC data to section 2 of working memory to enable efficient structure-specific calculation:
        CopyCCDataToWrkMem2_frg2<READNPOS_READ><<<nblcks_copyto,nthrds_copyto,0,b.streamproc>>>(CTPAIRSET,
            startapproachstruct, b, qryfragfct, rfnfragfct, fragndx);
        MYCUDACHECKLAST;

        CalcTfmMatrices_DynamicOrientation<<<nblcks_tfm,nthrds_tfm,0,b.streamproc>>>(CTPAIRSET, b);
        MYCUDACHECKLAST;

        // copy CC data from section 2 of working memory back for efficient calculation
        CopyTfmMtsFromWrkMem2<<<nblcks_copyfrom,nthrds_copyfrom,0,b.streamproc>>>(
            b.ndbCstrs,  b.maxnsteps,  b.wrkmem2/* in */, b.wrkmemtm/* out */);
        MYCUDACHECKLAST;
    }

    fmtimer.Mark("frg3-fm-initial");

    for(int n = 0; n < napiterations; n++)
    {
        bool secstrmatchaln = (n+1 < napiterations);
        bool reversetfms = !scoreachiteration && (n+1 < napiterations);
        bool writeqrypss = !reversetfms;// write query positions

        {
            static const int startapproachstruct = CLOptions::GetC_StartRuleValue();
            static const int windowsize = CLOptions::GetC_WINDOW();

            if(secstrmatchaln)
                ProduceAlignmentUsingDynamicIndex2<1/* SECSTRFILT */>
                    <<<nblcks_linscos,nthrds_linscos,szdsmem_linscos,b.streamproc>>>(CTPAIRSET,
                        (int)stacksize_linscos, writeqrypss, windowsize, startapproachstruct, b, qryfragfct,
                        rfnfragfct);
            else
                ProduceAlignmentUsingDynamicIndex2<0/* SECSTRFILT */>
                    <<<nblcks_linscos,nthrds_linscos,szdsmem_linscos,b.streamproc>>>(CTPAIRSET,
                        (int)stacksize_linscos, writeqrypss, windowsize, startapproachstruct, b, qryfragfct,
                        rfnfragfct);
            MYCUDACHECKLAST;
        }

        fmtimer.Mark("frg3-fm-align");

        supsearchfrg3_fragmatching3_superposition3(b,
            reversetfms,
            nblcks_init,
            nthrds_init,
            nblcks_ccmtx,
            nthrds_ccmtx,
            nblcks_copyto,
            nthrds_copyto,
            nblcks_copyfrom,
            nthrds_copyfrom,
            nblcks_tfm,
            nthrds_tfm);

        fmtimer.Mark("frg3-fm-superpose");

        if(reversetfms) continue;

        {
            // initialize memory for current scores only;
            InitScores<INITOPT_CURRENT><<<nblcks_scinit,nthrds_scinit,0,b.streamproc>>>(b, 0/* minfraglen(unused) */,
                false/* checkfragos */);
            MYCUDACHECKLAST;

            // calculate scores and temporarily save distances
            if(nblcks_scores.x == 1) {
                const dim3 blocks(1, nblcks_scores.y, nblcks_scores.z);
                CalcScoresSWFTWarp<<<blocks,32,0,b.streamproc>>>(CTPAIRSET, b);
            } else {
                CalcScoresUnrl_SWFTscanProgressive<SAVEPOS_NOSAVE/* SAVEPOS_SAVE */,CHCKALNLEN_NOCHECK>
                    <<<nblcks_scores,nthrds_scores,0,b.streamproc>>>(CTPAIRSET, b);
            }
            MYCUDACHECKLAST;

            // save scores and tfms
            SaveBestScoreAndTM<false/* WRITEFRAGINFO */>
                <<<nblcks_savetm,nthrds_savetm,0,b.streamproc>>>(b, 0/* sfragstep(unused) */);
            MYCUDACHECKLAST;
        }

        fmtimer.Mark("frg3-fm-score");

        if(scoreachiteration && (n+1 < napiterations)) {
            // revert tfms for indexed alignment:
            supsearchfrg3_fragmatching3_superposition3(b,
                true/* reversetfms */,
                nblcks_init,
                nthrds_init,
                nblcks_ccmtx,
                nthrds_ccmtx,
                nblcks_copyto,
                nthrds_copyto,
                nblcks_copyfrom,
                nthrds_copyfrom,
                nblcks_tfm,
                nthrds_tfm);

            fmtimer.Mark("frg3-fm-superpose");
        }
    }
}


// supsearchfrg3_fragmatching3_superposition3: subiteration 1 of obtaining superpositions based on resulting alignments;
inline
void supsearchfrg3::supsearchfrg3_fragmatching3_superposition3(
    const Buffer& b,
    const bool reversetfms,

    const dim3& nblcks_init,
    const dim3& nthrds_init,
    const dim3& nblcks_ccmtx,
    const dim3& nthrds_ccmtx,
    const dim3& nblcks_copyto,
    const dim3& nthrds_copyto,
    const dim3& nblcks_copyfrom,
    const dim3& nthrds_copyfrom,
    const dim3& nblcks_tfm,
    const dim3& nthrds_tfm)
{
    // initialize memory for calculating cross covariance matrices
    InitCCData<CHCKCONV_CHECK><<<nblcks_init,nthrds_init,0,b.streamproc>>>(b);
    MYCUDACHECKLAST;

    // calculate cross-covariance matrices with unrolling
    CalcCCMatrices64_SWFTscan<<<nblcks_ccmtx,nthrds_ccmtx,0,b.streamproc>>>(CTPAIRSET, b);
    MYCUDACHECKLAST;

    // copy CC data to section 2 of working memory to enable efficient structure-specific calculation; READNPOS_NOREAD,
    // do not verify whether #positions on which tfms are calculated has changed:
    CopyCCDataToWrkMem2_SWFTscan<READNPOS_NOREAD>
        <<<nblcks_copyto,nthrds_copyto,0,b.streamproc>>>(b);
    MYCUDACHECKLAST;

    if(reversetfms)
        CalcTfmMatrices_DynamicOrientation<<<nblcks_tfm,nthrds_tfm,0,b.streamproc>>>(CTPAIRSET, b);
    else
        CalcTfmMatrices<<<nblcks_tfm,nthrds_tfm,0,b.streamproc>>>(CTPAIRSET, b);
    MYCUDACHECKLAST;

    // copy CC data from section 2 of working memory back for efficient calculation
    CopyTfmMtsFromWrkMem2<<<nblcks_copyfrom,nthrds_copyfrom,0,b.streamproc>>>(
        b.ndbCstrs,  b.maxnsteps,  b.wrkmem2/* in */, b.wrkmemtm/* out */);
    MYCUDACHECKLAST;
}
