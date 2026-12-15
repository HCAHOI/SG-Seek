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
#include "libmycu/cudp/tile_dp.cuh"
#include "libmycu/cudp/btck2match.cuh"
#include "libmycu/cusupsearch/cusupsearch.cuh"
#include "curefine.cuh"

// run_refine
template<bool GAP0, bool USESS, int D02IND>
void refine::run_refine(
    const Buffer& b,
    std::map<CGKey,MyCuGraph>& stgraphs,
    const bool /* check_for_low_scores */,
    const float /* scorethld */,
    const int maxndpiters)
{
    // draw alignment using ss information and best superposition:
    refine_dpss_align<GAP0,USESS,D02IND>(b);

    // refine alignment boundaries to improve scores
    supsearch::supsearch_refinefrag<false/* CONDITIONAL */>(b, stgraphs,
        stg1REFINE_INITIAL_DP/* fragments identified by DP */,
        FRAGREF_NMAXCONVIT/* #iterations until convergence */);

    // refine alignment boundaries identified in the previous substage by applying DP; 1. With a gap cost:
    supsearch_dprefine<false/* GAP0 */>(b,
        stgraphs,
        2/* maxndpiters */);

    // 2. No gap cost:
    supsearch_dprefine<true/* GAP0 */>(b,
        stgraphs,
        maxndpiters);
}

// Instantiations
#define INSTANTIATE_refine__run_refine(tpGAP0,tpUSESS,tpD02IND) \
    template void refine::run_refine<tpGAP0,tpUSESS,tpD02IND>( \
    const Buffer& b, \
    std::map<CGKey,MyCuGraph>& stgraphs, \
    const bool check_for_low_scores, \
    const float scorethld, \
    const int maxndpiters);

INSTANTIATE_refine__run_refine(false,true,D02IND_DPSCAN);
INSTANTIATE_refine__run_refine(true,false,D02IND_SEARCH);


// refine_dpss_align
template<bool GAP0, bool USESS, int D02IND>
void refine::refine_dpss_align(const Buffer& b)
{
    GpuTimer gputimer(b.streamproc);

    constexpr float gcost = {GAP0? 0.0f: -1.0f};
    static const float sswgt = 0.5f;

    // execution configuration for extracting matched positions identified during DP:
    dim3 nthrds_mtch(CUDP_MATCHED_DIM_X,CUDP_MATCHED_DIM_Y,1);
    dim3 nblcks_mtch(b.ndbCstrs,b.nqystrs,1);


    // the DP from each pair's globally best transform (tfmmem)
    TileDP tdp = TileDPOf(b, b.tfmmem);
    tdp.tfmsteps = 1;
    tdp.gapcost = gcost;
    tdp.ssweight = sswgt;
    RunTileDP<tdpTrace,(USESS? tdpSupSS: tdpSup),GAP0,D02IND>(CTPAIRSET, tdp, b.streamproc);

    // process the result of DP; split the enclosing interval, never nest inside it
    gputimer.Mark("dp-ss-align");
    BtckToMatched32x<false/* ANCHORRGN */,false/* BANDED */>
        <<<nblcks_mtch,nthrds_mtch,0,b.streamproc>>>(CTPAIRSET, b, 0/* stepnumber */);
    MYCUDACHECKLAST;
    gputimer.Mark("dp-backtrack");

}
