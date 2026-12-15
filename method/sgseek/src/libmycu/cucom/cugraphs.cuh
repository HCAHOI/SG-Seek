// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2023 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#ifndef __cugraphs_cuh__
#define __cugraphs_cuh__

#include "libutil/mybase.h"
#include "libmycu/cucom/cucommon.h"

// struct CGKey: key for associating it with a MyCuGraph graph object
struct CGKey {
    CGKey(): fragbydp_(0), nmaxconvit_(0), sfragndx_(0) {};
    CGKey(int fbydp, int maxncit, int sfragndx)
    : fragbydp_(fbydp), nmaxconvit_(maxncit), sfragndx_(sfragndx) {};
    int fragbydp_;// DP-btained fragment
    int nmaxconvit_;// max #iterations until convergence
    int sfragndx_;// index for subfragment length
};

inline
bool operator<(const CGKey& left, const CGKey& right)
{
    return
        (left.fragbydp_ != right.fragbydp_)
        ? left.fragbydp_ < right.fragbydp_
        : ((left.nmaxconvit_ != right.nmaxconvit_)
            ? left.nmaxconvit_ < right.nmaxconvit_
            : left.sfragndx_ < right.sfragndx_
          )
    ;
}

// ////////////////////////////////////////////////////////////////////////// CLASS Cuda Graph for creating,
// instantiating, and using Cuda graphs
class MyCuGraph {
public:
    MyCuGraph(): instance_(NULL) {}

    // destroy graph instance
    ~MyCuGraph() {Destroy();}

    // destroy before instantiating a new graph
    void Destroy() {
        if(instance_) {
            MYCUDACHECKPASS(cudaGraphExecDestroy(instance_));
            instance_ = NULL;
        }
    }


private:
    cudaGraphExec_t instance_;
};

#endif// __cugraphs_cuh__
