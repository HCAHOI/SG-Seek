// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2023 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#ifndef __CuBatch_h__
#define __CuBatch_h__

#include "libutil/mybase.h"

#include <cmath>
#include <cstdint>
#include <stdio.h>
#include <stdlib.h>

#include <string>
#include <memory>
#include <mutex>

#include <cuda.h>
#include <cuda_runtime_api.h>

#include "tsafety/TSCounterVar.h"

#include "libutil/CLOptions.h"
#include "libgenp/gdats/PMBatchStrData.h"
#include "libmycu/cucom/cucommon.h"
#include "libmycu/culayout/CuDeviceMemory.cuh"
// #include "libmycu/cusco/CuBatchSM.cuh" #include "libmycu/cudp/CuBatchDP.cuh"
#include "libgenp/goutp/TdFinalizer.h"

// ////////////////////////////////////////////////////////////////////////// CLASS CuBatch Batch computation of
// structure alignment using the CUDA architecture
class CuBatch
{
    enum {
        // gather buffers: three, the launcher gathering portion k+2 while the finalizer may still read portion k's
        NBATCHSTRDATA = 3
    };

public:
    CuBatch(
        size_t ringsize,
        CuDeviceMemory* dmem,
        size_t portiondatasize, size_t portiondatalen, size_t portionnstrs
    );

    virtual ~CuBatch();

    // the query upload, once per portion into the current buffer: the fields staged in this launcher's pinned buffer
    // and queued on its stream without a synchronization (streaming-worker design, steps 2-3)
    void TransferQueryPMDataStreamed(char** querypmbeg, char** querypmend);

    void ProcessPairset(
        float scorethld,
        int qrysernrbeg,
        const char** querydesc,
        char** querypmbeg,
        char** querypmend,
        const char** bdbCdesc,
        char** bdbCpmbeg,
        char** bdbCpmend,
        TSCounterVar* qrscnt,
        TSCounterVar* cnt
    );

    void CheckFinalizer() {
        int rspcode = cbpfin_->GetResponse();
        if(rspcode == CUBPTHREAD_MSG_ERROR)
            throw MYRUNTIME_ERROR("CuBatch: Finalizer terminated with errors.");
    }

    size_t GetCurrentMaxDbPos() const { return dmem_->GetCurrentMaxDbPos(); }
    size_t GetCurrentMaxNDbStrs() const { return dmem_->GetCurrentMaxNDbStrs(); }

protected:
    void SetCurrentDbxPadding( unsigned int value ) { curdbxpad_ = value; }

    // the sections of this launcher's area, in the current device buffer (buffer_: the pairset loop alternates it per
    // portion)
    size_t GetArenaSectionOffset(int sec) const {return dmem_->GetArenaSectionOffset(sec, buffer_);}
    // this launcher's pairset-state table (cuconstant.cuh) for the current buffer
    unsigned int GetPairsetBuffer() const {return dmem_->GetPairsetBuffer(buffer_);}
    char* GetArenaSectionAddress(int sec) const {
        return dmem_->GetArena()+dmem_->GetArenaSectionOffset(sec, buffer_);
    }

    const std::string& GetDeviceName() const {return dmem_->GetDeviceName();}


    void TransferResultsStreamed(
        double tdrtn,
        float scorethld,
        int qrysernrbeg,
        size_t nqyposs, size_t nqystrs,
        size_t ndbCposs, size_t ndbCstrs,
        const char** querydesc,
        char** querypmbeg,
        char** querypmend,
        const char** bdbCdesc,
        char** bdbCpmbeg,
        char** bdbCpmend,
        TSCounterVar* qrscnt,
        TSCounterVar* cnt,
        size_t szaligns2,
        unsigned int* passedstats,
        unsigned int packedalnqlen
    );

    // {{ streamed uploads (streaming-worker design, steps 2-4) A host buffer the device reads asynchronously
    struct PinnedBuffer {
        char* ptr = nullptr;
        size_t size = 0;
        bool pinned = false;
        void Allocate(size_t sz) {
            Free();
            if(sz == 0) return;
            if(cudaHostAlloc((void**)&ptr, sz, cudaHostAllocDefault) == cudaSuccess) pinned = true;
            else {
                cudaGetLastError();
                ptr = (char*)malloc(sz);
                if(!ptr) throw MYRUNTIME_ERROR("CuBatch::PinnedBuffer: Not enough memory.");
            }
            size = sz;
        }
        void Free() {
            if(ptr) { if(pinned) cudaFreeHost(ptr); else free(ptr); }
            ptr = nullptr; size = 0; pinned = false;
        }
        // the buffer at least sz bytes, allocated only when it is smaller (a kept buffer is reused)
        void Reserve(size_t sz) { if(size < sz) Allocate(sz); }
        ~PinnedBuffer() { Free(); }
    };
    // the scalars of a pairset-state table written per portion, from pinned memory
    struct PairsetScalars { const unsigned int* packedqry; unsigned int packedalnqlen; };
    // }}

    // }}


private:
    const size_t ringsize_;// #launchers assigned to GPUs
    CuDeviceMemory* dmem_;// device memory configuration
    const size_t portiondatasize_;
    const size_t portiondatalen_;
    const size_t portionnstrs_;
    int ndxbatchstrdata_;// current index for bdbCstruct_
    unsigned int* d_pairq_ = nullptr;// the field table (field -> query) of device buffer 0
    size_t szpairtable_ = 0;// its allocated size, and each buffer's
    // starting superpositions supplied by the coarse alignment (--coarse-refine): one pairset's started pairs on the
    // device, their transforms and their cells in the query-by-reference grid
    float* d_starttfms_ = nullptr;
    unsigned int* d_startcells_ = nullptr;
    size_t szstarttfms_ = 0;
    // statistics of structures passed to the next processing stages (globals):
    std::unique_ptr<unsigned int[]> passedstatscntrd_;
// std::unique_ptr<CuBatchSM> cbsm_;//batch score matrix std::unique_ptr<CuBatchDP> cbdp_;//batch dynamic programming
// object
    std::unique_ptr<TdFinalizer> cbpfin_;// results finalizer
    float scorethld_;// score threshold for pass-2 alignments

    unsigned int curdbxpad_;// current padding in positions along the x (db) structure positions
    unsigned int dbxpadphase2_;//

    static constexpr int kMaxBuffers = CuMemoryBase::kMaxBuffers;
    cudaStream_t streamproc_;// the packed pairset loop's stream, created once
    cudaStream_t streamupload_;// a portion's uploads, overlapping the previous portion's kernels on streamproc_
    int nbuffers_ = kMaxBuffers;// device buffers of the pairset loop (dmem_->GetNBuffers())
    int buffer_ = 0;// the current device buffer: the pairset loop's portion alternates it
    size_t maxfields_ = 0;// the most reference fields a portion holds (ProcessPairset's cut)
    unsigned int* d_pairqbuffer_[kMaxBuffers] = {nullptr, nullptr};// field table a device buffer ([0] is d_pairq_)
    float* d_starttfmbuffer_[kMaxBuffers] = {nullptr, nullptr};// starts a device buffer ([0] is d_starttfms_)
    unsigned int* d_startcellbuffer_[kMaxBuffers] = {nullptr, nullptr};// ([0] is d_startcells_)
    // A portion's kernels are queued and the launcher moves on
    static constexpr int kResGens = 3;
    // the launcher's host memory
    struct HostMemory {
        PMBatchStrData gather[NBATCHSTRDATA];
        bool gatherpinned[NBATCHSTRDATA] = {false, false, false};
        size_t gatherfor[3] = {0, 0, 0};// the portion's data size, length and structures the gather was allocated for
        PinnedBuffer qrs[kMaxBuffers], pairq[kMaxBuffers], starttfm[kMaxBuffers], startcell[kMaxBuffers];
        PinnedBuffer scalars[kMaxBuffers], results[kResGens];
        ~HostMemory() {
            for(int i = 0; i < NBATCHSTRDATA; i++)
                if(gatherpinned[i]) cudaHostUnregister(gather[i].bdbCdata_.get());
        }
    };
    HostMemory* host_ = nullptr;
    int resgen_ = 0;// the next generation to copy into
    cudaEvent_t evuploaded_[kMaxBuffers] = {nullptr, nullptr};// a buffer's uploads done (on streamproc_)
    cudaEvent_t evkernels_[kMaxBuffers] = {nullptr, nullptr};// a buffer's kernels done (on streamproc_)
    cudaEvent_t evh2d_[kMaxBuffers] = {nullptr, nullptr};// a buffer's portion uploads done (on streamupload_)
    cudaEvent_t evbufferdone_[kMaxBuffers] = {nullptr, nullptr};// a buffer's results copied out (on streamcopyres_)
    cudaEvent_t evresults_[kResGens] = {nullptr, nullptr, nullptr};// a generation's copy done (on streamcopyres_)
    // }} {{host allocated pointers for results
    cudaStream_t streamcopyres_;// stream for copying results
    size_t limit_beg_results_;// boundary where the results sections begin
    // }}
};

// INLINES ...

#endif// __CuBatch_h__
