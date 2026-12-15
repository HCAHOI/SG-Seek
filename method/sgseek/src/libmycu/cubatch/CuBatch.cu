// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2023 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#include "libutil/mybase.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <string>
#include <map>
#include <vector>
#include <memory>
#include <mutex>
#include <cmath>

#include "libutil/mptimer.h"
#include "libutil/CLOptions.h"
#include "libutil/hostledger.h"
#include "tsafety/TSCounterVar.h"
#include "libgenp/gproc/gproc.h"
#include "libgenp/gdats/PM2DVectorFields.h"
#include "libgenp/gdats/PMBatchStrData.h"

#include "libmycu/cucom/cucommon.h"
#include "libmycu/cucom/gputimer.h"
#include "libmycu/cucom/cugraphs.cuh"
#include "libmycu/cuproc/Devices.h"
#include "libmycu/culayout/CuDeviceMemory.cuh"
#include "libmycu/culayout/cuconstant.cuh"
#include "libgenp/gproc/PairMask.h"
#include "libgenp/gproc/StartTransforms.h"
#include "libmycu/cubatch/starttfm.cuh"
#include <vector>
#include "libmycu/cuss/cusecstr.cuh"
#include "libmympbase/mpdp/mpdpbase.h"
#include "libmycu/cudp/btck2match.cuh"
// #include "libmycu/cusa/cuspecsim.cuh" #include "libmycu/cusa/cuspecsim2.cuh" #include "libmycu/cusa/cuspecsim3.cuh"
// #include "libmycu/cusa/cuspecsim32.cuh" #include "libmycu/cusa/cuspecsim7.cuh"
#include "libmycu/custages/fragment.cuh"
#include "libmycu/cusupsearch/cusupsearch.cuh"
#include "libmycu/cusupsearch/curefine.cuh"
#include "libmycu/cusupsearch/cusupsearch_frg3.cuh"
#include "libmycu/cusupsearch/cusupsearch_fin.cuh"
#include "libgenp/goutp/TdFinalizer.h"
#include "CuBatch.cuh"

// counters of what the fragment search reduces over; defined in curefine/covariance_complete.cu
extern __device__ unsigned long long d_fragblocks_;
extern __device__ unsigned long long d_fragposs_;

// constructor
CuBatch::CuBatch(
    size_t ringsize,
    CuDeviceMemory* dmem,
    size_t portiondatasize, size_t portiondatalen, size_t portionnstrs)
:
    ringsize_(ringsize),
    dmem_(dmem),
    portiondatasize_(portiondatasize),
    portiondatalen_(portiondatalen),
    portionnstrs_(portionnstrs),
    ndxbatchstrdata_(0),
    passedstatscntrd_(nullptr),
// cbsm_(nullptr), cbdp_(nullptr),
    cbpfin_(nullptr),
    scorethld_(0.0f),
    curdbxpad_(0),
    dbxpadphase2_(0),
    limit_beg_results_(0UL)
{
    MYMSG("CuBatch::CuBatch", 4);

    if(dmem_ == NULL)
        throw MYRUNTIME_ERROR("CuBatch::CuBatch: Null device memory object.");

    if(dmem_->GetMemAlignment() < CUL2CLINESIZE * sizeof(float)) {
        char errbuf[BUF_MAX];
        sprintf(errbuf,
            "Memory alignment size (%zu) < defined CUL2CLINESIZE (%d) * %zu. "
            "Decrease CUL2CLINESIZE to a multiple of 32 and recompile.",
            dmem_->GetMemAlignment(), CUL2CLINESIZE, sizeof(float));
        throw MYRUNTIME_ERROR(errbuf);
    }

    const int maxnqrsperportion = CLOptions::GetDEV_QRS_PER_PORTION();
    const size_t szstats = maxnqrsperportion * nDevGlobVariables;
    // NOTE
    nbuffers_ = dmem_->GetNBuffers();
    {   std::shared_ptr<void>& kept = dmem_->LauncherHost();
        if(!kept) kept = std::make_shared<HostMemory>();
        host_ = static_cast<HostMemory*>(kept.get());
    }
    if(host_->gatherfor[0] != portiondatasize_ || host_->gatherfor[1] != portiondatalen_ ||
       host_->gatherfor[2] != portionnstrs_) {
        for(int i = 0; i < NBATCHSTRDATA; i++) {
            if(host_->gatherpinned[i]) MYCUDACHECKPASS(cudaHostUnregister(host_->gather[i].bdbCdata_.get()));
            host_->gatherpinned[i] = false;
            host_->gather[i].AllocateSpace(portiondatasize_, portiondatalen_, portionnstrs_);
        }
        host_->gatherfor[0] = portiondatasize_; host_->gatherfor[1] = portiondatalen_; host_->gatherfor[2] = portionnstrs_;
    }

    passedstatscntrd_.reset(new unsigned int[szstats]);

    if(!passedstatscntrd_)
        throw MYRUNTIME_ERROR("CuBatch::CuBatch: Not enough memory.");

    MYCUDACHECK(cudaSetDevice(dmem_->GetDeviceProp().devid_));
    MYCUDACHECKLAST;

    // the field table (field -> query) holds one row of fields: the most a portion holds, a few hundred kilobytes a
    // device buffer
    maxfields_ = mymin(GetCurrentMaxNDbStrs(), portionnstrs_);
    szpairtable_ = maxfields_ * sizeof(unsigned int);
    MYCUDACHECK(cudaMalloc((void**)&d_pairq_, szpairtable_));
    MYCUDACHECKLAST;
    {   size_t freemem = 0, total = 0;
        cudaMemGetInfo(&freemem, &total);
        fprintf(stderr, "DEVMEM launcher tables: field table %zu KB a buffer (%zu fields); free %zu MB after\n",
            szpairtable_ >> 10, maxfields_, freemem >> 20);
        fflush(stderr);
    }

    // streams always non-blocking: independent of the legacy stream that the coarse alignment's thread copies on
    // (streaming-worker design, item 3)
    MYCUDACHECK(cudaStreamCreateWithFlags(&streamcopyres_, cudaStreamNonBlocking));
    MYCUDACHECKLAST;
    {   int priority = 0;
        MYCUDACHECK(cudaDeviceGetStreamPriorityRange(nullptr, &priority));
        MYCUDACHECK(cudaStreamCreateWithPriority(&streamproc_, cudaStreamNonBlocking, priority));
        MYCUDACHECKLAST;
    }
    MYCUDACHECK(cudaStreamCreateWithFlags(&streamupload_, cudaStreamNonBlocking));
    MYCUDACHECKLAST;


    szstarttfms_ = maxfields_ * nTTranformMatrix * sizeof(float);
    MYCUDACHECK(cudaMalloc((void**)&d_starttfms_, szstarttfms_));
    MYCUDACHECK(cudaMalloc((void**)&d_startcells_, maxfields_ * sizeof(unsigned int)));
    MYCUDACHECKLAST;

    nbuffers_ = dmem_->GetNBuffers();
    if(nbuffers_ < 1 || kMaxBuffers < nbuffers_)
        throw MYRUNTIME_ERROR("CuBatch::CuBatch: Invalid number of buffers.");
    d_pairqbuffer_[0] = d_pairq_;
    d_starttfmbuffer_[0] = d_starttfms_;
    d_startcellbuffer_[0] = d_startcells_;
    for(int s = 0; s < nbuffers_; s++) {
        host_->pairq[s].Reserve(maxfields_ * sizeof(unsigned int));
        host_->starttfm[s].Reserve(maxfields_ * nTTranformMatrix * sizeof(float));
        host_->startcell[s].Reserve(maxfields_ * sizeof(unsigned int));
        host_->scalars[s].Reserve(sizeof(PairsetScalars));
        host_->qrs[s].Reserve(dmem_->GetQrsPortionSize());
        if(s) {
            MYCUDACHECK(cudaMalloc((void**)&d_pairqbuffer_[s], szpairtable_));
            MYCUDACHECK(cudaMalloc((void**)&d_starttfmbuffer_[s], szstarttfms_));
            MYCUDACHECK(cudaMalloc((void**)&d_startcellbuffer_[s], maxfields_ * sizeof(unsigned int)));
            MYCUDACHECKLAST;
        }
    }
    // the gather buffers the packed portions upload from, pinned in place
    for(int i = 0; i < NBATCHSTRDATA; i++) {
        if(host_->gatherpinned[i] || !host_->gather[i].bdbCdata_ || !host_->gather[i].szbdbCdata_) continue;
        host_->gatherpinned[i] = cudaHostRegister(host_->gather[i].bdbCdata_.get(), host_->gather[i].szbdbCdata_,
            cudaHostRegisterDefault) == cudaSuccess;
        if(!host_->gatherpinned[i]) cudaGetLastError();
    }
    MYMSGBEGl(3)
        char msgbuf[BUF_MAX];
        sprintf(msgbuf, "CuBatch: %d device buffers; staging for %zu fields pinned %d, query portion %zu B pinned %d, "
            "gather pinned %d %d", nbuffers_, maxfields_, (int)host_->pairq[0].pinned, host_->qrs[0].size,
            (int)host_->qrs[0].pinned, (int)host_->gatherpinned[0], (int)host_->gatherpinned[1]);
        MYMSG(msgbuf, 3);
    MYMSGENDl

    cbpfin_.reset(new TdFinalizer(streamcopyres_, dmem_->GetDeviceProp()));

    if(!cbpfin_)
        throw MYRUNTIME_ERROR("CuBatch::CuBatch: Not enough memory.");

    size_t szalloc =
        // size allocated for results: allocate max size initially
        GetArenaSectionOffset(CuDeviceMemory::ddsEndOfDP2Alns) -
        GetArenaSectionOffset(CuDeviceMemory::ddsBegOfDP2AlnData);

    // Pinned whatever --io-unpinned says: a pageable generation would make its copy synchronous
    for(int g = 0; g < kResGens; g++) {
        host_->results[g].Reserve(szalloc);
        MYCUDACHECK(cudaEventCreateWithFlags(&evresults_[g], cudaEventDisableTiming));
    }
    for(int s = 0; s < nbuffers_; s++) {
        MYCUDACHECK(cudaEventCreateWithFlags(&evuploaded_[s], cudaEventDisableTiming));
        MYCUDACHECK(cudaEventCreateWithFlags(&evkernels_[s], cudaEventDisableTiming));
        MYCUDACHECK(cudaEventCreateWithFlags(&evh2d_[s], cudaEventDisableTiming));
        MYCUDACHECK(cudaEventCreateWithFlags(&evbufferdone_[s], cudaEventDisableTiming));
    }
    MYCUDACHECKLAST;
    fprintf(stderr, "DEVMEM streamed launcher: %d device buffers, %d results generations of %zu MB, pinned %d\n",
        nbuffers_, kResGens, szalloc >> 20, (int)host_->results[0].pinned);
    fflush(stderr);
}

// destructor
CuBatch::~CuBatch()
{
    MYMSG("CuBatch::~CuBatch", 4);

    if(cbpfin_) {
        cbpfin_->Notify(TdFinalizer::cubpthreadmsgTerminate);
        cbpfin_.reset();
    }

    MYCUDACHECKPASS(cudaStreamSynchronize(streamupload_));
    MYCUDACHECKPASS(cudaStreamSynchronize(streamproc_));
    MYCUDACHECKPASS(cudaStreamSynchronize(streamcopyres_));
    for(cudaEvent_t* ev: {evuploaded_, evkernels_, evh2d_, evbufferdone_})
        for(int s = 0; s < kMaxBuffers; s++) if(ev[s]) { MYCUDACHECKPASS(cudaEventDestroy(ev[s])); ev[s] = nullptr; }
    for(int g = 0; g < kResGens; g++) if(evresults_[g]) { MYCUDACHECKPASS(cudaEventDestroy(evresults_[g])); evresults_[g] = nullptr; }
    MYCUDACHECK(cudaStreamDestroy(streamcopyres_));
    MYCUDACHECK(cudaStreamDestroy(streamproc_));
    MYCUDACHECK(cudaStreamDestroy(streamupload_));
    MYCUDACHECKLAST;

    // free memory after the finalizer has finished (deleted)
    for(void** buffer: {(void**)&d_starttfms_, (void**)&d_startcells_})
        if(*buffer) { MYCUDACHECK(cudaFree(*buffer)); *buffer = nullptr; }
    // buffer 0's are the above
    for(int s = 1; s < kMaxBuffers; s++)
        for(void** buffer: {(void**)&d_pairqbuffer_[s], (void**)&d_starttfmbuffer_[s], (void**)&d_startcellbuffer_[s]})
            if(*buffer) { MYCUDACHECK(cudaFree(*buffer)); *buffer = nullptr; }

    if(d_pairq_) {
        MYCUDACHECK(cudaFree(d_pairq_));
        MYCUDACHECKLAST;
        d_pairq_ = nullptr;
    }

}


// ProcessPairset
void CuBatch::ProcessPairset(
    float scorethld,
    int qrysernrbeg,
    const char** querydesc,
    char** querypmbeg,
    char** querypmend,
    const char** bdbCdesc,
    char** bdbCpmbeg,
    char** bdbCpmend,
    TSCounterVar* qrscnt,
    TSCounterVar* cnt)
{
    MYMSG("CuBatch::ProcessPairset", 4);
    MyMpTimer<> pairsetprologue; pairsetprologue.Start(); HOSTLEDGER_RANGE_PUSH("wrk-blk-prologue");
    static const std::string preamb = "CuBatch::ProcessPairset: ";
    const int maxnqrsperportion = CLOptions::GetDEV_QRS_PER_PORTION();
    const int maxndpiters = CLOptions::GetC_CONVERGENCE();// #convergence tests
    const float d2equiv = SQRD(EQUIVALENCE_DISTANCE);

    const int coarserefine = CLOptions::GetC_COARSEREFINE();
    if(coarserefine && !STARTTFMS.Active())
        throw MYRUNTIME_ERROR(preamb + "--coarse-refine without start transforms.");
    if(!querypmbeg || !querypmend)
        throw MYRUNTIME_ERROR(preamb + "Null query addresses.");
    if(!bdbCpmbeg || !bdbCpmend)
        throw MYRUNTIME_ERROR(preamb + "Null addresses of reference structures.");

    const size_t nqyposs = PMBatchStrData::GetNoPosits(querypmbeg, querypmend);
    const size_t nqystrs = PMBatchStrData::GetNoStructs(querypmbeg, querypmend);
    const size_t nrefs = PMBatchStrData::GetNoStructs(bdbCpmbeg, bdbCpmend);
    if(nqystrs < 1 || nrefs < 1)
        throw MYRUNTIME_ERROR(preamb + "No query and/or reference structures in the portion.");
    if((size_t)maxnqrsperportion < nqystrs)
        throw MYRUNTIME_ERROR(preamb + "Too many query structures in the portion.");

    // the pairset's requested pairs among this portion's references, query-major
    std::vector<unsigned int> fieldq, fieldr;
    {   HostLedger::Scope buffers("wrk-pack-slots");
        PairMask::Batch pairmask(PAIRMASK, querydesc, nqystrs);
        pairmask.Pairs(bdbCdesc, nrefs, fieldq, fieldr);
    }

    // cut the fields into portions the device holds: positions with their padding, structures, and the field table
    const size_t maxposs = mymin(GetCurrentMaxDbPos(), portiondatalen_);
    const size_t maxstrs = maxfields_;
    // --launch-per-query: a cut at every query too, so each launch is shaped as the query's alone would be
    const bool perquery = CLOptions::GetC_LAUNCHPERQUERY() != 0;
    std::vector<size_t> cuts(1, 0);
    {   size_t poss = 0, n = 0;
        for(size_t s = 0; s < fieldr.size(); s++) {
            const size_t len = PMBatchStrData::GetLengthAt(bdbCpmbeg, (int)fieldr[s]);
            if(n && (maxposs < ALIGN_UP(poss + len, CUL2CLINESIZE) || maxstrs < n + 1 ||
                     (perquery && fieldq[s] != fieldq[s - 1]))) {
                cuts.push_back(s);
                poss = n = 0;
            }
            poss += len; n++;
        }
        cuts.push_back(fieldr.size());
    }
    const size_t nportions = cuts.size() - 1;
    // the cuts, one stderr line a pairset (scripts/compare_runs.py cuts): the first diagnostic of a layout change
    {   std::string line = "PORTION_CUTS query " + std::to_string(qrysernrbeg) +
            " queries " + std::to_string(nqystrs) + " pairs " + std::to_string(fieldr.size()) +
            " max " + std::to_string(maxposs) + " positions " + std::to_string(maxstrs) + " structures, " +
            std::to_string(nportions) + " portions:";
        for(size_t c = 1; c < nportions; c++) line += " " + std::to_string(cuts[c]);
        line += "\n";
        fputs(line.c_str(), stderr);
    }

    // every portion past the first is one more reader of the query and reference data, counted as TdCommutator counts a
    // reference portion
    for(size_t c = 1; c < nportions; c++) {
        if(qrscnt) qrscnt->inc();
        if(cnt) cnt->inc();
    }

    // the longest and shortest of all the pairset's queries, for their secondary structures
    size_t qall1len = 0, qallnlen = (size_t)-1;
    for(size_t q = 0; q < nqystrs; q++) {
        const size_t len = PMBatchStrData::GetLengthAt(querypmbeg, (int)q);
        qall1len = mymax(qall1len, len); qallnlen = mymin(qallnlen, len);
    }


    cudaStream_t streamproc = streamproc_;

    // the captured graphs carry the kernels' pairset-state id and launch sizes, so one map a device buffer; a map lives
    // one pairset (as before: a graph captured for one portion's sizes is not replayed for another's)
    std::map<CGKey,MyCuGraph> stgraphs[kMaxBuffers];

    const size_t maxnsteps = CuDeviceMemory::GetMaxNFragSteps();
    const size_t maxalnmax = CuDeviceMemory::GetMaxAlnLength();
    const size_t minfraglen = GetMinFragLengthForAln(maxalnmax);

    // the portion's buffer: the sections' addresses are taken per portion below (the results sections move with the
    // device buffer), and the row's shape once the portion is gathered
    Buffer buf{};
    buf.streamproc = streamproc;
    buf.maxnsteps = (unsigned int)maxnsteps;
    buf.minfraglen = (unsigned int)minfraglen;
    buf.nqystrs = 1;// one row

    // stage timers (verbosity 3)
    static std::map<std::string,double> stagems;
    static std::mutex stagemx;
    MyMpTimer<> stagetimer;
    auto stagemark = [&](const char* name) {
        MYMSGBEGl(3)
            MYCUDACHECK(cudaStreamSynchronize(streamproc));
            stagetimer.Stop();
            std::lock_guard<std::mutex> lck(stagemx);
            stagems[name] += stagetimer.GetElapsedTime();
            double total = 0.0;
            for(const auto& e: stagems) total += e.second;
            char msgbuf[KBYTE];
            sprintf(msgbuf, "stage %-22s %9.3f s cumulative, %9.3f s over all stages",
                name, stagems[name], total);
            MYMSG(msgbuf, 3);
            stagetimer.Start();
        MYMSGENDl
    };

    myruntime_error mre;

    pairsetprologue.Stop(); HOSTLEDGER_RANGE_POP();
    HostLedger::Add("wrk-blk-prologue", pairsetprologue.GetElapsedTime());

    try {
        for(size_t c = 0; c < nportions; c++) {
            const size_t b = cuts[c], n = cuts[c+1] - cuts[c];
            MyMpTimer<> t; t.Start();
            MyMpTimer<> pairsetissue; pairsetissue.Start(); HOSTLEDGER_RANGE_PUSH("wrk-blk-issue");
            stagetimer.Start();


            buffer_ = (buffer_ + 1) % nbuffers_;
            SetCurrentPairset(PairsetId{GetPairsetBuffer()});

            {   HostLedger::Scope bufferwait("wrk-slot-wait");
                MYCUDACHECK(cudaEventSynchronize(evuploaded_[buffer_]));
            }
            MYCUDACHECK(cudaStreamWaitEvent(streamproc, evbufferdone_[buffer_], 0));
            MYCUDACHECKLAST;
            buf.scores = (float*)GetArenaSectionAddress(CuDeviceMemory::ddsBegOfMtxScores);
            buf.tmpdpdiagbuffers = (float*)GetArenaSectionAddress(CuDeviceMemory::ddsBegOfDPDiagScores);
            buf.tmpdpbotbuffer = (float*)GetArenaSectionAddress(CuDeviceMemory::ddsBegOfDPBottomScores);
            buf.tmpdpalnpossbuffer = (float*)GetArenaSectionAddress(CuDeviceMemory::ddsBegOfDPAlignedPoss);
            buf.maxscoordsbuf = (unsigned int*)GetArenaSectionAddress(CuDeviceMemory::ddsBegOfDPMaxCoords);
            buf.btckdata = (char*)GetArenaSectionAddress(CuDeviceMemory::ddsBegOfDPBackTckData);
            buf.wrkmem = (float*)GetArenaSectionAddress(CuDeviceMemory::ddsBegOfWrkMemory);
            buf.wrkmemccd = (float*)GetArenaSectionAddress(CuDeviceMemory::ddsBegOfWrkMemoryCCD);
            buf.wrkmemtmalt = (float*)GetArenaSectionAddress(CuDeviceMemory::ddsBegOfWrkMemoryTMalt);
            buf.wrkmemtm = (float*)GetArenaSectionAddress(CuDeviceMemory::ddsBegOfWrkMemoryTM);
            buf.wrkmemtmibest = (float*)GetArenaSectionAddress(CuDeviceMemory::ddsBegOfWrkMemoryTMibest);
            buf.wrkmemaux = (float*)GetArenaSectionAddress(CuDeviceMemory::ddsBegOfAuxWrkMemory);
            buf.wrkmem2 = (float*)GetArenaSectionAddress(CuDeviceMemory::ddsBegOfWrkMemory2);
            buf.alndatamem = (float*)GetArenaSectionAddress(CuDeviceMemory::ddsBegOfDP2AlnData);
            buf.tfmmem = (float*)GetArenaSectionAddress(CuDeviceMemory::ddsBegOfTfmMatrices);
            buf.alnsmem = (char*)GetArenaSectionAddress(CuDeviceMemory::ddsBegOfDP2Alns);
            buf.globvarsbuf = (unsigned int*)GetArenaSectionAddress(CuDeviceMemory::ddsBegOfGlobVars);

            // the portion's fields as reference structures of their own
            PMBatchStrData& packed = host_->gather[ndxbatchstrdata_];
            if(NBATCHSTRDATA <= ++ndxbatchstrdata_) ndxbatchstrdata_ = 0;
            {   HostLedger::Scope gather("wrk-pack-gather");
                packed.Gather(bdbCdesc, bdbCpmbeg, fieldr.data() + b, n);
            }
            const char** pdesc = (const char**)(packed.bdbCptrdescs_.get());
            char** ppmbeg = packed.bdbCpmbeg_;
            char** ppmend = packed.bdbCpmend_;
            const size_t ndbCposs = n? PMBatchStrData::GetNoPosits(ppmbeg, ppmend): 0;

            // per query: its fields here; the lengths that shape the launches
            size_t qystr1len = 0, qystrnlen = (size_t)-1, dbstr1len = 0, dbstrnlen = (size_t)-1;
            for(size_t q = 0; q < nqystrs; q++) {
                passedstatscntrd_[nDevGlobVariables * q + dgvNPassedStrs] = 0;
                passedstatscntrd_[nDevGlobVariables * q + dgvNPosits] = (unsigned int)ndbCposs;
            }
            for(size_t s = 0; s < n; s++) {
                const unsigned int q = fieldq[b + s];
                passedstatscntrd_[nDevGlobVariables * q + dgvNPassedStrs]++;
                const size_t qlen = PMBatchStrData::GetLengthAt(querypmbeg, (int)q);
                const size_t rlen = PMBatchStrData::GetLengthAt(ppmbeg, (int)s);
                qystr1len = mymax(qystr1len, qlen); qystrnlen = mymin(qystrnlen, qlen);
                dbstr1len = mymax(dbstr1len, rlen); dbstrnlen = mymin(dbstrnlen, rlen);
            }
            // every field's alignment record laid out with the portion's longest query
            const unsigned int alnqlen = (unsigned int)qystr1len;
            // and both the records and the backtrack rows were sized for the longest query
            if(CuDeviceMemory::QueryRows(CLOptions::GetDEV_QRES_PER_PORTION()) < qystr1len)
                throw MYRUNTIME_ERROR(preamb + "A query is longer than the longest the device "
                    "memory was laid out for: " + std::to_string(qystr1len));

            size_t szaligns2 = 0;

            if(n) {
                const size_t dbxpad = ALIGN_UP(ndbCposs, CUL2CLINESIZE) - ndbCposs;
                SetCurrentDbxPadding((unsigned int)dbxpad);
                buf.ndbCstrs = (unsigned int)n; buf.nqyposs = (unsigned int)nqyposs; buf.ndbCposs = (unsigned int)ndbCposs;
                buf.qystr1len = (unsigned int)qystr1len; buf.dbstr1len = (unsigned int)dbstr1len;
                buf.qystrnlen = (unsigned int)qystrnlen; buf.dbstrnlen = (unsigned int)dbstrnlen;
                buf.dbxpad = (unsigned int)dbxpad;
                if(GetCurrentMaxDbPos() < ndbCposs + dbxpad)
                    throw MYRUNTIME_ERROR(preamb + "Packed portion exceeds the device portion.");

                HostLedger::DispatchedPairs() += n;
                MYMSGBEGl(1)
                    char strbuf[BUF_MAX];
                    sprintf(strbuf, "Batch pairs: %zu of %zu cells; pair-positions %zu of %zu "
                        "(packed portion %zu of %zu, %zu queries)",
                        n, n, ndbCposs, ndbCposs, c + 1, nportions, nqystrs);
                    MYMSG(strbuf, 1);
                MYMSGENDl

                {   HostLedger::Scope h2d("wrk-pack-h2d");
                    // They go on their own stream once the buffer's previous portion has run, so they overlap the other
                    // buffer's portion still computing; the kernels below wait for them
                    if(maxfields_ < n) throw MYRUNTIME_ERROR(preamb + "More fields than the staging holds.");
                    MYCUDACHECK(cudaStreamWaitEvent(streamupload_, evkernels_[buffer_], 0));

                    TransferQueryPMDataStreamed(querypmbeg, querypmend);
                    dmem_->TransferCPMDataToDevice(ppmbeg, ppmend, streamupload_, GetPairsetBuffer(), buffer_);
                    unsigned int* hpq = (unsigned int*)host_->pairq[buffer_].ptr;
                    memcpy(hpq, fieldq.data() + b, n * sizeof(unsigned int));
                    MYCUDACHECK(cudaMemcpyAsync(d_pairqbuffer_[buffer_], hpq, n * sizeof(unsigned int),
                        cudaMemcpyHostToDevice, streamupload_));
                    PairsetScalars* hs = (PairsetScalars*)host_->scalars[buffer_].ptr;
                    hs->packedqry = d_pairqbuffer_[buffer_];
                    hs->packedalnqlen = alnqlen;
                    SetPairset(GetPairsetBuffer(), offsetof(DevPairset, packedqry), &hs->packedqry, sizeof(hs->packedqry), streamupload_);
                    SetPairset(GetPairsetBuffer(), offsetof(DevPairset, packedalnqlen), &hs->packedalnqlen, sizeof(hs->packedalnqlen), streamupload_);
                    MYCUDACHECK(cudaEventRecord(evh2d_[buffer_], streamupload_));
                    MYCUDACHECK(cudaStreamWaitEvent(streamproc, evh2d_[buffer_], 0));
                    MYCUDACHECKLAST;
                }

                // one row of n fields
                supsearch::preinitialize1(buf);

                stagemark("pairmask");

                // every query of the pairset and every field
                cusecstr::calc_secstr(
                    streamproc,
                    nqystrs, n, nqyposs, ndbCposs,
                    qall1len, dbstr1len, qallnlen, dbstrnlen, dbxpad,
                    buf.tmpdpdiagbuffers);

                stagemark("secstr");

                // the superposition search over the row's fields
                if(!coarserefine)
                    supsearch::run_supsearch(buf, stgraphs[buffer_], 2/* maxndpiters */, scorethld);

                stagemark("stage1");

                dim3 nthrds_scinit(CUS1_TBSP_SCORE_SET_XDIM,1,1);
                dim3 nblcks_scinit((n + CUS1_TBSP_SCORE_SET_XDIM - 1)/CUS1_TBSP_SCORE_SET_XDIM, 1, maxnsteps);
                InitScores<INITOPT_BEST|INITOPT_CONVFLAG_FRAGREF|INITOPT_CONVFLAG_SCOREDP|INITOPT_CONVFLAG_NOTMPRG>
                    <<<nblcks_scinit,nthrds_scinit,0,streamproc>>>(buf, 0/* minfraglen(unused) */, false/* checkfragos */);
                MYCUDACHECKLAST;

                stagemark("initscores");

                // each field's starting superposition, the identity where the coarse alignment gave none
                if(coarserefine) {   StartTransforms::Batch startbatch(STARTTFMS, querydesc, nqystrs);
                    const size_t found = startbatch.BuildFields(pdesc, n, fieldq.data() + b);
                    dim3 nthrds_start(128,1,1);
                    dim3 nblcks_identity((unsigned int)((n + 127) / 128), 1, 1);
                    SetIdentityTransforms<<<nblcks_identity,nthrds_start,0,streamproc>>>((unsigned int)n, buf.tfmmem);
                    MYCUDACHECKLAST;
                    if(found) {

                        if(maxfields_ < found)
                            throw MYRUNTIME_ERROR(preamb + "More starts than fields.");
                        const size_t sztfms = found * nTTranformMatrix * sizeof(float);
                        memcpy(host_->starttfm[buffer_].ptr, startbatch.Transforms().data(), sztfms);
                        memcpy(host_->startcell[buffer_].ptr, startbatch.Cells().data(), found * sizeof(unsigned int));
                        MYCUDACHECK(cudaMemcpyAsync(d_starttfmbuffer_[buffer_], host_->starttfm[buffer_].ptr, sztfms,
                            cudaMemcpyHostToDevice, streamproc));
                        MYCUDACHECK(cudaMemcpyAsync(d_startcellbuffer_[buffer_], host_->startcell[buffer_].ptr,
                            found * sizeof(unsigned int), cudaMemcpyHostToDevice, streamproc));
                        dim3 nblcks_scatter((unsigned int)((found + 127) / 128), 1, 1);
                        ScatterStartTransforms<<<nblcks_scatter,nthrds_start,0,streamproc>>>(
                            (unsigned int)found, d_startcellbuffer_[buffer_], d_starttfmbuffer_[buffer_], buf.tfmmem);
                        MYCUDACHECKLAST;
                    }
                    MYMSGBEGl(3)
                        char strbuf[BUF_MAX];
                        sprintf(strbuf, "start transforms: %zu of %zu pairs started", found, n);
                        MYMSG(strbuf, 3);
                    MYMSGENDl
                }

                stagemark("seeds");


                MYCUDACHECK(cudaEventRecord(evuploaded_[buffer_], streamproc));

                // the fragment search from spectral similarities, without starts
                if(!coarserefine)
                    supsearchfrg3::run_supsearchfrg3(buf, stgraphs[buffer_], 2/* maxndpiters */, scorethld);

                stagemark("stagefrg3");

                refine::run_refine<false/* GAP0 */, true/* USESS */, D02IND_DPSCAN>(
                    buf, stgraphs[buffer_], false/* check_for_low_scores */, scorethld, 2/* maxndpiters */);

                stagemark("stage2-scan");

                refine::run_refine<true/* GAP0 */, false/* USESS */, D02IND_SEARCH>(
                    buf, stgraphs[buffer_], true/* check_for_low_scores */, scorethld, maxndpiters);

                stagemark("stage2-refine");

                supsearchfin::run_supsearchfin(buf, d2equiv, scorethld);

                stagemark("stagefin");

                GpuTimer::Report("kernel group");

                // one row of n records, each laid out with the portion's longest query
                szaligns2 = dmem_->GetSizeOfDP2Alns(1, alnqlen, ndbCposs, n);
            }

            pairsetissue.Stop(); HOSTLEDGER_RANGE_POP();
            HostLedger::Add("wrk-blk-issue", pairsetissue.GetElapsedTime());
            HostLedger::Scope pairsetepilogue("wrk-blk-epilogue");


            MYCUDACHECK(cudaEventRecord(evkernels_[buffer_], streamproc));
            MYCUDACHECKLAST;
            t.Stop();
            TransferResultsStreamed(
                t.GetElapsedTime(),
                scorethld,
                qrysernrbeg,
                nqyposs, nqystrs,
                ndbCposs, n,
                querydesc, querypmbeg, querypmend,
                pdesc, ppmbeg, ppmend,
                qrscnt, cnt,  szaligns2,  passedstatscntrd_.get(),
                n? alnqlen: 0);
        }
    } catch(myruntime_error const& ex) {
        mre = ex;
    } catch(myexception const& ex) {
        mre = ex;
    } catch(std::exception const& ex) {
        mre = MYRUNTIME_ERROR(preamb + ex.what());
    } catch(...) {
        mre = MYRUNTIME_ERROR(preamb + "Exception caught.");
    }

    if(mre.isset())
        throw mre;
}


void CuBatch::TransferQueryPMDataStreamed(char** querypmbeg, char** querypmend)
{
    MYMSG("CuBatch::TransferQueryPMDataStreamed", 4);
    static const std::string preamb = "CuBatch::TransferQueryPMDataStreamed: ";
    const size_t alignment = dmem_->GetMemAlignment();
    char* hbeg[pmv2DTotFlds];
    char* hend[pmv2DTotFlds];
    size_t sztot = 0;
    for(int i = 0; i < pmv2DTotFlds; i++) {
        if(!querypmbeg[i] || !querypmend[i] || querypmend[i] <= querypmbeg[i])
            throw MYRUNTIME_ERROR(preamb + "Invalid query data field " + std::to_string(i));
        const size_t szfldna = (size_t)(querypmend[i] - querypmbeg[i]);
        if(host_->qrs[buffer_].size < sztot + szfldna)
            throw MYRUNTIME_ERROR(preamb + "Query portion exceeds the staging.");
        hbeg[i] = host_->qrs[buffer_].ptr + sztot;
        hend[i] = hbeg[i] + szfldna;
        if(i != pmv2Dss) memcpy(hbeg[i], querypmbeg[i], szfldna);// secondary structure: computed on the device
        sztot += ALIGN_UP(szfldna, alignment);
    }
    dmem_->TransferQueryPMDataToDevice(hbeg, hend, streamupload_, GetPairsetBuffer(), buffer_);
}


// The copy into results generation g waits on the stream for the portion's kernels and is followed by the generation's
// event and the buffer's; the finalizer gets the generation and the event.
void CuBatch::TransferResultsStreamed(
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
    unsigned int packedalnqlen)
{
    MYMSG("CuBatch::TransferResultsStreamed", 3);
    static const std::string preamb = "CuBatch::TransferResultsStreamed: ";

    const size_t szresults =
        GetArenaSectionOffset(CuDeviceMemory::ddsEndOfTfmMatrices) -
        GetArenaSectionOffset(CuDeviceMemory::ddsBegOfDP2AlnData) +
        szaligns2;

    CheckFinalizer();

    const int g = resgen_;
    resgen_ = (resgen_ + 1) % kResGens;
    PinnedBuffer& results = host_->results[g];
    if(results.size < szresults) {
        char errbuf[BUF_MAX];
        sprintf(errbuf, "Size of results exceeds allocation: %zu < %zu", results.size, szresults);
        throw MYRUNTIME_ERROR(preamb + errbuf);
    }

    if(szaligns2) {
        HostLedger::Scope d2hcopy("wrk-d2h-copy");
        MYCUDACHECK(cudaStreamWaitEvent(streamcopyres_, evkernels_[buffer_], 0));
        MYCUDACHECK(cudaMemcpyAsync(
            results.ptr,
            GetArenaSectionAddress(CuDeviceMemory::ddsBegOfDP2AlnData),
            szresults,
            cudaMemcpyDeviceToHost,
            streamcopyres_));
        // a pageable generation (pinning failed): the copy is synchronous, the overlap lost, the result right
        if(!results.pinned) MYCUDACHECK(cudaStreamSynchronize(streamcopyres_));
        MYCUDACHECKLAST;
    }
    MYCUDACHECK(cudaEventRecord(evresults_[g], streamcopyres_));
    MYCUDACHECK(cudaEventRecord(evbufferdone_[buffer_], streamcopyres_));
    MYCUDACHECKLAST;

    {   // the handover waits until the finalizer has taken the previous portion
        HostLedger::Scope finwait("wrk-d2h-finwait");
        cbpfin_->SetCuBPBDbdata(
            scorethld, qrysernrbeg, nqystrs, querydesc, bdbCdesc, bdbCpmbeg, qrscnt, cnt, passedstats,
            results.ptr, packedalnqlen,
            GetArenaSectionOffset(CuDeviceMemory::ddsBegOfDP2Alns) - GetArenaSectionOffset(CuDeviceMemory::ddsBegOfDP2AlnData),
            evresults_[g]);
    }

    cbpfin_->Notify(TdFinalizer::cubpthreadmsgFinalize);
}
