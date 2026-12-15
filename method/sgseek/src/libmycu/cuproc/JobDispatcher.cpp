// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2023 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#include "libutil/mybase.h"

#include <stdlib.h>
#include <string.h>

#include <string>
#include <memory>
#include <mutex>
#include <functional>
#include <condition_variable>
#include <thread>
#include <vector>
#include <tuple>

#include "libutil/CLOptions.h"
#include "libutil/hostledger.h"
#include "tsafety/TSCounterVar.h"

#include "libgenp/gdats/FoldseekDBIndex.h"
#include "libgenp/gproc/PairMask.h"
#include "libgenp/gproc/HitCollector.h"
#include "libgenp/gdats/PM2DVectorFields.h"
#include "libgenp/gdats/PMBatchStrData.h"
#include "libgenp/gdats/PortionReader.h"
#include "libmympbase/mplayout/CuMemoryBase.h"
#include "libmycu/culayout/CuDeviceMemory.cuh"
#include "libmycu/cubatch/TdCommutator.h"
#include "libmycu/cuproc/Devices.h"

#include "JobDispatcher.h"

// _________________________________________________________________________ Class JobDispatcher Constructors
JobDispatcher::JobDispatcher(
    std::shared_ptr<const QueryView> queries,
    const std::vector<std::string>& dnamelist,
    std::vector<std::unique_ptr<CuDeviceMemory>>* sharedmemory,
    std::shared_ptr<const std::unordered_set<std::string>> querynames,
    std::shared_ptr<std::shared_ptr<void>> launcherhost)
:
    sharedmemory_(sharedmemory),
    launcherhost_(launcherhost),
    dnamelist_(dnamelist)
{
    // the queries a round names, else every query of the view
    queries_.reset(new EntryList(queries, querynames));
    references_.reset(new EntryList(dnamelist_, false/* construct */, true/* sortbysize */));

    if(!queries_ || !references_)
        throw MYRUNTIME_ERROR("JobDispatcher: Failed to construct structure lists.");
}

// Destructor
JobDispatcher::~JobDispatcher()
{
    for(int tid = 0; tid < (int)hostlaunchers_.size(); tid++ ) {
        if(hostlaunchers_[tid]) {
            delete hostlaunchers_[tid];
            hostlaunchers_[tid] = NULL;
        }
    }
    for(int d = 0; d < (int)memdevs_.size(); d++ ) {
        if( memdevs_[d] && !sharedmemory_) {
            delete memdevs_[d];
            memdevs_[d] = NULL;
        }
    }
    }


// CreateReaders: the readers of the query and the reference databases. Every call is masked (packed rows): the
// reference list is a query pairset's references, built per pairset, empty until the first
void JobDispatcher::CreateReaders(size_t portiondatasize, size_t portiondatalen, size_t portionnstrs)
{
    MYMSG("JobDispatcher::CreateReaders", 3);
    if(!PAIRMASK.Active())
        throw MYRUNTIME_ERROR("JobDispatcher::CreateReaders: A search needs a pair mask.");
    // three query buffers a launcher: a pairset being read, a pairset on the device, a pairset the finalizer formats.
    qrsreader_.reset(new PortionReader(*queries_, -1/* query length limited by the total */,
        3 * (int)hostlaunchers_.size(), 1/* nagents */));
    references_->RestrictTo(std::make_shared<const std::unordered_map<std::string, unsigned long long>>());
    references_->Construct();

    reader_.reset(new PortionReader(*references_, CLOptions::GetDEV_MAXRLEN(),
        3 + CuMemoryBase::kMaxBuffers, (int)hostlaunchers_.size()));
    reader_->SetPortionSize(portiondatasize, portiondatalen, portionnstrs);
}


// CreateDevMemoryConfigs: create memory configurations for all devices
void JobDispatcher::CreateDevMemoryConfigs()
{
    MYMSG("JobDispatcher::CreateDevMemoryConfigs", 3);
    static const std::string preamb = "JobDispatcher::CreateDevMemoryConfigs: ";

    if(sharedmemory_ && !sharedmemory_->empty()) {
        for(auto& memory: *sharedmemory_) memdevs_.push_back(memory.get());
        return;
    }

    for(int tid = 0; tid < DEVPROPs.GetNDevices(); tid++) {
        const DeviceProperties* dprop = DEVPROPs.GetDevicePropertiesAt(tid);

        if(dprop == NULL)
            continue;


        CuDeviceMemory* dmem = new CuDeviceMemory(
            *dprop,
            CuMemoryBase::ArenaBytes()? CuMemoryBase::ArenaBytes(): dprop->reqmem_,
            CuMemoryBase::kMaxBuffers
        );

        if(dmem) dmem->KeepLauncherHost(launcherhost_);
        if(dmem == NULL) {
            warning((preamb +
                "Not enough memory to create all device memory configurations."
                "Skipping the rest of devices starting with " +
                std::to_string(tid)).c_str());
            break;
        }

        memdevs_.push_back(dmem);
        if(sharedmemory_) sharedmemory_->emplace_back(dmem);

    }
}


// CreateLauncherThreads: create launcher threads on the host side
void JobDispatcher::CreateLauncherThreads(
    size_t portiondatasize, size_t portiondatalen, size_t portionnstrs)
{
    MYMSG("JobDispatcher::CreateLauncherThreads", 3);
    static const std::string preamb = "JobDispatcher::CreateLauncherThreads: ";

    // one launcher a device memory
    for(int dmc = 0; dmc < (int)memdevs_.size(); dmc++) {

        if(memdevs_[dmc] == NULL)
            throw MYRUNTIME_ERROR(preamb + "Null device memory object.");

        TdCommutator* t = new TdCommutator(
            memdevs_.size(),
            dmc, memdevs_[dmc],
            portiondatasize, portiondatalen, portionnstrs
        );

        if(t == NULL)
            throw MYRUNTIME_ERROR(preamb +
            "Not enough memory to create all required launcher threads.");

        hostlaunchers_.push_back(t);
    }
}

// SubmitLauncherJob: submit a job for the given launcher
void JobDispatcher::SubmitLauncherJob(
    int tid, int portionno, bool lastportion,
    bool newsetqrs,
    int qrysernrbeg,
    float scorethld,
    const char** querydesc, char** querypmbeg, char** querypmend,
    const char** bdbCdesc, char** bdbCpmbeg, char** bdbCpmend,
    TSCounterVar* qrstscnt, TSCounterVar* tscnt)
{
    char msgbuf[BUF_MAX];

    MYMSGBEGl(3)
        sprintf(msgbuf, "JobDispatcher::SubmitLauncherJob: Snd Msg %d Adr %d [no wait]",
            TdCommutator::tthreadmsgProcessNewData, tid);
        MYMSG(msgbuf,3);
    MYMSGENDl

    TdCommutator* tdc = hostlaunchers_[tid];

    if(tdc == NULL)
        throw MYRUNTIME_ERROR(
        "JobDispatcher::SubmitLauncherJob: Null launcher thread.");

    tdc->SetMstrQueryBDbdata(
        portionno,
        lastportion,
        newsetqrs,
        qrysernrbeg,
        scorethld,
        querydesc, querypmbeg, querypmend,
        bdbCdesc, bdbCpmbeg, bdbCpmend,
        qrstscnt, tscnt);

    tdc->Notify(TdCommutator::tthreadmsgProcessNewData, tid);
}

// WaitForLauncher: wait until the launcher can accept new portion of data
void JobDispatcher::WaitForLauncher(int tid)
{
    char msgbuf[BUF_MAX];
    // the dispatcher blocked on the GPU: this is the search itself seen from the other side
    HostLedger::Scope wrkwait("dsp-workerwait");

    MYMSGBEGl(3)
        sprintf(msgbuf, "JobDispatcher::WaitForLauncher: Wrk %d",tid);
        MYMSG(msgbuf,3);
    MYMSGENDl

    TdCommutator* tdc = hostlaunchers_[tid];

    if(tdc == NULL) {
        sprintf(msgbuf,"JobDispatcher::WaitForLauncher: "
            "Null Launcher %d. Job not submitted",tid);
        warning(msgbuf);
        return;
    }

    // wait until data can be accessed and get the last response if available
    int rsp = tdc->waitForDataAccess();

    if(rsp == THREAD_MSG_ERROR) {
        sprintf(msgbuf, "JobDispatcher::WaitForLauncher: "
            "Launcher %d terminated with errors", tid);
        throw MYRUNTIME_ERROR(msgbuf);
    }

    // wait until the launcher has finished processing
    tdc->IsIdle(NULL/* mstr_set_data_empty */, true/* wait */);
}

// ProbeLauncher: check for whether the launcher is in idle state
void JobDispatcher::ProbeLauncher(int tid)
{
    char msgbuf[BUF_MAX];
    MYMSGBEGl(3)
        sprintf(msgbuf, "JobDispatcher::ProbeLauncher: Snd Msg %d Adr %d",
            TdCommutator::tthreadmsgProbe, tid);
        MYMSG(msgbuf,3);
    MYMSGENDl

    TdCommutator* tdc = hostlaunchers_[tid];

    if(tdc == NULL) {
        MYMSGBEGl(1)
            sprintf(msgbuf,"JobDispatcher::ProbeLauncher: Null Launcher %d",tid);
            MYMSG(msgbuf, 1);
        MYMSGENDl
        return;
    }

    // first, make sure the launcher is idle and there are no pending jobs
    bool idle = false, data_empty = false;

    for(; !idle || !data_empty;)
        idle = tdc->IsIdle(&data_empty, true/* wait */);

    // then, send a probe message
    tdc->Notify(TdCommutator::tthreadmsgProbe, tid);

    int rsp = tdc->Wait(TdCommutator::ttrespmsgProbed);

    if(rsp != TdCommutator::ttrespmsgProbed) {
        throw MYRUNTIME_ERROR(
        "JobDispatcher::ProbeLauncher: Invalid response from a launcher thread.");
    }

    MYMSGBEGl(3)
        sprintf(msgbuf, "JobDispatcher::ProbeLauncher: Rcv Msg %d Adr %d",
            rsp, tid);
        MYMSG(msgbuf, 3);
    MYMSGENDl
}

// WaitForAllLaunchersToFinish: wait until all launchers become idle;
inline
void JobDispatcher::WaitForAllLaunchersToFinish()
{
    for(int tid = 0; tid < (int)hostlaunchers_.size(); tid++)
        ProbeLauncher(tid);
}

// TerminateLauncher: terminate a launcher
void JobDispatcher::TerminateLauncher(int tid)
{
    char msgbuf[BUF_MAX];

    MYMSGBEGl(3)
        sprintf(msgbuf, "JobDispatcher::TerminateLauncher: Snd Msg %d Adr %d [no wait]",
                TdCommutator::tthreadmsgTerminate, tid);
        MYMSG(msgbuf,3);
    MYMSGENDl

    TdCommutator* tdc = hostlaunchers_[tid];

    if(tdc == NULL) {
        MYMSGBEGl(3)
            sprintf(msgbuf, "JobDispatcher::TerminateLauncher: Null Launcher %d", tid);
            MYMSG(msgbuf, 3);
        MYMSGENDl
        return;
    }

    tdc->Notify(TdCommutator::tthreadmsgTerminate, tid);
    // do not wait for a response
}

// TerminateAllLaunchers: terminate all launchers
void JobDispatcher::TerminateAllLaunchers()
{
    for(int tid = 0; tid < (int)hostlaunchers_.size(); tid++)
        TerminateLauncher(tid);
}


// Run: starting point for structure search and alignment
void JobDispatcher::PrepareDevices()
{
    MYMSG( "JobDispatcher::PrepareDevices", 3 );
    static const std::string preamb = "JobDispatcher::PrepareDevices: ";
    if(prepared_) return;
    prepared_ = true;
    // the first CUDA calls of the process when nothing registered the devices before
    if(DEVPROPs.GetNDevices() < 1) {
        HostLedger::Scope devreg("dsp-register-devices");
        DEVPROPs.RegisterDevices();
    }
    if(DEVPROPs.GetNDevices() < 1) return;
    const int totqrsposs = CLOptions::GetDEV_QRES_PER_PORTION();
    // the device-side allocation, which on this card is tens of GB of cudaMalloc, and the first CUDA calls that force
    // the context into existence
    HostLedger::Scope initializing("dsp-init-devmem");
    int didmm = DEVPROPs.GetDevIdWithMinRequestedMem();
    if(didmm < 0)
        throw MYRUNTIME_ERROR(preamb + "Failed to obtain required device id.");
    // Packed pair dispatch: a pair list is run as its pairsets' requested pairs, the reference fields of one row
    // (CuBatch), every kernel reading its buffer's query through the field table
    if(!PAIRMASK.Active())
        throw MYRUNTIME_ERROR(preamb + "sgseek aligns a pair list (the coarse alignment's or a round's): no pair "
            "mask is set.");
    // backtrack rows
    if(longest_query_) CuMemoryBase::PackedQueryRows() = longest_query_;
    else if(!CuMemoryBase::PackedQueryRows()) CuMemoryBase::PackedQueryRows() = (size_t)CLOptions::GetDEV_MAXALN();
    // the pairset derived from this device's memory and the candidate list's shape
    if(CLOptions::GetDEV_QRS_PER_PORTION() < 1) {
        const DeviceProperties* dprop = DEVPROPs.GetDevicePropertiesAt(didmm);
        if(!dprop || cand_perquery_ < 1 || cand_meanlen_ <= 0.0)
            throw MYRUNTIME_ERROR(preamb + "--dev-queries-per-portion=auto needs a candidate list "
                "(the call's) over a Foldseek reference database.");
        const size_t arena = CuMemoryBase::ArenaBytes()? CuMemoryBase::ArenaBytes(): dprop->reqmem_;
        const int nqrs = DeriveQueriesPerPairset(arena, totqrsposs);
        CLOPTASSIGN(DEV_QRS_PER_PORTION, nqrs);
        char msgbuf[BUF_MAX];
        sprintf(msgbuf, "Queries per pairset derived: %d (%zu candidates per query, mean length %.0f, "
            "device memory %zu MB), pairs packed into one row", nqrs, cand_perquery_, cand_meanlen_, arena / ONEM);
        message(msgbuf);
    }
    // create memory configuration for each device
    CreateDevMemoryConfigs();
    if(memdevs_.size() < 1)
        throw MYRUNTIME_ERROR(preamb + "Failed to create device memory configuration.");
    // initialize the memory sections of all devices according to the given maximum query length
    for(int dmc = 0; dmc < (int)memdevs_.size(); dmc++ ) {
        if(memdevs_[dmc] == NULL)
            continue;
        size_t szchdata = memdevs_[dmc]->CalcMaxDbDataPortionSize(totqrsposs);
        // get globally valid data portion size
        if(didmm == dmc) {
            portiondatasize_ = szchdata;
            portiondatalen_ = memdevs_[dmc]->GetCurrentMaxDbPos();
            portionnstrs_ = memdevs_[dmc]->GetCurrentMaxNDbStrs();
            // make sure max # structures does not exceed technical specifications
            portionnstrs_ = PCMIN(portionnstrs_,
                (size_t)memdevs_[dmc]->GetDeviceProp().GridMaxYdim());
        }
    }
    // create launcher threads
    CreateLauncherThreads(portiondatasize_, portiondatalen_, portionnstrs_);
    if(hostlaunchers_.size() < 1)
        throw MYRUNTIME_ERROR(preamb + "Failed to create launcher threads.");
}

// The pairset from the device's memory and the candidate list
int JobDispatcher::DeriveQueriesPerPairset(size_t reqmem, int totqrsposs) const
{
    CuMemoryBase model(reqmem, 1);
    model.CalcMaxDbDataPortionSize(totqrsposs);
    const double byposs = (double)model.GetCurrentMaxDbPos() / ((double)cand_perquery_ * cand_meanlen_);
    const double bystrs = (double)model.GetCurrentMaxNDbStrs() / (double)cand_perquery_;
    return mymax(1, (int)mymin(byposs, bystrs));
}

// The state the query pairsets carry from one to the next (Run's, an item's in Serve): the score threshold, a pairset's
// query portion per launcher, each launcher's first query serial number and the queries read so far
struct JobDispatcher::Pairsets {
    float scorethld = 0.0f;
    std::unique_ptr<char**[]> querydescs;// query descriptions
    std::unique_ptr<char**[]> querypmbegs;// encapsulated query structure data
    std::unique_ptr<char**[]> querypmends;// encapsulated query structure data
    std::vector<int> qrysernrbegs;// query beginning serial numbers for each pairset
    std::unique_ptr<TSCounterVar*[]> qrstscnt;// counter of how many agents read the data
    size_t ntotqstrs = 0;
    int qpairset = 0;
};

void JobDispatcher::Run()
{
    MYMSG( "JobDispatcher::Run", 3 );
    Dispatch(nullptr);
}

void JobDispatcher::Serve(DispatchQueue& queue)
{
    MYMSG( "JobDispatcher::Serve", 3 );
    Dispatch(&queue);
}

void JobDispatcher::Dispatch(DispatchQueue* queue)
{
    static const std::string preamb = "JobDispatcher::Run: ";

    myruntime_error mre;
    size_t portiondatasize = 0UL;
    size_t portiondatalen = 0UL;// maximum total length of db structure positions that can be processed at once
    size_t portionnstrs = 0UL;// maximum number of db structures allowed to be processed at once
    int totqrsposs = CLOptions::GetDEV_QRES_PER_PORTION();

    Pairsets state;
    state.scorethld = CLOptions::GetO_S();

    size_t qrsportiondatalen = totqrsposs;
    size_t qrsportiondatasize = PMBatchStrData::GetPMDataSizeUB(qrsportiondatalen);
    size_t qrsportionnstrs = (size_t)CLOptions::GetDEV_QRS_PER_PORTION();

    PrepareDevices();
    if(DEVPROPs.GetNDevices() < 1) {
        warning("There is no available device to run the program on.");
        message("Please use a version to run on CPU.");
        return;
    }
    qrsportionnstrs = (size_t)CLOptions::GetDEV_QRS_PER_PORTION();// derived in PrepareDevices when asked
    portiondatasize = portiondatasize_;
    portiondatalen = portiondatalen_;
    portionnstrs = portionnstrs_;

    try {
        MyMpTimer<> inittimer;
        // the readers and the reference list; no file is parsed here
        inittimer.Start();
        if(portiondatasize < 1 || portiondatalen < 1 || portionnstrs < 1)
            throw MYRUNTIME_ERROR(preamb + "Invalid calculated data portion size.");
        CreateReaders(portiondatasize, portiondatalen, portionnstrs);
        inittimer.Stop();
        HostLedger::Add("dsp-init-filelist", inittimer.GetElapsedTime());

        MYMSGBEGl(1)
            char strbuf[BUF_MAX];
            sprintf(strbuf, "Processing in portions of: "
                "size %zu length %zu #structures %zu",
                portiondatasize, portiondatalen, portionnstrs);
            MYMSG(strbuf, 1);
        MYMSGENDl

        state.querydescs.reset(new char**[hostlaunchers_.size()]);
        state.querypmbegs.reset(new char**[hostlaunchers_.size()]);
        state.querypmends.reset(new char**[hostlaunchers_.size()]);
        state.qrysernrbegs.resize(hostlaunchers_.size(), 0);
        state.qrstscnt.reset(new TSCounterVar*[hostlaunchers_.size()]);

        if(!(state.querydescs) || !(state.querypmbegs) || !(state.querypmends) || !(state.qrstscnt))
            throw MYRUNTIME_ERROR(preamb + "Not enough memory.");

        qrsreader_->SetPortionSize(qrsportiondatasize, qrsportiondatalen, qrsportionnstrs);

        // the items whose pairsets are all submitted: launched once the launcher is next waited on, when it has handed
        // every one of their pairsets to the finalizer
        std::vector<size_t> submitted;
        auto waited = [&]() {
            if(submitted.empty()) return;
            const unsigned long long handed = HITS.Handed();
            for(size_t id: submitted) if(queue->launched) queue->launched(id, handed);
            submitted.clear();
        };
        if(!queue) RunPairsets(state, nullptr);
        else for(DispatchQueue::Item item;;) {
            // none at hand: the launcher waited on, so the items before are launched, then the next awaited
            if(!queue->Next(item, false)) {
                for(int tid = 0; tid < (int)hostlaunchers_.size(); tid++)
                    WaitForLauncher(tid);
                waited();
                if(!queue->Next(item, true)) break;
            }
            {   HostLedger::Scope listing("dsp-item-queries");
                queries_->RestrictTo(item.queries);
                queries_->Construct();
                qrsreader_->Select(nullptr);
            }
            RunPairsets(state, waited);
            submitted.push_back(item.id);
        }

        // wait for the launchers to finish
        for(int tid = 0; tid < (int)hostlaunchers_.size(); tid++)
            WaitForLauncher(tid);
        if(queue) waited();

        WaitForAllLaunchersToFinish();

    } catch(myexception const& ex) {
        mre = ex;
    } catch(std::exception const& ex) {
        mre = MYRUNTIME_ERROR(preamb + ex.what());
    } catch(...) {
        mre = MYRUNTIME_ERROR(preamb + "Exception caught.");
    }

    TerminateAllLaunchers();

    if(mre.isset())
        throw mre;

    MYMSG("Done.",1);
}

void JobDispatcher::RunPairsets(Pairsets& state, const std::function<void()>& waited)
{
    static const std::string preamb = "JobDispatcher::Run: ";
    char msgbuf[BUF_MAX];
    bool newsetqrs = true;
    std::unique_ptr<char**[]>& querydescs = state.querydescs;
    std::unique_ptr<char**[]>& querypmbegs = state.querypmbegs;
    std::unique_ptr<char**[]>& querypmends = state.querypmends;
    std::vector<int>& qrysernrbegs = state.qrysernrbegs;
    std::unique_ptr<TSCounterVar*[]>& qrstscnt = state.qrstscnt;
    size_t& ntotqstrs = state.ntotqstrs;
    const float scorethld = state.scorethld;

    // a reference portion and the next one, read while the launcher runs the one before
    char** bdbCdescs, **bdbCpmbeg, **bdbCpmend;// structure descriptions and data
    TSCounterVar* tscnt;// counter of how many agents read the data
    char** bdbCdescsNext, **bdbCpmbegNext, **bdbCpmendNext;
    TSCounterVar* tscntNext;
    int tid = JDSP_LAUNCHER_BUSY;// launcher id

    // QUERY PAIRSETS..
    for(int& qpairset = state.qpairset;;)
    {
        newsetqrs = true;

        memset(querydescs.get(), 0, hostlaunchers_.size() * sizeof(void*));
        memset(querypmbegs.get(), 0, hostlaunchers_.size() * sizeof(void*));
        memset(querypmends.get(), 0, hostlaunchers_.size() * sizeof(void*));
        memset(qrstscnt.get(), 0, hostlaunchers_.size() * sizeof(void*));

        int wrk = 0;
        for(; wrk < (int)hostlaunchers_.size(); wrk++) {
            qrysernrbegs[wrk] = ntotqstrs;

            {   // the dispatcher reading the queries, once per query pairset
                HostLedger::Scope qrswait("dsp-qrs-readwait");
                if(!qrsreader_->Next(querydescs[wrk], querypmbegs[wrk], querypmends[wrk], qrstscnt[wrk]))
                    // leave if no data
                    break;
            }

            size_t nqstrs = PMBatchStrData::GetNoStructs(querypmbegs[wrk], querypmends[wrk]);
            size_t nqposs = PMBatchStrData::GetNoPosits(querypmbegs[wrk], querypmends[wrk]);

            MYMSGBEGl(1)
                sprintf(msgbuf,"%s[*******] Query PAIRSET No. %d: "
                        "%zu positions (%zu strs.) assigned to launcher %d",
                        NL, qpairset, nqposs, nqstrs, wrk);
                MYMSG(msgbuf,1);
            MYMSGENDl

            ntotqstrs += (int)nqstrs;
            qpairset++;
        }

        if(wrk < 1) break;

        {   // the pairset's per-stage ranges: the dispatcher's time between two pairsets' kernels was 0.74 s

            std::vector<std::string> keys;
            {   HostLedger::Scope keying("dsp-block-keys");
                for(size_t w = 0; w < wrk; w++) {
                    const size_t n = PMBatchStrData::GetNoStructs(querypmbegs[w], querypmends[w]);
                    for(size_t q = 0; q < n; q++) keys.push_back(PairMask::Key(querydescs[w][q]));
                }
            }
            // a mask still being filled by the coarse alignment: this pairset's queries first
            {   HostLedger::Scope maskwait("dsp-mask-wait");
                PAIRMASK.WaitForQueries(keys);
            }
            std::shared_ptr<const PairMask::References> references;
            {   HostLedger::Scope selecting("dsp-block-select");
                references = PAIRMASK.SelectReferences(keys);
            }
            // the reference list is this pairset's references and nothing else of the database: the reader reads the
            // list through references that a refill in place keeps valid, so the list is O(pairset) whatever the
            // database is
            {   HostLedger::Scope listing("dsp-block-filelist");
                // with their database keys when the mask carries them: each entry then found by a binary search in the
                // index files, nothing the database's size read
                auto keyed = PAIRMASK.KeysFor(*references);
                if(keyed->size() == references->size()) references_->RestrictTo(keyed);
                else references_->RestrictTo(references);
                references_->Construct();
            }
            {   HostLedger::Scope setting("dsp-set-readers");
                reader_->Select(references);
            }
        }

        bool datapresent;
        {   HostLedger::Scope refwait("dsp-ref-readwait");
            datapresent = reader_->Next(bdbCdescs, bdbCpmbeg, bdbCpmend, tscnt);
        }

        // reset the counter for queries if no portion with data:
        if(!datapresent)
            for(int w = 0; w < (int)hostlaunchers_.size(); w++)
                qrstscnt[w]->reset();

        // PORTIONS..
        for(int chkno = 0; datapresent; chkno++)
        {
            // the next portion, read while the launcher runs the previous one: only what exceeds that shows up as
            // wrk-idle
            bool datapresentNext;
            {   HostLedger::Scope refwait("dsp-ref-readwait");
                datapresentNext = reader_->Next(bdbCdescsNext, bdbCpmbegNext, bdbCpmendNext, tscntNext);
            }
            const bool lastportion = !datapresentNext;

            size_t nCstrs = PMBatchStrData::GetNoStructs(bdbCpmbeg, bdbCpmend);
            size_t nposits = PMBatchStrData::GetNoPosits(bdbCpmbeg, bdbCpmend);

            // NOTE: wait for all launchers to finish; new portion implies new data!
            for(tid = 0; tid < (int)hostlaunchers_.size(); tid++)
                WaitForLauncher(tid);
            if(waited) waited();

            MYMSGBEGl(1)
                sprintf(msgbuf,"%s[=======] Processing database PORTION No. %d: "
                        "%zu ref. positions (%zu strs.)",
                        NL, chkno, nposits, nCstrs);
                MYMSG(msgbuf,1);
            MYMSGENDl

            // QUERIES passed to LAUNCHERS...
            {   HostLedger::Scope submitting("dsp-submit");
            for(tid = 0; tid < (int)hostlaunchers_.size(); tid++)
            {
                if(!PMBatchStrData::ContainsData(bdbCpmbeg, bdbCpmend))
                    throw MYRUNTIME_ERROR(preamb + "Structure data is empty.");
                SubmitLauncherJob(
                    tid, chkno+1, lastportion,
                    newsetqrs,
                    qrysernrbegs[tid],
                    scorethld,
                    (const char**)querydescs[tid], querypmbegs[tid], querypmends[tid],
                    (const char**)bdbCdescs, bdbCpmbeg, bdbCpmend,
                    qrstscnt[tid], tscnt);
            }
            }

            newsetqrs = false;
            datapresent = datapresentNext;
            bdbCdescs = bdbCdescsNext; bdbCpmbeg = bdbCpmbegNext; bdbCpmend = bdbCpmendNext;
            tscnt = tscntNext;
        }// for(int chkno...)//PORTIONS

    }// for(int qpairset...)//query pairsets
}
