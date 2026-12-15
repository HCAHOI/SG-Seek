// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2023 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#ifndef __JobDispatcher_h__
#define __JobDispatcher_h__

#include "libutil/mybase.h"

#include <stdio.h>

#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <vector>

#include "libutil/CLOptions.h"
#include "tsafety/TSCounterVar.h"

#include <string>
#include <unordered_set>
#include "libgenp/gdats/FoldseekDBIndex.h"
#include "libgenp/gdats/PMBatchStrData.h"
#include "libgenp/gdats/PortionReader.h"
// #include "libmycu/culayout/CuDeviceMemory.cuh"
#include "libmycu/cubatch/TdCommutator.h"
// #include "libmycu/cuproc/Devices.h"

#define JDSP_LAUNCHER_BUSY -1

class JobDispatcher;

// --graph-walk-stream: the items a persistent dispatcher serves (JobDispatcher::Serve) in the order pushed, each a set
// of the call's queries whose pairs are in the mask.
class DispatchQueue {
public:
    struct Item { size_t id = 0; std::shared_ptr<const std::unordered_set<std::string>> queries; };
    void Push(Item item) {
        {   std::lock_guard<std::mutex> lock(mutex_);
            items_.push_back(std::move(item));
        }
        changed_.notify_all();
    }
    // no more items: Serve ends once those pushed are served
    void Close() { { std::lock_guard<std::mutex> lock(mutex_); closed_ = true; } changed_.notify_all(); }
    // the next item; false when there is none (wait: none once closed)
    bool Next(Item& item, bool wait) {
        std::unique_lock<std::mutex> lock(mutex_);
        if(wait) changed_.wait(lock, [this]() { return closed_ || !items_.empty(); });
        if(items_.empty()) return false;
        item = std::move(items_.front());
        items_.pop_front();
        return true;
    }
    std::function<void(size_t id, unsigned long long handed)> launched;
private:
    std::mutex mutex_;
    std::condition_variable changed_;
    std::deque<Item> items_;
    bool closed_ = false;
};

// _________________________________________________________________________ Class JobDispatcher Implementation of
// distributing jobs over CPU and GPU threads
class JobDispatcher
{
public:
    // queries, the call's queries (a view of the query database, in its order)
    JobDispatcher(
            std::shared_ptr<const QueryView> queries,
            const std::vector<std::string>& dnamelist,
            std::vector<std::unique_ptr<CuDeviceMemory>>* sharedmemory = nullptr,
            std::shared_ptr<const std::unordered_set<std::string>> querynames = nullptr,
            std::shared_ptr<std::shared_ptr<void>> launcherhost = nullptr
    );


    ~JobDispatcher();

    void Run();

    // --graph-walk-stream
    void Serve(DispatchQueue& queue);

    // The device side of a search, separable from Run(): the device with the least requested memory, the results
    // writer, the device memory configurations and the portion they size, the launcher threads.
    void PrepareDevices();

    // What a query pairset will hold under a pair mask: candidates per query and their mean length, from which
    // --dev-queries-per-portion=auto derives the pairset (DeriveQueriesPerPairset).
    void SetCandidateModel(size_t perquery, double meanlength) {
        cand_perquery_ = perquery; cand_meanlen_ = meanlength;
    }
    // The longest query of the search (0 when unknown): packed pair dispatch sizes its backtrack rows with it
    // (CuMemoryBase::PackedQueryRows).
    void SetLongestQuery(size_t length) { longest_query_ = length; }

    const std::vector<std::string>& GetDNamelist() const { return dnamelist_; }

protected:
    // the readers of the query and the reference databases, on the dispatcher's thread
    void CreateReaders(size_t portiondatasize, size_t portiondatalen, size_t portionnstrs);

    void CreateDevMemoryConfigs();


    void CreateLauncherThreads(
        size_t portiondatasize, size_t portiondatalen, size_t portionnstrs);

    void SubmitLauncherJob(
        int tid, int portionno, bool lastportion,
        bool newsetqrs,
        int qrysernrbeg,
        float scorethld,
        const char** querydesc, char** querypmbeg, char** querypmend,
        const char** bdbCdesc, char** bdbCpmbeg, char** bdbCpmend,
        TSCounterVar* qrstscnt, TSCounterVar* tscnt);

    void WaitForLauncher(int tid);

    void ProbeLauncher(int tid);

    void TerminateLauncher(int tid);

    void TerminateAllLaunchers();

    void WaitForAllLaunchersToFinish();


private:
    std::vector<std::unique_ptr<CuDeviceMemory>>* sharedmemory_ = nullptr;
    std::shared_ptr<std::shared_ptr<void>> launcherhost_;// the session's holder of the launcher's host memory
    std::vector<std::string> dnamelist_;// the reference database
    bool prepared_ = false;// PrepareDevices() done
    size_t cand_perquery_ = 0;// candidates per query under a mask, 0 when there is no list
    double cand_meanlen_ = 0.0;// their mean length
    size_t longest_query_ = 0;// the longest query, 0 when unknown
    int DeriveQueriesPerPairset(size_t reqmem, int totqrsposs) const;
    struct Pairsets;
    // Run's and Serve's body: queue null, Run's one pass over queries_
    void Dispatch(DispatchQueue* queue);
    // the query pairsets queries_'s reader gives, each with its reference portions submitted; waited after every wait
    // for the launchers
    void RunPairsets(Pairsets& state, const std::function<void()>& waited);
    size_t portiondatasize_ = 0, portiondatalen_ = 0, portionnstrs_ = 0;// the portion PrepareDevices() sized
    std::vector<CuDeviceMemory*> memdevs_;// memory configurations for devices
    std::vector<TdCommutator*> hostlaunchers_;// host launcher threads

    std::unique_ptr<EntryList> queries_;
    std::unique_ptr<EntryList> references_;

    std::unique_ptr<PortionReader> qrsreader_;// reader of the query database
    std::unique_ptr<PortionReader> reader_;// reader of the reference database
};


// ////////////////////////////////////////////////////////////////////////// INLINES

#endif// __JobDispatcher_h__
