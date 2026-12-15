// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2026 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#include "libmycu/culetters/culetters.cuh"
#include "libmycu/cuwords/cuwords.cuh"
#include "libutil/mybase.h"

#include <errno.h>
#include <unistd.h>
#include <stdio.h>
#include <stdlib.h>

#include <string>
#include <fstream>
#include <iostream>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <limits>
#include <cmath>
#include <cctype>
#include "libmycu/culayout/cuconstant.cuh"
#include "libmycu/culayout/CuDeviceMemory.cuh"
#include "libgenp/gproc/PairMask.h"
#include "libgenp/gproc/StartTransforms.h"
#include "libgenp/gproc/HitCollector.h"
#include "libgenp/gproc/HitsTable.h"
#include "libgenp/gdats/FoldseekDBIndex.h"
#include "prefilter/Prefilter.h"
#include "prefilter/ScanGate.h"
#include "prefilter/AaScore.h"
#include "foldseek/FoldseekPlan.h"
#include "coarse/CoarseAlign.h"
#include "coarse/SeqAlign.h"
#include "coarse/StructureDB.h"
#include "polish/GraphWalk.h"
#include "polish/WalkStream.h"
#include "libmycu/cuscore/cuscore.cuh"
#include "libmycu/curefine/fbr_clocks.h"
#include "libmycu/cudp/tile_dp_counters.h"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <future>
#include <list>
#include <map>
#include <mutex>
#include <set>
#include <thread>
#include <tuple>
#include <vector>
#include <exception>
#include <algorithm>

#include "incconf/localconfig.h"
#include "libutil/CLOptions.h"
#include "libutil/hostledger.h"
#include "options.h"
#include "libgenp/gdats/PMBatchStrData.h"

#   include "libmycu/cuproc/Devices.h"
#   include "libmycu/cuproc/JobDispatcher.h"


// the host memory available to this process now: /proc/meminfo's MemAvailable, and under a cgroup v2 limit the limit's
// headroom over the working set when smaller (--nominate-tm's cap).
static unsigned long long HostMemoryAvailable()
{
    unsigned long long available = 0;
    {   std::ifstream meminfo("/proc/meminfo");
        std::string line; unsigned long long kb = 0;
        while(std::getline(meminfo, line))
            if(sscanf(line.c_str(), "MemAvailable: %llu kB", &kb) == 1) { available = kb << 10; break; }
    }
    std::ifstream maxf("/sys/fs/cgroup/memory.max"), curf("/sys/fs/cgroup/memory.current");
    std::string limit; unsigned long long current = 0;
    if(maxf >> limit && limit != "max" && curf >> current) {
        unsigned long long inactive = 0;
        {   std::ifstream stat("/sys/fs/cgroup/memory.stat");
            std::string line; unsigned long long bytes = 0;
            while(std::getline(stat, line))
                if(sscanf(line.c_str(), "inactive_file %llu", &bytes) == 1) { inactive = bytes; break; }
        }
        const unsigned long long max = std::stoull(limit);
        const unsigned long long working = current > inactive? current - inactive: 0;
        const unsigned long long headroom = max > working? max - working: 0;
        if(!available || headroom < available) available = headroom;
    }
    return available;
}

#ifdef FBR_PHASE_CLOCKS
// FragmentBasedDPAlignmentRefinement's phase cycles since the last line, one line a kind
static void LogFbrClocks(const char* where)
{
    unsigned long long c[fbrcKinds][fbrcN];
    TakeFbrClocks(c);
    for(int k = 0; k < fbrcKinds; k++)
        fprintf(stderr, "FBR_CLOCKS %s kind %d setup %llu cc %llu kabsch %llu score %llu final %llu blocks %llu "
            "iterations %llu\n", where, k, c[k][fbrcSetup], c[k][fbrcCC], c[k][fbrcKabsch], c[k][fbrcScore],
            c[k][fbrcFinal], c[k][fbrcBlocks], c[k][fbrcIterations]);
    fflush(stderr);
}
#else
static void LogFbrClocks(const char*) {}
#endif

// A call's report (sgseek_report): the numbers its log lines carry, as one JSON object, so a caller reads them
// without parsing the log.
class Report {
public:
    void Clear() { fields_.clear(); ledgers_.clear(); }
    void Set(const std::string& key, const std::string& json) { fields_.emplace_back(key, json); }
    void Set(const std::string& key, unsigned long long n) { Set(key, std::to_string(n)); }
    static std::string Seconds(double s) { char b[64]; snprintf(b, sizeof(b), "%.3f", s); return b; }
    // a host ledger's lines on the log and its seconds in the report, under its name, in the order reported
    void Ledger(const char* name) {
        ledgers_ += std::string(ledgers_.empty()? "": ", ") + "{\"name\": \"" + name + "\", \"seconds\": " +
                    HostLedger::Report(name, 1) + "}";
    }
    std::string Json() const {
        std::string json = "{";
        for(const auto& field: fields_) json += (json.size() > 1? ", \"": "\"") + field.first + "\": " + field.second;
        return json + (json.size() > 1? ", ": "") + "\"ledgers\": [" + ledgers_ + "]}";
    }
private:
    std::vector<std::pair<std::string, std::string>> fields_;
    std::string ledgers_;
};

// The first pass's coarse alignment as delivered, folded into one number (FNV-1a over each delivered query's name, its
// targets' keys and their starts' bytes, in delivery order)
class Digest {
public:
    void Add(const void* data, size_t size) {
        const unsigned char* p = static_cast<const unsigned char*>(data);
        for(size_t i = 0; i < size; i++) { hash_ ^= p[i]; hash_ *= 1099511628211ULL; }
    }
    void Query(const std::string& name, const std::vector<unsigned long long>& keys, const std::vector<float>& starts) {
        Add(name.data(), name.size() + 1);
        Add(keys.data(), keys.size() * sizeof(unsigned long long));
        Add(starts.data(), starts.size() * sizeof(float));
        queries_++;
    }
    std::string Hex() const { char b[32]; snprintf(b, sizeof(b), "\"%016llx\"", hash_); return b; }
    unsigned long long Queries() const { return queries_; }
private:
    unsigned long long hash_ = 1469598103934665603ULL, queries_ = 0;
};

// --graph-walk: the graph walk (the deleted Python walk of run.py, with --graph-walk-late-nomination) in this process,
// after the nomination's two rounds (--nominate-tm, --nominate-union=1) as the first pass.
struct CoarseScreen {
    double t = -std::numeric_limits<double>::infinity();
    std::atomic<unsigned long long> held{0};
    bool On() const { return t > -std::numeric_limits<double>::infinity(); }
    // which of a query's delivered pairs (scores, the query's and each target's length) go on
    std::vector<char> Keep(const std::vector<int>& scores, size_t lq, const std::vector<size_t>& lt) {
        std::vector<char> keep(scores.size(), 1);
        if(!On() || scores.empty()) return keep;
        size_t best = 0, kept = 0;
        for(size_t i = 0; i < scores.size(); i++) {
            keep[i] = lq && lt[i] && scores[i] / std::sqrt((double)lq * (double)lt[i]) >= t;
            kept += keep[i];
            if(scores[i] > scores[best]) best = i;
        }
        if(!keep[best]) { keep[best] = 1; kept++; }
        held += scores.size() - kept;
        return keep;
    }
};
static CoarseScreen COARSESCREEN;

// A database entry's residues (its sequence record less the newline and the terminator)
static size_t ResiduesOf(const FoldseekDBEntry* e) { return e && e->seqlength >= 2? e->seqlength - 2: 0; }

// COARSESCREEN over a query's delivered pairs, the lengths from the query view and the target table
static std::vector<char> ScreenOf(const std::vector<int>& scores, unsigned int querykey,
                                  const std::vector<unsigned long long>& keys, const QueryView& queries,
                                  const std::unordered_map<unsigned long long, FoldseekDBEntry>& table)
{
    if(!COARSESCREEN.On()) return std::vector<char>(keys.size(), 1);
    std::vector<size_t> lt(keys.size());
    for(size_t i = 0; i < keys.size(); i++) { auto r = table.find(keys[i]); lt[i] = r == table.end()? 0: ResiduesOf(&r->second); }
    return COARSESCREEN.Keep(scores, ResiduesOf(queries.Find(querykey)), lt);
}

// a walk node's TM_avg as it enters the walk: 0 below --graph-walk-floor (0 by default: unchanged)
static inline double Floored(double tm, double floor) { return floor <= tm? tm: 0.0; }

struct GraphWalkRun {
    std::string spec;                                   // <graph dir>:<budget>:<width>
    std::shared_ptr<const QueryView> queries;           // the call's queries (--qrs)
    std::string refdb;                                  // the representatives (--rfs); <refdb>_seq the members
    std::string outdir;
    std::vector<std::unique_ptr<CuDeviceMemory>>* memory;
    CoarseOptions coarseopts;                                 // the rounds' coarse alignment (start set)
    int qrsperportion;                                    // the configured pairset (0: derived per round)
    double c, tm;                                       // the row key's coefficient; the nomination's threshold
    HitsTable* hits = nullptr;                          // --hits-table: the final rows
    std::shared_ptr<std::shared_ptr<void>> launcherhost;  // the session's launcher host memory
    Report* report = nullptr;                           // the call's report
    // --graph-walk-scored=graph (false: today's walk)
    bool scored = false;
    // --graph-walk-floor=t: a representative aligned below TM_avg t enters the walk at 0 (0, the default: at its TM_avg)
    double floor = 0.0;
    // --graph-walk-stream=1: the rounds per query (WalkStream.h); the representatives' entries for an item's reserve
    bool stream = false;
    const std::unordered_map<unsigned long long, FoldseekDBEntry>* table = nullptr;
    // --nominate-level=sub: the late nomination's sub level (null or off: every member aligned); the first pass's
    // nomination's counts under it (aligned, inherited, without a row), reported with the late one's
    const SubLevel* sub = nullptr;
    size_t firstaligned = 0, firstinherited = 0, firstmissing = 0;
    // --alignments-table: every row's alignment collected; the first pass's inherited members (Session::Search's),
    // whose rows, with the late nomination's, take their member's own alignment (RunGraphWalk)
    bool alignments = false;
    const std::vector<InheritedMember>* firstinheritedlist = nullptr;
};

// fn(i) for every i < n over the host's threads (at most 32), each thread taking the next i; fn must not throw
static void ForEachIndex(size_t n, const std::function<void(size_t)>& fn)
{
    std::atomic<size_t> next{0};
    auto work = [&]() { for(size_t i; (i = next++) < n; ) fn(i); };
    std::vector<std::thread> threads;
    const size_t count = std::max<size_t>(1, std::min<size_t>({32, std::thread::hardware_concurrency(), n}));
    for(size_t t = 1; t < count; t++) threads.emplace_back(work);
    work();
    for(std::thread& thread: threads) thread.join();
}

static void RunGraphWalk(const GraphWalkRun& run,
    const std::map<std::string, std::vector<CollectedHit>>& round1,
    const std::map<std::string, std::vector<CollectedHit>>& round2,
    const std::unordered_map<std::string, unsigned long long>& repkeys,
    const std::map<std::string, std::string>& names,
    const FoldseekClusters& clusters, const FoldseekDB& members)
{
    typedef std::chrono::steady_clock Clock;
    auto since = [](Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); };
    // each phase's host ledger on its own: the first pass's round 2 above, then the rounds', the nomination's
    run.report->Ledger("round2 ledger");
    HostLedger::Reset();
    ProfileScope walkprofile("p2-walk");
    const Clock::time_point began = Clock::now();
    const double firstpass = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - gtSTART).count();
    size_t budget = 0, width = 0;
    std::string dir;
    {   const size_t b = run.spec.rfind(':'), a = b == std::string::npos || b == 0? std::string::npos: run.spec.rfind(':', b - 1);
        char* end1 = nullptr; char* end2 = nullptr;
        if(a != std::string::npos) {
            dir = run.spec.substr(0, a);
            budget = strtoul(run.spec.c_str() + a + 1, &end1, 10);
            width = strtoul(run.spec.c_str() + b + 1, &end2, 10);
        }
        if(dir.empty() || !end1 || *end1 != ':' || !end2 || *end2 || !budget || !width)
            throw MYRUNTIME_ERROR("--graph-walk=<graph dir>:<budget>:<width>: " + run.spec);
    }
    WalkGraph graph;
    std::string why;
    if(!LoadWalkGraph(dir, dir + "/keys-" + my_basename(run.refdb.c_str()) + ".npy", graph, &why))
        throw MYRUNTIME_ERROR("--graph-walk: " + why);
    std::shared_ptr<const FoldseekDB> reps = FoldseekDB::Open(run.refdb);
    if(!reps->Ok()) throw MYRUNTIME_ERROR("--graph-walk: cannot read " + run.refdb);
    const double meanlength = reps->MeanSeqLength();
    auto tmavg = [](const CollectedHit& h) { return (JsonTM(h.tmq) + JsonTM(h.tmr)) / 2; };
    // per query (the mask's key, its name in the query database): the joined entries so far, one per reference at its
    // higher row key, the earlier on a tie; the walk's state
    std::map<std::string, std::unordered_map<std::string, const CollectedHit*>> joined;
    auto joininto = [&](std::unordered_map<std::string, const CollectedHit*>& best, const std::vector<CollectedHit>& hits) {
        for(const CollectedHit& hit: hits) {
            auto it = best.find(hit.reference);
            if(it == best.end()) best.emplace(hit.reference, &hit);
            else if(RankKey(*it->second, run.c) < RankKey(hit, run.c)) it->second = &hit;
        }
    };
    auto join = [&](const std::string& query, const std::vector<CollectedHit>& hits) { joininto(joined[query], hits); };
    // query name -> its key in the query database; a query's key -> its place in the view, the order the search's
    // pairsets take the queries in
    std::unordered_map<std::string, unsigned long long> querykeys;
    std::unordered_map<unsigned int, size_t> viewplace;
    for(const QueryEntry& entry: run.queries->Entries()) {
        querykeys.emplace(entry.name, entry.key);
        viewplace.emplace((unsigned int)entry.key, viewplace.size());
    }
    // --graph-walk-scored=graph: every query's key of a candidate (WalkScoring), the edge it joins by, aligned by the
    // clustering ahead of k-mer only, then its parent's TM_avg (2 * aligned + TM_avg; the best parent's)
    const bool scoredwalk = run.scored;
    if(scoredwalk && !LoadEdgeKinds(dir, graph, &why)) throw MYRUNTIME_ERROR("--graph-walk-scored=graph: " + why);
    const WalkScoring scoring{[&graph](int, int64_t edge, double tm) { return (graph.aligned[edge]? 2.0: 0.0) + tm; }};
    std::map<std::string, WalkQuery> walks;
    std::unordered_map<std::string, int> nodeof;                // every aligned or picked representative's node
    const std::string pickspath = run.outdir + "/../beam-picks.tsv";
    std::ofstream picked(pickspath);
    if(!picked) throw MYRUNTIME_ERROR("--graph-walk: cannot write " + pickspath);
    // the start
    static const std::vector<CollectedHit> none;
    {   HostLedger::Scope starting("tmbeam-start");
        std::vector<const std::string*> order;
        std::vector<std::unordered_map<std::string, const CollectedHit*>*> joins;
        std::vector<WalkQuery*> walkof;
        for(const auto& query: names) {
            order.push_back(&query.first);
            joins.push_back(&joined[query.first]);
            walkof.push_back(&walks[query.first]);
        }
        std::vector<std::vector<std::pair<const std::string*, int>>> nodes(order.size());
        std::vector<std::string> rows(order.size());
        ForEachIndex(order.size(), [&](size_t i) {
            const std::string& q = *order[i];
            auto r2 = round2.find(q), r1 = round1.find(q);
            joininto(*joins[i], r2 == round2.end()? none: r2->second);
            joininto(*joins[i], r1 == round1.end()? none: r1->second);
            WalkQuery& walk = *walkof[i];
            for(const auto& entry: *joins[i]) {
                auto key = repkeys.find(entry.first);
                const int node = key == repkeys.end()? -1: graph.Node(key->second);
                if(node < 0) continue;
                const double tm = tmavg(*entry.second);
                if(scoredwalk) walk.StartScored(node, Floored(tm, run.floor));
                else walk.Start(node, Floored(tm, run.floor));
                nodes[i].emplace_back(&entry.first, node);
                rows[i].append(q).append(1, '\t').append(entry.first).append("\t0\n");
            }
        });
        for(size_t i = 0; i < order.size(); i++) {
            for(const auto& node: nodes[i]) nodeof.emplace(*node.first, node.second);
            picked << rows[i];
        }
    }
    // the rounds
    std::list<std::map<std::string, std::vector<CollectedHit>>> rounds;  // kept: the joined entries point into them
    std::unordered_map<std::string, unsigned long long> keyof;           // a picked representative's key
    double coarsing = 0, searching = 0;
    size_t keyless = 0, total = 0;
    std::vector<size_t> perround;
    std::string roundsjson;
    size_t unexpandedtotal = 0, unscoredtotal = 0;
    // a number in the picks' file: %.6g
    auto number = [](double v) { char b[32]; snprintf(b, sizeof(b), "%.6g", v); return std::string(b); };
    // --graph-walk-stream=1: the rounds per query (WalkStream.h), the device side alive for the whole walk.
    std::string streamjson;
    if(run.stream) {
        std::vector<std::pair<const std::string, WalkQuery>*> queries;
        for(auto& entry: walks) queries.push_back(&entry);
        // each query's round in flight: its picks' keys and names; its rounds so far
        std::vector<std::vector<std::pair<unsigned long long, std::string>>> current(queries.size());
        std::vector<size_t> roundsof(queries.size(), 0);
        std::vector<PickStats> currentpool(queries.size());  // scored: each query's round in flight's
        // a query's round drawn: its picks, their names, the round's pool and the drawn keys (the query's own state
        // only)
        struct Drawn { std::vector<int> picks; std::vector<std::string> names; PickStats stats; std::vector<double> keys;
                       size_t keyless = 0; };
        auto draw = [&](size_t q, Drawn& d) {
            WalkQuery& walk = queries[q]->second;
            d.picks = scoredwalk?
                walk.PickScored(graph, budget, width, &d.keyless, scoring, &d.stats, &d.keys):
                walk.Pick(graph, budget, width, &d.keyless);
            d.names.resize(d.picks.size());
            for(size_t k = 0; k < d.picks.size(); k++) d.names[k] = reps->NameOf((unsigned long long)graph.keyof[d.picks[k]]);
        };
        // the drawn round taken: the walk's shared maps, the picks file's rows, the round in flight
        auto take = [&](size_t q, Drawn& d) {
            const std::string& query = queries[q]->first;
            WalkQuery& walk = queries[q]->second;
            const std::vector<int>& picks = d.picks;
            const PickStats& stats = d.stats;
            const std::vector<double>& drawnkeys = d.keys;
            keyless += d.keyless;
            current[q].clear();
            currentpool[q] = stats;
            const size_t before = walk.Spent() - picks.size();
            for(size_t k = 0; k < picks.size(); k++) {
                const unsigned long long key = (unsigned long long)graph.keyof[picks[k]];
                std::string& name = d.names[k];
                if(name.empty()) throw MYRUNTIME_ERROR("--graph-walk: representative " + std::to_string(key) + " has no name");
                nodeof[name] = picks[k];
                keyof[name] = key;
                picked << query << '\t' << name << '\t' << before + k + 1;
                if(scoredwalk)  // the query's own round: its last was issued before this pick
                    picked << '\t' << roundsof[q] + 1 << '\t' << number(drawnkeys[k]) << '\t' << stats.pool_before;
                picked << '\n';
                current[q].emplace_back(key, std::move(name));
            }
            return std::move(d.picks);
        };
        auto pick = [&](size_t q) { Drawn d; draw(q, d); return take(q, d); };
        // every query's first round, picked before the device side is set up: the largest shapes the pairset; drawn
        // over the host's threads, taken in the queries' order
        std::vector<std::vector<int>> first(queries.size());
        size_t most = 0;
        {   HostLedger::Scope picking("tmbeam-first-picks");
            std::vector<Drawn> drawn(queries.size());
            ForEachIndex(queries.size(), [&](size_t q) { draw(q, drawn[q]); });
            for(size_t q = 0; q < queries.size(); q++) most = std::max(most, (first[q] = take(q, drawn[q])).size());
        }
        std::vector<char> fresh(queries.size(), 1);
        auto picknext = [&](size_t q) -> std::vector<int> {
            if(fresh[q]) { fresh[q] = 0; return std::move(first[q]); }
            return pick(q);
        };
        if(most) {
            struct Item {
                size_t id = 0, most = 0, picks = 0;
                PickStats pool;                  // scored: its rounds', summed
                std::vector<std::string> names;  // its queries
                std::shared_ptr<std::unordered_set<std::string>> nameset;
                CandidateList list;
                std::unordered_map<unsigned int, const std::string*> queryof;
                std::unordered_map<unsigned long long, std::string> nameof;
                Clock::time_point issued, aligned;
                unsigned long long handed = 0;
                bool launched = false;
            };
            // a span's seconds: the time something was open in it
            struct Span {
                size_t open = 0; Clock::time_point since; double seconds = 0.0;
                void Begin() { if(!open++) since = Clock::now(); }
                void End() { if(!--open) seconds += std::chrono::duration<double>(Clock::now() - since).count(); }
            };
            std::mutex m;
            std::condition_variable cv;
            std::map<size_t, std::shared_ptr<Item>> live;  // issued, hits not pushed
            std::deque<std::shared_ptr<Item>> toalign;
            std::exception_ptr failure;
            bool stopping = false;
            size_t reserved = 0;
            const size_t room = run.coarseopts.reserve.upload + run.coarseopts.reserve.starts + CUSCORE_CARRY_BYTES;
            Span aligning, dispatching;
            STARTTFMS.Clear();
            STARTTFMS.Activate();
            PAIRMASK.Clear();
            PAIRMASK.Open();
            CLOPTASSIGN(C_COARSEREFINE, 1);
            CLOPTASSIGN(DEV_QRS_PER_PORTION, run.qrsperportion);
            HITS.Activate();
            MyMpTimer<> preparing;
            preparing.Start();
            JobDispatcher jdisp(run.queries, {run.refdb}, run.memory,
                std::make_shared<const std::unordered_set<std::string>>(), run.launcherhost);
            jdisp.SetCandidateModel(most, meanlength);
            jdisp.PrepareDevices();
            preparing.Stop();
            HostLedger::Add("tmbeam-prepare", preparing.GetElapsedTime());
            WalkStreamShape shape;
            shape.capacity = (size_t)std::max(1, CLOptions::GetDEV_QRS_PER_PORTION());
            shape.length = (size_t)std::max(1, CLOptions::GetDEV_QRES_PER_PORTION());
            shape.window = 2;
            shape.lengthof = [&](size_t q) -> size_t {
                auto qkey = querykeys.find(queries[q]->first);
                const QueryEntry* entry = qkey == querykeys.end()? nullptr: run.queries->Find(qkey->second);
                return entry && entry->seqlength >= 2? entry->seqlength - 2: 0;
            };
            auto fail = [&](std::exception_ptr error) {
                {   std::lock_guard<std::mutex> lock(m);
                    if(!failure) failure = error;
                }
                cv.notify_all();
            };
            DispatchQueue dispatch;
            dispatch.launched = [&](size_t id, unsigned long long handed) {
                {   std::lock_guard<std::mutex> lock(m);
                    auto it = live.find(id);
                    if(it != live.end()) { it->second->handed = handed; it->second->launched = true; }
                }
                cv.notify_all();
            };
            HITS.Listen([&]() { { std::lock_guard<std::mutex> lock(m); } cv.notify_all(); });
            auto align = [&]() {
                for(;;) {
                    std::shared_ptr<Item> item;
                    {   std::unique_lock<std::mutex> lock(m);
                        cv.wait(lock, [&]() { return stopping || !toalign.empty(); });
                        if(stopping) return;
                        item = toalign.front();
                        toalign.pop_front();
                    }
                    try {
                        CoarseOptions options = run.coarseopts;
                        std::string why;
                        options.reserve = CoarseDeviceReserve(options, item->list, true, &why, run.table);
                        if(!why.empty()) throw MYRUNTIME_ERROR("--graph-walk-stream: an item's coarse reserve: " + why);
                        options.reserve.upload = std::max<size_t>(options.reserve.upload, 1);
                        const size_t need = options.reserve.upload + options.reserve.starts + CUSCORE_CARRY_BYTES;
                        {   std::unique_lock<std::mutex> lock(m);
                            cv.wait(lock, [&]() { return stopping || !reserved || reserved + need <= room; });
                            if(stopping) return;
                            reserved += need;
                            aligning.Begin();
                        }
                        int scored = -1;
                        std::exception_ptr error;
                        try {
                            scored = RunCoarseAlign(options, item->most,
                                [&item, &run](unsigned int querykey, const std::vector<unsigned long long>& keys,
                                        const std::vector<float>& starts, const std::vector<int>& scores) {
                                    auto q = item->queryof.find(querykey);
                                    if(q == item->queryof.end()) return;
                                    const std::vector<char> keep = ScreenOf(scores, querykey, keys, *run.queries, *run.table);
                                    std::vector<std::pair<std::string, unsigned long long>> references;
                                    for(size_t i = 0; i < keys.size(); i++) {
                                        if(!keep[i]) continue;
                                        const std::string& name = item->nameof.at(keys[i]);
                                        // the start before the pair reaches the mask
                                        if(!starts.empty()) STARTTFMS.Add(*q->second, name, starts.data() + i * StartTransforms::NFIELDS);
                                        references.emplace_back(name, keys[i]);
                                    }
                                    PAIRMASK.ReplaceQuery(*q->second, references);
                                }, &why, item->list);
                        } catch(...) { error = std::current_exception(); }
                        {   std::lock_guard<std::mutex> lock(m);
                            reserved -= need;
                            aligning.End();
                            item->aligned = Clock::now();
                            if(!error && scored == 1) dispatching.Begin();
                        }
                        cv.notify_all();
                        if(error) std::rethrow_exception(error);
                        if(scored != 1) throw MYRUNTIME_ERROR("--graph-walk: an item's coarse alignment: " + why);
                        dispatch.Push({item->id, item->nameset});
                    } catch(...) { fail(std::current_exception()); return; }
                }
            };
            std::thread serving([&]() { try { jdisp.Serve(dispatch); } catch(...) { fail(std::current_exception()); } });
            std::vector<std::thread> aligners;
            for(int t = 0; t < 2; t++) aligners.emplace_back(align);
            // however the walk ends: the threads stopped and joined (the dispatcher once it has served what it holds),
            // the listener gone
            struct Leave {
                std::function<void()> leave;
                ~Leave() { leave(); }
            } leave{[&]() {
                {   std::lock_guard<std::mutex> lock(m);
                    stopping = true;
                }
                cv.notify_all();
                for(std::thread& thread: aligners) thread.join();
                dispatch.Close();
                serving.join();
                HITS.Listen(nullptr);
            }};
            auto issue = [&](WalkItem&& walkitem) {
                auto item = std::make_shared<Item>();
                item->id = walkitem.id;
                item->nameset = std::make_shared<std::unordered_set<std::string>>();
                for(const WalkRound& round: walkitem.rounds) {
                    const std::string& query = queries[round.query]->first;
                    auto qkey = querykeys.find(query);
                    if(qkey == querykeys.end())
                        throw MYRUNTIME_ERROR("--graph-walk: query " + query + " has no key in the Foldseek query database");
                    item->list.emplace_back((unsigned int)qkey->second, std::vector<unsigned int>());
                    item->queryof[(unsigned int)qkey->second] = &query;
                    for(const auto& p: current[round.query]) {
                        item->list.back().second.push_back((unsigned int)p.first);
                        item->nameof.emplace(p.first, p.second);
                    }
                    item->most = std::max(item->most, round.picks.size());
                    item->picks += round.picks.size();
                    item->names.push_back(query);
                    item->nameset->insert(query);
                    const PickStats& stats = currentpool[round.query];
                    item->pool.pool_before += stats.pool_before; item->pool.pool_added += stats.pool_added;
                    item->pool.drawn += stats.drawn; item->pool.unscored += stats.unscored;
                    item->pool.unexpanded += stats.unexpanded;
                    roundsof[round.query]++;
                    // its last round's hits are in: no pairset holds its set or its starts
                    PAIRMASK.ReplaceQuery(query, {});
                    STARTTFMS.ClearQuery(query);
                }
                // the list in the view's order, the order the pairsets take the queries in
                std::stable_sort(item->list.begin(), item->list.end(), [&viewplace](const auto& a, const auto& b) {
                    return viewplace.at(a.first) < viewplace.at(b.first); });
                perround.push_back(item->picks);
                total += item->picks;
                item->issued = Clock::now();
                {   std::lock_guard<std::mutex> lock(m);
                    live.emplace(item->id, item);
                    toalign.push_back(item);
                }
                cv.notify_all();
            };
            auto await = [&]() {
                std::vector<std::shared_ptr<Item>> done;
                {   std::unique_lock<std::mutex> lock(m);
                    auto finished = [&]() {
                        const unsigned long long finalised = HITS.Finalised();
                        for(const auto& entry: live)
                            if(entry.second->launched && entry.second->handed <= finalised) return true;
                        return false;
                    };
                    cv.wait(lock, [&]() { return failure || HITS.Failed() || finished(); });
                    if(failure) std::rethrow_exception(failure);
                    if(!finished()) throw MYRUNTIME_ERROR("--graph-walk-stream: the finalizer failed");
                    const unsigned long long finalised = HITS.Finalised();
                    for(auto it = live.begin(); it != live.end();) {
                        if(it->second->launched && it->second->handed <= finalised) {
                            done.push_back(it->second);
                            it = live.erase(it);
                            dispatching.End();
                        } else ++it;
                    }
                }
                std::vector<size_t> ids;
                for(const std::shared_ptr<Item>& item: done) {
                    rounds.push_back(HITS.Drain(item->names));
                    size_t aligned = 0, belowcut = 0;  // the item's picks with a hit, those at TM_avg < t
                    for(const auto& found: rounds.back()) {
                        auto walk = walks.find(found.first);
                        if(walk == walks.end()) continue;
                        std::unordered_set<std::string> hit1;
                        for(const CollectedHit& hit: found.second) {
                            auto node = nodeof.find(hit.reference);
                            if(node == nodeof.end()) continue;
                            const double tm = tmavg(hit);
                            if(hit1.insert(hit.reference).second) { aligned++; belowcut += tm < run.tm; }
                            if(scoredwalk) walk->second.Push(graph, node->second, Floored(tm, run.floor), scoring);
                            else walk->second.Push(node->second, Floored(tm, run.floor));
                        }
                        join(found.first, found.second);
                    }
                    const double seeds = std::chrono::duration<double>(item->aligned - item->issued).count();
                    const double search = since(item->aligned);
                    fprintf(stderr, "TMBEAM_ITEM %zu: %zu queries, %zu picks, seeds %.3f s, search %.3f s\n",
                        item->id + 1, item->names.size(), item->picks, seeds, search);
                    roundsjson += std::string(roundsjson.empty()? "": ", ") + "{\"queries\": " +
                        std::to_string(item->names.size()) + ", \"picks\": " + std::to_string(item->picks) +
                        ", \"seeds_seconds\": " + Report::Seconds(seeds) + ", \"search_seconds\": " +
                        Report::Seconds(search) + ", \"below_cut\": " + std::to_string(belowcut) + ", \"unaligned\": " +
                        std::to_string(item->picks - std::min(item->picks, aligned));
                    if(scoredwalk) {
                        const PickStats& pool = item->pool;
                        roundsjson += ", \"pool_before\": " + std::to_string(pool.pool_before) + ", \"pool_added\": " +
                            std::to_string(pool.pool_added) + ", \"pool_drawn\": " + std::to_string(pool.drawn) +
                            ", \"unscored_drawn\": " + std::to_string(pool.unscored) + ", \"drawn_from_unexpanded\": " +
                            std::to_string(pool.unexpanded);
                        unexpandedtotal += pool.unexpanded; unscoredtotal += pool.unscored;
                    }
                    roundsjson += "}";
                    ids.push_back(item->id);
                }
                fflush(stderr);
                return ids;
            };
            const size_t items = WalkStream(queries.size(), shape, picknext, issue, await);
            leave.leave();
            leave.leave = []() {};
            coarsing = aligning.seconds;
            searching = dispatching.seconds;
            size_t stray = 0;
            for(const auto& entry: HITS.Take()) stray += entry.second.size();
            if(stray) throw MYRUNTIME_ERROR("--graph-walk-stream: " + std::to_string(stray) + " hits of no item in flight");
            size_t mostrounds = 0, allrounds = 0;
            for(size_t n: roundsof) { mostrounds = std::max(mostrounds, n); allrounds += n; }
            char mean[32];
            snprintf(mean, sizeof(mean), "%.2f", queries.empty()? 0.0: (double)allrounds / (double)queries.size());
            fprintf(stderr, "TMBEAM_STREAM %zu items of at most %zu queries, %zu residues (window %zu); rounds a query "
                "%zu at most, %s on average\n", items, shape.capacity, shape.length, shape.window, mostrounds, mean);
            fflush(stderr);
            streamjson = ", \"stream\": {\"items\": " + std::to_string(items) + ", \"capacity\": " +
                std::to_string(shape.capacity) + ", \"length\": " + std::to_string(shape.length) + ", \"window\": " +
                std::to_string(shape.window) + ", \"query_rounds_max\": " + std::to_string(mostrounds) +
                ", \"query_rounds_mean\": " + mean + "}";
        }
    }
    else
    for(;;) {
        const Clock::time_point r0 = Clock::now();
        const size_t roundno = perround.size() + 1;
        PickStats pool;  // the round's, summed over the queries (scored)
        // the round's list, every query's picks in their order
        CandidateList given;
        std::unordered_map<unsigned int, const std::string*> queryof;
        std::unordered_map<unsigned long long, std::string> nameof;
        std::vector<std::string> queries;
        size_t most = 0, listed = 0;
        for(auto& entry: walks) {
            PickStats stats;
            std::vector<double> drawnkeys;
            const std::vector<int> picks = scoredwalk?
                entry.second.PickScored(graph, budget, width, &keyless, scoring, &stats, &drawnkeys):
                entry.second.Pick(graph, budget, width, &keyless);
            pool.pool_before += stats.pool_before; pool.pool_added += stats.pool_added; pool.drawn += stats.drawn;
            pool.unscored += stats.unscored; pool.unexpanded += stats.unexpanded;
            if(picks.empty()) continue;
            auto qkey = querykeys.find(entry.first);
            if(qkey == querykeys.end())
                throw MYRUNTIME_ERROR("--graph-walk: query " + entry.first + " has no key in the Foldseek query database");
            given.emplace_back((unsigned int)qkey->second, std::vector<unsigned int>());
            queryof[(unsigned int)qkey->second] = &entry.first;
            const size_t before = entry.second.Spent() - picks.size();
            for(size_t k = 0; k < picks.size(); k++) {
                const unsigned long long key = (unsigned long long)graph.keyof[picks[k]];
                std::string name = reps->NameOf(key);
                if(name.empty()) throw MYRUNTIME_ERROR("--graph-walk: representative " + std::to_string(key) + " has no name");
                nodeof[name] = picks[k];
                keyof[name] = key;
                picked << entry.first << '\t' << name << '\t' << before + k + 1;
                if(scoredwalk) picked << '\t' << roundno << '\t' << number(drawnkeys[k]) << '\t' << stats.pool_before;
                picked << '\n';
                given.back().second.push_back((unsigned int)key);
                nameof.emplace(key, std::move(name));
            }
            listed += picks.size();
            most = std::max(most, picks.size());
            queries.push_back(entry.first);
        }
        if(given.empty()) break;
        perround.push_back(listed);
        total += listed;
        // the coarse alignment of the round's list (its starts
        CandidateList inorder(given);
        std::stable_sort(inorder.begin(), inorder.end(), [&viewplace](const auto& a, const auto& b) {
            return viewplace.at(a.first) < viewplace.at(b.first); });
        size_t delivered = 0;
        Clock::time_point r1;
        std::exception_ptr coarseerror;
        STARTTFMS.Clear();
        STARTTFMS.Activate();
        PAIRMASK.Clear();
        PAIRMASK.Expect();
        CLOPTASSIGN(C_COARSEREFINE, 1);
        CLOPTASSIGN(DEV_QRS_PER_PORTION, run.qrsperportion);
        HITS.Activate();
        {   JobDispatcher jdisp(run.queries, {run.refdb}, run.memory,
                std::make_shared<const std::unordered_set<std::string>>(queries.begin(), queries.end()), run.launcherhost);
            jdisp.SetCandidateModel(most, meanlength);
            std::thread coarse([&]() {
                try {
                    std::string why;
                    const int scored = RunCoarseAlign(run.coarseopts, most,
                        [&](unsigned int querykey, const std::vector<unsigned long long>& keys,
                            const std::vector<float>& starts, const std::vector<int>& scores) {
                            auto q = queryof.find(querykey);
                            if(q == queryof.end()) return;
                            const std::vector<char> keep = ScreenOf(scores, querykey, keys, *run.queries, *run.table);
                            std::vector<std::pair<std::string, unsigned long long>> references;
                            for(size_t i = 0; i < keys.size(); i++) {
                                if(!keep[i]) continue;
                                const std::string& name = nameof.at(keys[i]);
                                // the start before the pair reaches the mask: a pairset that waits for the query finds
                                // both
                                if(!starts.empty()) STARTTFMS.Add(*q->second, name, starts.data() + i * StartTransforms::NFIELDS);
                                references.emplace_back(name, keys[i]);
                            }
                            delivered += references.size();
                            PAIRMASK.AddQuery(*q->second, references);
                        }, &why, inorder);
                    if(scored != 1) throw MYRUNTIME_ERROR("--graph-walk: the round's coarse alignment: " + why);
                } catch(...) { coarseerror = std::current_exception(); }
                r1 = Clock::now();
                PAIRMASK.Finish();
            });
            try { jdisp.Run(); }
            catch(...) { coarse.join(); throw; }
            coarse.join();
        }
        if(coarseerror) std::rethrow_exception(coarseerror);
        coarsing += std::chrono::duration<double>(r1 - r0).count();
        if(!delivered) { HITS.Take(); continue; }// none delivered: nothing aligned, the next round expands what is left
        rounds.push_back(HITS.Take());
        size_t aligned = 0, belowcut = 0;  // the round's picks with a hit, those at TM_avg < t
        for(const auto& found: rounds.back()) {
            auto walk = walks.find(found.first);
            if(walk == walks.end()) continue;
            std::unordered_set<std::string> hit1;
            for(const CollectedHit& hit: found.second) {
                auto node = nodeof.find(hit.reference);
                if(node == nodeof.end()) continue;
                const double tm = tmavg(hit);
                if(hit1.insert(hit.reference).second) { aligned++; belowcut += tm < run.tm; }
                if(scoredwalk) walk->second.Push(graph, node->second, Floored(tm, run.floor), scoring);
                else walk->second.Push(node->second, Floored(tm, run.floor));
            }
            join(found.first, found.second);
        }
        searching += since(r1);
        const double seeds = std::chrono::duration<double>(r1 - r0).count(), search = since(r1);
        fprintf(stderr, "TMBEAM_ROUND %zu: %zu queries, %zu picks, seeds %.3f s, search %.3f s\n",
            perround.size(), queries.size(), listed, seeds, search);
        fflush(stderr);
        roundsjson += std::string(roundsjson.empty()? "": ", ") + "{\"queries\": " + std::to_string(queries.size()) +
            ", \"picks\": " + std::to_string(listed) + ", \"seeds_seconds\": " + Report::Seconds(seeds) +
            ", \"search_seconds\": " + Report::Seconds(search) + ", \"below_cut\": " + std::to_string(belowcut) +
            ", \"unaligned\": " + std::to_string(listed - std::min(listed, aligned));
        if(scoredwalk) {
            roundsjson += ", \"pool_before\": " + std::to_string(pool.pool_before) + ", \"pool_added\": " +
                std::to_string(pool.pool_added) + ", \"pool_drawn\": " + std::to_string(pool.drawn) +
                ", \"unscored_drawn\": " + std::to_string(pool.unscored) + ", \"drawn_from_unexpanded\": " +
                std::to_string(pool.unexpanded);
            unexpandedtotal += pool.unexpanded; unscoredtotal += pool.unscored;
        }
        roundsjson += "}";
    }
    size_t poolleft = 0;
    for(const auto& walk: walks) poolleft += walk.second.Pooled();
    picked.close();
    run.report->Ledger("tmbeam-rounds ledger");
    HostLedger::Reset();
    const double rounding = since(began);
    walkprofile.End();
    ProfileScope nominationprofile("p2-nomination");
    // the late nomination: the members of every representative a round aligned at TM_avg >= t
    const Clock::time_point n0 = Clock::now();
    std::map<std::string, std::vector<CollectedHit>> late;
    size_t lateperquery = 0;
    for(const auto& found: rounds)
        for(const auto& entry: found)
            for(const CollectedHit& hit: entry.second)
                if(run.tm <= tmavg(hit)) late[entry.first].push_back(hit);
    for(const auto& entry: late) lateperquery = std::max(lateperquery, entry.second.size());
    std::vector<std::tuple<std::string,std::string,unsigned long long>> pairs;
    std::vector<InheritedMember> inherited;
    size_t most = 0;
    bool nominatedok;
    {   HostLedger::Scope nominatingpairs("tmbeam-nominate-pairs");
        nominatedok = Nominate(late, NominateCap(HostMemoryAvailable(), late.size()), run.c, keyof,
            [&clusters](unsigned long long key, std::vector<unsigned int>& into) { return clusters.Members(key, into); },
            [&members](unsigned long long key) { return members.NameOf(key); }, pairs, &most, &why, run.tm,
            std::max<size_t>(1, std::min<size_t>(32, std::thread::hardware_concurrency())), run.sub, &inherited);
    }
    if(!nominatedok) throw MYRUNTIME_ERROR("--graph-walk: " + why);
    std::map<std::string, std::vector<CollectedHit>> nominated;
    // --nominate-level=sub
    std::map<std::string, std::vector<CollectedHit>> inheritedrows;
    size_t latemissing = 0;
    if(!pairs.empty()) {
        auto wanted = std::make_shared<std::unordered_set<std::string>>();
        for(const auto& pair: pairs) wanted->insert(std::get<0>(pair));
        PAIRMASK.Set(pairs);
        STARTTFMS.Clear();
        CLOPTASSIGN(C_COARSEREFINE, 0);
        CLOPTASSIGN(DEV_QRS_PER_PORTION, run.qrsperportion);
        HITS.Activate();
        {   JobDispatcher jdisp(run.queries, {run.refdb + "_seq"}, run.memory, wanted, run.launcherhost);
            // the pairset the two-process nomination derives: from its round 1's list, the late representatives
            jdisp.SetCandidateModel(lateperquery, meanlength);
            jdisp.Run();
        }
        nominated = HITS.Take();
        for(const auto& found: nominated) join(found.first, found.second);
    }
    if(!inherited.empty()) {
        HostLedger::Scope inheriting("tmbeam-inherit");
        latemissing = InheritRows(inherited, nominated, inheritedrows,
            std::max<size_t>(1, std::min<size_t>(32, std::thread::hardware_concurrency())));
        for(const auto& found: inheritedrows) {
            std::unordered_map<std::string, const CollectedHit*>& best = joined[found.first];
            for(const CollectedHit& hit: found.second) best.emplace(hit.reference, &hit);
        }
    }
    if(run.sub && run.sub->on) {
        fprintf(stderr, "SUB_LEVEL first pass %zu aligned %zu inherited %zu without a row; late %zu aligned %zu "
            "inherited %zu without a row\n", run.firstaligned, run.firstinherited, run.firstmissing, pairs.size(),
            inherited.size(), latemissing);
        fflush(stderr);
        run.report->Set("sub_level", "{\"first_aligned\": " + std::to_string(run.firstaligned) +
            ", \"first_inherited\": " + std::to_string(run.firstinherited) + ", \"first_missing\": " +
            std::to_string(run.firstmissing) + ", \"late_aligned\": " + std::to_string(pairs.size()) +
            ", \"late_inherited\": " + std::to_string(inherited.size()) + ", \"late_missing\": " +
            std::to_string(latemissing) + "}");
    }
    const double nominating = since(n0);
    nominationprofile.End();
    LogFbrClocks("nominate");
    run.report->Ledger("tmbeam-nominate ledger");
    HostLedger::Reset();
    // --alignments-table (the alignment task), the member pass: an inherited member's row (InheritRows) carries its
    // sub-representative's TM-scores and alignment, which describe another pair.
    std::deque<CollectedHit> realignedrows;  // the rows after the pass; the joined entries point here
    if(run.alignments) {
        const Clock::time_point a0 = Clock::now();
        std::vector<std::tuple<std::string,std::string,unsigned long long>> realign;
        std::set<std::pair<std::string,std::string>> listed;
        std::unordered_map<std::string, size_t> perquery;
        for(const std::vector<InheritedMember>* list: {run.firstinheritedlist, (const std::vector<InheritedMember>*)&inherited}) {
            if(!list) continue;
            for(const InheritedMember& member: *list) {
                auto query = joined.find(member.query);
                if(query == joined.end()) continue;
                auto row = query->second.find(member.member);
                if(row == query->second.end() || !row->second->inherited) continue;
                if(!listed.emplace(member.query, member.member).second) continue;
                realign.emplace_back(member.query, member.member, member.key);
                perquery[member.query]++;
            }
        }
        std::map<std::string, std::vector<CollectedHit>> own;
        if(!realign.empty()) {
            auto wanted = std::make_shared<std::unordered_set<std::string>>();
            size_t most = 0;
            for(const auto& query: perquery) { wanted->insert(query.first); most = std::max(most, query.second); }
            PAIRMASK.Set(realign);
            STARTTFMS.Clear();
            CLOPTASSIGN(C_COARSEREFINE, 0);
            CLOPTASSIGN(DEV_QRS_PER_PORTION, run.qrsperportion);
            HITS.Activate();
            {   JobDispatcher jdisp(run.queries, {run.refdb + "_seq"}, run.memory, wanted, run.launcherhost);
                jdisp.SetCandidateModel(most, meanlength);
                jdisp.Run();
            }
            own = HITS.Take();
        }
        size_t without = 0;
        double tmdiff = 0.0, tmdiffmax = 0.0;
        for(const auto& pair: realign) {
            const std::string& query = std::get<0>(pair);
            const std::string& member = std::get<1>(pair);
            const CollectedHit* found = nullptr;
            auto hits = own.find(query);
            if(hits != own.end())
                for(const CollectedHit& hit: hits->second)
                    if(hit.reference == member && (!found || found->score < hit.score)) found = &hit;
            const CollectedHit*& entry = joined[query][member];
            realignedrows.push_back(found? *found: *entry);
            if(found) {
                const double d = std::fabs(tmavg(*found) - tmavg(*entry));
                tmdiff += d; tmdiffmax = std::max(tmdiffmax, d);
            } else {
                realignedrows.back().alignment.clear();
                without++;
            }
            entry = &realignedrows.back();
        }
        const size_t realigned = realign.size() - without;
        const double aligning = since(a0);
        fprintf(stderr, "ALIGNMENTS inherited rows %zu, aligned for their own alignment %zu, without one %zu; "
            "|TM_avg own - inherited| mean %.4f max %.4f; %.3f s\n", realign.size(), realigned, without,
            realigned? tmdiff / realigned: 0.0, tmdiffmax, aligning);
        fflush(stderr);
        run.report->Set("alignments", "{\"inherited_rows\": " + std::to_string(realign.size()) + ", \"realigned\": " +
            std::to_string(realigned) + ", \"without\": " + std::to_string(without) + ", \"own_tm_diff_mean\": " +
            PyRepr(realigned? tmdiff / realigned: 0.0) + ", \"own_tm_diff_max\": " + PyRepr(tmdiffmax) +
            ", \"seconds\": " + Report::Seconds(aligning) + "}");
        LogFbrClocks("alignments");
        run.report->Ledger("alignments ledger");
        HostLedger::Reset();
    }
    // the output: each query's joined hits, under the name that orders it (the queries' rows laid out over the host's
    // threads; the table orders its queries by that name when it is written)
    const Clock::time_point o0 = Clock::now();
    size_t rows = 0;
    std::vector<std::pair<const std::pair<const std::string, std::string>*, std::vector<const CollectedHit*>>> outputs;
    for(const auto& query: names) {
        std::vector<const CollectedHit*> entries;
        for(const auto& entry: joined[query.first]) entries.push_back(entry.second);
        rows += entries.size();
        outputs.emplace_back(&query, std::move(entries));
    }
    ForEachIndex(outputs.size(), [&](size_t q) {
        const std::string& name = outputs[q].first->second;
        const std::string& query = outputs[q].first->first;
        run.hits->Add(name, query, std::move(outputs[q].second), run.c);
    });
    const double writing = since(o0);
    std::sort(perround.begin(), perround.end());
    const size_t largest = perround.empty()? (size_t)0: perround.back();
    fprintf(stderr, "TMBEAM: %zu rounds, %zu picks (largest round %zu), %zu keyless, %zu nominated pairs, %zu rows\n",
        perround.size(), total, largest, keyless, pairs.size(), rows);
    fprintf(stderr, "TMBEAM_PHASES first-pass %.3f s, rounds %.3f s (seeds %.3f s, search %.3f s), nomination %.3f s, "
        "output %.3f s\n", firstpass, rounding, coarsing, searching, nominating, writing);
    if(scoredwalk)
        fprintf(stderr, "TMBEAM_POOL graph: %zu picks drawn from unexpanded nodes' neighbours, %zu unscored, %zu left\n",
            unexpandedtotal, unscoredtotal, poolleft);
    fflush(stderr);
    run.report->Set("walk", "{\"rounds\": [" + roundsjson + "], \"picks\": " + std::to_string(total) +
        ", \"largest_round\": " + std::to_string(largest) + ", \"keyless\": " + std::to_string(keyless) +
        ", \"nominated_pairs\": " + std::to_string(pairs.size()) + ", \"rows\": " + std::to_string(rows) +
        ", \"phase_seconds\": {\"first_pass\": " + Report::Seconds(firstpass) + ", \"rounds\": " +
        Report::Seconds(rounding) + ", \"seeds\": " + Report::Seconds(coarsing) + ", \"search\": " +
        Report::Seconds(searching) + ", \"nomination\": " + Report::Seconds(nominating) + ", \"output\": " +
        Report::Seconds(writing) + "}, \"scored\": " + (scoredwalk? "\"graph\", \"pool_left\": " + std::to_string(poolleft):
        std::string("null")) +
        streamjson + "}");
}

// --entrance-union
static CandidateList Union(const CandidateList& scanned, const CandidateList& segments, size_t keep,
                           const QueryView& view, size_t* added, const WalkGraph* graph = nullptr, size_t depth = 0)
{
    std::unordered_map<unsigned int, const std::vector<unsigned int>*> scanof;
    std::unordered_map<unsigned int, std::vector<unsigned int>> segmentsof;
    for(const auto& entry: scanned) scanof.emplace(entry.first, &entry.second);
    for(const auto& entry: segments) {
        std::vector<unsigned int>& targets = segmentsof[entry.first];
        targets.insert(targets.end(), entry.second.begin(), entry.second.end());
    }
    std::vector<std::pair<size_t, unsigned int>> order;// (the query's position in the view, its key)
    auto place = [&](unsigned int key) {
        const QueryEntry* entry = view.Find(key);
        if(!entry) throw MYRUNTIME_ERROR("--entrance-union: query " + std::to_string(key) + " is not among the queries");
        order.emplace_back((size_t)(entry - view.Entries().data()), key);
    };
    for(const auto& entry: scanof) place(entry.first);
    for(const auto& entry: segmentsof) if(!scanof.count(entry.first)) place(entry.first);
    std::sort(order.begin(), order.end());
    CandidateList joined;
    joined.reserve(order.size());
    *added = 0;
    for(const auto& query: order) {
        joined.emplace_back(query.second, std::vector<unsigned int>());
        std::vector<unsigned int>& targets = joined.back().second;
        std::unordered_set<unsigned int> have;
        auto s = scanof.find(query.second);
        if(graph) {
            std::unordered_set<int> covered;// taken nodes and their neighbours
            auto take = [&](const std::vector<unsigned int>& list, size_t want, size_t* count) {
                size_t taken = 0;
                for(size_t n = 0; n < depth && n < list.size() && taken < want; n++) {
                    const unsigned int t = list[n];
                    if(have.count(t)) continue;
                    const int node = graph->Node(t);
                    if(node >= 0 && covered.count(node)) continue;
                    have.insert(t); targets.push_back(t); taken++;
                    if(count) (*count)++;
                    if(node < 0) continue;
                    covered.insert(node);
                    for(int64_t e = graph->ptr[(size_t)node]; e < graph->ptr[(size_t)node + 1]; e++) covered.insert(graph->dst[(size_t)e]);
                }
            };
            if(s != scanof.end()) take(*s->second, keep, nullptr);
            auto e = segmentsof.find(query.second);
            if(e != segmentsof.end()) take(e->second, keep, added);
            continue;
        }
        if(s != scanof.end())
            for(size_t n = 0; n < keep && n < s->second->size(); n++) {
                have.insert((*s->second)[n]);
                targets.push_back((*s->second)[n]);
            }
        auto e = segmentsof.find(query.second);
        if(e != segmentsof.end())
            for(unsigned int t: e->second)
                if(have.insert(t).second) { targets.push_back(t); (*added)++; }
    }
    return joined;
}

static const char* version = "1.0.1";

// What the command line sets: the options' values (the table in Parse) and what follows from them, kept by a session
// for its calls
struct Settings {
    std::string qrydb, refdb, outdir;
    // the list's length per query (the search's; the build's is each call's longest list)
    std::string listsize;
    // Foldseek in this process: its options, the coarse alignment's parameters
    std::string foldseekargs;
    // cluster nomination in this process
    std::string nominatestretch, nominatetm;
    // --entrance-union=<keep>: each query's first <keep> rows of the letter scan's list joined with the segment
    // search's list (sgseek_entrance)
    std::string entranceunion;
    // --entrance-spread=<depth>: the union taken over each list's first depth rows, no target a graph neighbour of one
    // taken
    std::string entrancespreadopt;
    // --entrance-source=<letter-scan|segment-search>: the entrance from that list alone; absent, the two joined
    std::string entrancesource;
    std::string lettercandidatesmode, entrancerecord;
    // --hits-table=<path> (with --graph-walk): the benchmark's hits table, every query's final hits
    // (libgenp/gproc/HitsTable.h), written once at the end
    std::string hitstable;
    // --alignments-table=<path> (with --hits-table), the alignment task
    std::string alignmentstable;
    // --correspondence-table=<path> (with --hits-table, not with --alignments-table): each row's alignment as the
    // hits table holds it (an inherited member's its sub-representative's) written in the table's order; the rows,
    // their keys and the nomination as without it
    std::string correspondencetable;
    // --rank-region-tm=2 (with --hits-table): each hits-table row keyed by its region TM (HitsTable::RegionTM), the
    // search's own decisions keeping the rank key
    std::string rankregiontm;
    // --rank-graded=<dir> (with --rank-region-tm=2): each query's keys graded through the index's edges (HitsTable::Grade)
    std::string rankgraded;
    // --graph-walk=<graph dir>:<budget>:<width>: the graph walk after the nomination's two rounds (RunGraphWalk)
    std::string graphwalk;
    // --graph-walk-scored=graph: each round of the walk aligns the best of its pool by the edge's kind and the parent's
    // TM_avg
    std::string graphwalkscored;
    // --graph-walk-stream=<0|1>: 1, each query's next round of the walk picked as soon as its last round's hits are in,
    // no round waiting for every query's (WalkStream.h; RunGraphWalk); 0, today's rounds
    std::string graphwalkstream;
    // --graph-walk-floor=<t>: a representative aligned below TM_avg t enters the walk at 0
    std::string graphwalkfloor;
    // --nominate-level=sub:<sub-names.tsv>
    std::string nominatelevel;
    // our own scan as the candidate list (prefilter/LetterScan.cpp): the index's packed letters (clu/reps/), the map
    // from their rows to --rfs keys (the index's search cache, index_caches.py)
    std::string repletters, repletterkeys;
    // --letter-scan-tracks: the letter scan's tracks and weights (ParseTracks)
    std::string letterscantracks = "3di:1,contact5d:1";
    // --letter-scan-query-letters: precomputed query letters for learned tracks
    std::string letterscanqueryletters;
    // --keep-arena: the build's device arena kept from one sgseek_align call to the next (Session::KeptReserve)
    std::string keeparena;
    // --launch-per-query: each device launch one query's fields (CuBatch's cuts), with queries packed into a pairset
    std::string launchperquery;
    // --segment-index=<dir>, --segment-keys=<npy>, --segment-weights=<dir>, --segment-top=<k>,
    // --segment-record=<prefix>, --segment-query-vectors=<dir>
    std::string segmentindex, segmentkeys, segmentweights, segmenttop, segmentrecord, segmentqueryvectors;
    // --coarse-screen=<t>: the search's coarse-aligned pairs below t (score over sqrt(Lq Lt)) held back from refinement
    std::string coarsescreen;
    // --device-spare=<MB>: device memory the search's arena leaves for the sequence bypass's calls on another thread
    std::string devicespare;
    std::string bypassgate;
    // --convergence=<n>: the refinement's final convergence tests
    std::string convergence, softrefinement, softstarts;
    std::string nhits, devmaxnqrs, devmaxqres, help;
    // derived
    size_t fstopn = 0;
    bool nomination = false;
    double nominatec = 0.0, nominatet = -1.0;
    size_t entrancekeep = 0;// --entrance-union's <keep>
    size_t entrancespread = 0;// --entrance-spread's <depth> (0: the plain union)
    bool letterscanonly = false, segmentsearchonly = false;// --entrance-source
    bool scored = false;// --graph-walk-scored=graph (false: today's walk)
    bool walkstream = false;// --graph-walk-stream=1
    double walkfloor = 0.0;// --graph-walk-floor
    size_t segmenttopn = 500;// --segment-top
    double coarsescreent = -std::numeric_limits<double>::infinity();// --coarse-screen
    size_t devicesparebytes = 0;// --device-spare, bytes
    SubLevel sub;// --nominate-level=sub (off: every member aligned)
    int qrsperportion = 0, qresperportion = 4000;
    int convergencetests = 1;// --convergence
    int softiterations = 0, softstartn = 3;// --soft-refinement, --soft-starts
};

// The options into settings: their values, then what a session requires. 1 to stop with success (-h, or no option), 0
// to go on, -1 on an error (printed).
static int Parse(int argc, char* argv[], Settings& s)
{
    std::string& qrydb = s.qrydb; std::string& refdb = s.refdb; std::string& outdir = s.outdir;
    std::string& listsize = s.listsize;
    std::string& foldseekargs = s.foldseekargs;
    std::string& nominatestretch = s.nominatestretch; std::string& nominatetm = s.nominatetm;
    std::string& entranceunion = s.entranceunion; std::string& entrancespreadopt = s.entrancespreadopt;
    std::string& entrancesource = s.entrancesource;
    std::string& hitstable = s.hitstable; std::string& graphwalk = s.graphwalk;
    std::string& alignmentstable = s.alignmentstable;
    std::string& correspondencetable = s.correspondencetable;
    std::string& rankregiontm = s.rankregiontm;
    std::string& rankgraded = s.rankgraded;
    std::string& graphwalkscored = s.graphwalkscored;
    std::string& graphwalkstream = s.graphwalkstream; std::string& graphwalkfloor = s.graphwalkfloor;
    std::string& nominatelevel = s.nominatelevel;
    std::string& repletters = s.repletters; std::string& repletterkeys = s.repletterkeys;
    std::string& letterscantracks = s.letterscantracks; std::string& letterscanqueryletters = s.letterscanqueryletters;
    std::string& lettercandidatesmode = s.lettercandidatesmode; std::string& entrancerecord = s.entrancerecord;
    std::string& keeparena = s.keeparena;
    std::string& launchperquery = s.launchperquery;
    std::string& segmentindex = s.segmentindex; std::string& segmentkeys = s.segmentkeys;
    std::string& segmentweights = s.segmentweights; std::string& segmenttop = s.segmenttop;
    std::string& segmentrecord = s.segmentrecord; std::string& segmentqueryvectors = s.segmentqueryvectors;
    std::string& coarsescreen = s.coarsescreen;
    std::string& devicespare = s.devicespare;
    std::string& convergence = s.convergence;
    std::string& softrefinement = s.softrefinement;
    std::string& softstarts = s.softstarts;
    std::string& nhits = s.nhits; std::string& devmaxnqrs = s.devmaxnqrs; std::string& devmaxqres = s.devmaxqres;
    std::string& help = s.help;

    const std::vector<Option> options = {
        {"qrs", nullptr, &qrydb, "the query database, a Foldseek database"},
        {"rfs", nullptr, &refdb, "the reference database; with --nominate-tm the representatives' (_clu, _seq beside)"},
        {"o", nullptr, &outdir, "directory of the search's output; the graph walk's picks go one up"},
        {"foldseek-args", nullptr, &foldseekargs, "Foldseek's search options, the coarse alignment's parameters; required"},
        {"list-size", nullptr, &listsize, "the list's rows aligned per query"},
        {"rep-letters", nullptr, &repletters, "the letter scan over the representatives' letters (the index's clu/reps/: its matrices, and <track>_tok.npy, or else each row's letters by key from the coarse tracks)"},
        {"rep-letter-keys", nullptr, &repletterkeys, "the letters' rows' keys in --rfs (the index's keys-<db>.npy, index_caches.py)"},
        {"letter-scan-tracks", nullptr, &letterscantracks, "the letter scan's tracks and weights (3di:1,contact5d:1 by default)"},
        {"letter-scan-query-letters", nullptr, &letterscanqueryletters, "the queries' learned letters (keys.npy, <alphabet>_tok.npy, <alphabet>_len.npy) for the learned tracks (learned_a, learned_b, ...)"},
        {"entrance-union", nullptr, &entranceunion, "<n>: each query's first n rows joined with the segment search's"},
        {"entrance-spread", nullptr, &entrancespreadopt, "<depth>: each list read to depth rows, a target taken only if no graph neighbour of one already taken (with --graph-walk)"},
        {"entrance-source", nullptr, &entrancesource, "letter-scan: the entrance is the letter scan's first --entrance-union rows alone, no segment search's list; segment-search: the segment search's list alone, no letter scan (--entrance-union=0); absent: the two joined"},
        {"letter-candidates", nullptr, &lettercandidatesmode, "1: score only the token rows supplied by sgseek_letter_candidates"},
        {"entrance-record", nullptr, &entrancerecord, "record both source lists (query key, target key, route) at this path"},
        {"coarse-device", "gpu", nullptr, "where the coarse alignment runs"},
        {"coarse-refine", "", nullptr, "the refinement starts from the coarse alignment's superposition: always"},
        {"nominate-tm", nullptr, &nominatetm, "nominate the members of every representative at TM_avg >= t, t in (0, 1]"},
        {"nominate-union", "1", nullptr, "the nomination's two rounds joined"},
        {"rank-key-c", nullptr, &nominatestretch, "the rank key's c: TM_avg - c * columns / reference length"},
        {"graph-walk", nullptr, &graphwalk, "<graph dir>:<budget>:<width>: the graph walk after the nomination's rounds"},
        {"graph-walk-stream", nullptr, &graphwalkstream, "<0|1>: 1, each query's next walk round picked as soon as its last round's hits are in, no round waiting for every query's; 0 (default), the rounds together"},
        {"graph-walk-scored", nullptr, &graphwalkscored, "graph: each walk round aligns as many as its expansions would, the best of a pool (the unseen neighbours of every aligned representative) by the edge's kind and the parent's TM_avg; absent: the expanded nodes' neighbours"},
        {"graph-walk-floor", nullptr, &graphwalkfloor, "t in [0, 1]: a representative aligned below TM_avg t enters the walk at 0, its neighbours pooled only when the walk expands it; 0 (default), every aligned representative at its TM_avg"},
        {"hits-table", nullptr, &hitstable, "the search's hits table (with --graph-walk)"},
        {"rank-graded", nullptr, &rankgraded, "<dir> (with --rank-region-tm=2): each row's key lifted toward min(key of another row, the index edge's TM_avg) over the rows joined to it by a verified index edge, by the share of the reference its region covers (the index's clu/graded, algorithms.sgseek.index.graded_edges)"},
        {"rank-region-tm", nullptr, &rankregiontm, "<0|2>: 2, each hits-table row keyed by its region TM, TM_avg with the reference half re-normalised by the contact shell of the matched residues (ProductionRegion, on the device), the search's own decisions keeping the rank key; 0 (default), the rank key"},
        {"correspondence-table", nullptr, &correspondencetable, "with --hits-table: each row's alignment (query, target, score, qstart, tstart, CIGAR; an inherited member's that of its sub-representative) written here in the table's order; rows, keys and nomination unchanged"},
        {"alignments-table", nullptr, &alignmentstable, "the alignment task (with --hits-table): every row its own alignment (inherited members aligned for theirs), keyed and ranked by its query-normalised TM-score; each row's alignment (query, target, score, qstart, tstart, CIGAR) written here in the table's order"},
        {"nominate-level", nullptr, &nominatelevel, "sub:<sub-names.tsv>: a nominated cluster's representative and sub-representatives (the index's second level, scripts/sub_cluster.py: sub-representative and member names a line) aligned, every other member taking its sub-representative's row under its own name; absent: every member aligned"},
        {"segment-index", nullptr, &segmentindex, "the segment search in this process: the segment index's directory (emb.npy, owner.npy), in place of sgseek_entrance's list"},
        {"segment-keys", nullptr, &segmentkeys, "--segment-index: its representatives' keys in --rfs (the index's keys .npy)"},
        {"segment-weights", nullptr, &segmentweights, "--segment-index: Progres's weights as segment_index.export_native writes them"},
        {"segment-top", nullptr, &segmenttop, "--segment-index: the representatives listed per query (500 by default)"},
        {"segment-query-vectors", nullptr, &segmentqueryvectors, "--segment-index with its vector head: the queries' vectors given (<dir>/keys.npy, <dir>/vectors.npy; the encoder's pass that lettered them) in place of embedding them"},
        {"segment-record", nullptr, &segmentrecord, "--segment-index: <prefix>-keys.npy and <prefix>-emb.npy, the queries' keys and embeddings"},
        {"coarse-screen", nullptr, &coarsescreen, "<t>: the search's coarse-aligned pairs go on to the refinement only at a coarse score over sqrt(Lq Lt) of at least t, each query keeping its best; absent: every pair"},
        {"device-spare", nullptr, &devicespare, "<MB>: device memory the arena leaves free beside the coarse alignment's reserve, for the sequence bypass's calls (sgseek_aa_prefilter, sgseek_seq_align with this budget) on another thread while the search runs or before it; the arena sized from the memory free at the session's open; 0 by default (sized from the memory free when the search reserves it)"},
        {"sequence-bypass-gate", nullptr, &s.bypassgate, "search-exit (default): current segment-search gate; entrance: open after segment entrance and fixed arena reservation, before the first alignment; letter-scan gating unchanged"},
        {"launch-per-query", "", &launchperquery, "each device launch holds one query's pairs, cut as that query's alone would be, so a pinned --dev-queries-per-portion reads a reference portion once for its queries without changing any pair's row"},
        {"keep-arena", "", &keeparena, "the build's calls (sgseek_align): the device arena kept from one call to the next while the next call's coarse alignment fits beside it, instead of allocated and freed by every call"},
        {"replicas", "1", nullptr, "one launcher"},
        {"s", "0", nullptr, "the TM-score threshold of the hits kept"},
        {"sort", "0", nullptr, "hits ordered by the greater of the two TM-scores"},
        {"nhits", nullptr, &nhits, "a number; no effect"},
        {"nalns", "1", nullptr, "no effect"},
        {"outfmt", "1", nullptr, "no effect: the output is the hits table or the rows"},
        {"pre-similarity", "0", nullptr, "no pair pre-screened by sequence similarity"},
        {"pre-score", "0", nullptr, "no pair pre-screened by a provisional TM-score"},
        {"refinement", "0", nullptr, "the refinement's detail level"},
        {"convergence", nullptr, &convergence, "the refinement's final convergence tests, [1, 30]; 1 by default"},
        {"soft-refinement", nullptr, &softrefinement, "the refinement as the soft search: these fixed iterations of the "
            "TM objective's weighted superposition from --soft-starts starts, [0, 30]; 0 (default) the fragment grids"},
        {"soft-starts", nullptr, &softstarts, "the soft search's starts: the whole alignment, then halves, then quarters, "
            "[1, 7]; 3 by default"},
        {"speed", "9", nullptr, "the speed setting"},
        {"dev-queries-per-portion", nullptr, &devmaxnqrs, "queries per pairset: auto (default) derives it from the device's memory and the list; a number pins it"},
        {"dev-queries-total-length-per-portion", nullptr, &devmaxqres, "a portion's total query length, [100, 50000]; 4000 by default"},
        {"dev-min-length", "3", nullptr, "the shortest reference"},
        {"no-file-sort", "", nullptr, "no effect: queries are read in their view's order"},
        {"io-unpinned", "", nullptr, "no effect"},
        {"v", "1", nullptr, "verbose, level 1: always"},
        {"h", "", &help, "this text"},
    };

    SetProgramName( argv[0] );
    SetVerboseMode( 1 );

    if( argc <= 1 ) {
        fprintf( stdout, "%s", Usage(argv[0], version, options).c_str());
        return 1;
    }
    if(!ParseOptions(argc, argv, options))
        return -1;
    if(!help.empty()) {
        fprintf( stdout, "%s", Usage(argv[0], version, options).c_str());
        return 1;
    }

    // the values first, then what a run requires: --foldseek-args the first of it (tests/test_sgseek_options.py stops
    // a call there)
    double v = 0;
    if(!nhits.empty() && !Number(nhits, "--nhits", &v, true)) return -1;
    // auto: derived from the device and the candidate list (DEV_QRS_PER_PORTION's default, 0); a number pins the
    // pairset's size, for runs compared pair by pair
    if(!devmaxnqrs.empty() && devmaxnqrs != "auto") {
        if(!Number(devmaxnqrs, "--dev-queries-per-portion", &v, true)) return -1;
        if(v < 1) {
            error("Option --dev-queries-per-portion takes auto or a positive number.");
            return -1;
        }
        s.qrsperportion = (int)v;
    }
    if(!convergence.empty()) {
        if(!Number(convergence, "--convergence", &v, true)) return -1;
        if(v < 1 || 30 < v) { error("Invalid command-line option --convergence"); return -1; }
        s.convergencetests = (int)v;
    }
    if(!softrefinement.empty()) {
        if(!Number(softrefinement, "--soft-refinement", &v, true)) return -1;
        if(v < 0 || 30 < v) { error("Invalid command-line option --soft-refinement"); return -1; }
        s.softiterations = (int)v;
    }
    if(!softstarts.empty()) {
        if(!Number(softstarts, "--soft-starts", &v, true)) return -1;
        if(v < 1 || 7 < v) { error("Invalid command-line option --soft-starts"); return -1; }
        s.softstartn = (int)v;
    }
    if(!devmaxqres.empty()) {
        if(!Number(devmaxqres, "--dev-queries-total-length-per-portion", &v, true)) return -1;
        if(v < 100 || 50000 < v) { error("Invalid command-line option --dev-queries-total-length-per-portion"); return -1; }
        s.qresperportion = (int)v;
    }
    if(!entranceunion.empty()) {
        if(!Number(entranceunion, "--entrance-union", &v, true)) return -1;
        s.entrancekeep = (size_t)v;
    }
    if(!entrancespreadopt.empty()) {
        if(!Number(entrancespreadopt, "--entrance-spread", &v, true)) return -1;
        if(graphwalk.empty() || entranceunion.empty()) { error("--entrance-spread needs --graph-walk and --entrance-union."); return -1; }
        s.entrancespread = (size_t)v;
    }
    if(!s.lettercandidatesmode.empty() && s.lettercandidatesmode != "1") {
        error("--letter-candidates takes 1."); return -1;
    }
    if(!entrancesource.empty()) {
        s.letterscanonly = entrancesource == "letter-scan";
        s.segmentsearchonly = entrancesource == "segment-search";
        if(!s.letterscanonly && !s.segmentsearchonly) {
            error("Option --entrance-source takes letter-scan or segment-search."); return -1;
        }
        if(entranceunion.empty() || !entrancespreadopt.empty()) {
            error("--entrance-source is the search's entrance from one list: --entrance-union=<n>, no --entrance-spread.");
            return -1;
        }
        if(s.letterscanonly && !segmentindex.empty()) {
            error("--entrance-source=letter-scan runs no segment search: no --segment-index."); return -1;
        }
        if(s.segmentsearchonly && (s.entrancekeep || !s.lettercandidatesmode.empty())) {
            error("--entrance-source=segment-search runs no letter scan: --entrance-union=0, no --letter-candidates.");
            return -1;
        }
    }
    if(!s.bypassgate.empty() && s.bypassgate != "entrance" && s.bypassgate != "search-exit") {
        error("--sequence-bypass-gate takes entrance or search-exit."); return -1;
    }
    if(!graphwalkscored.empty()) {
        if(graphwalkscored != "graph") {
            error("Option --graph-walk-scored takes graph.");
            return -1;
        }
        s.scored = true;
        if(graphwalk.empty()) {
            error("--graph-walk-scored is the graph walk's: --graph-walk.");
            return -1;
        }
    }
    if(!graphwalkstream.empty()) {
        if(graphwalkstream != "0" && graphwalkstream != "1") {
            error("Option --graph-walk-stream takes 0 or 1.");
            return -1;
        }
        s.walkstream = graphwalkstream == "1";
        if(s.walkstream && graphwalk.empty()) {
            error("--graph-walk-stream=1 streams the graph walk's rounds: --graph-walk.");
            return -1;
        }
    }
    if(!graphwalkfloor.empty()) {
        char* end = nullptr;
        s.walkfloor = strtod(graphwalkfloor.c_str(), &end);
        if(!end || *end || s.walkfloor < 0.0 || s.walkfloor > 1.0) { error("Option --graph-walk-floor takes t in [0, 1]."); return -1; }
        if(graphwalk.empty()) { error("--graph-walk-floor is the graph walk's: --graph-walk."); return -1; }
    }
    if(!nominatelevel.empty()) {
        // sub:<path>, the file's lines <sub-representative name>\t<member name>
        if(nominatelevel.compare(0, 4, "sub:") != 0 || nominatelevel.size() == 4) {
            error("Option --nominate-level takes sub:<sub-names.tsv>.");
            return -1;
        }
        if(graphwalk.empty()) {
            error("--nominate-level is the search's nomination's: --graph-walk.");
            return -1;
        }
        const std::string path = nominatelevel.substr(4);
        std::ifstream file(path);
        if(!file) {
            error(("--nominate-level: cannot read " + path).c_str());
            return -1;
        }
        std::string line;
        size_t n = 0;
        while(std::getline(file, line)) {
            n++;
            if(!line.empty() && line.back() == '\r') line.pop_back();
            if(line.empty()) continue;
            const size_t tab = line.find('\t');
            if(tab == std::string::npos || tab == 0 || tab + 1 == line.size() || line.find('\t', tab + 1) != std::string::npos) {
                error(("--nominate-level: " + path + " line " + std::to_string(n) + ": <sub-representative>\\t<member>").c_str());
                return -1;
            }
            s.sub.of[line.substr(tab + 1)] = line.substr(0, tab);
        }
        s.sub.on = true;
    }
    // queries and references are Foldseek databases, one each, named by their sequence-store prefix
    if(qrydb.empty() || refdb.empty() || qrydb.find(',') != std::string::npos || refdb.find(',') != std::string::npos) {
        error("--qrs and --rfs take one Foldseek database each.");
        return -1;
    }
    // Foldseek runs in this process on every configured line
    if(foldseekargs.empty()) {
        error("Option --foldseek-args is required (Foldseek's search options for the coarse alignment).");
        return -1;
    }
    s.fstopn = (size_t)atol(listsize.c_str());
    if(!nominatetm.empty()) {
        char* end = nullptr;
        s.nominatet = strtod(nominatetm.c_str(), &end);
        if(*end || !(0.0 < s.nominatet && s.nominatet <= 1.0)) {
            error("--nominate-tm takes a TM-score in (0, 1].");
            return -1;
        }
        s.nomination = true;
    }
    if(s.nomination) {
        char* end = nullptr;
        s.nominatec = strtod(nominatestretch.c_str(), &end);
        if(nominatestretch.empty() || *end) {
            error("--nominate-tm needs --rank-key-c=<c> (the representatives' database, <rfs>_clu and <rfs>_seq "
                "beside it, as --rfs).");
            return -1;
        }
    }
    if(!alignmentstable.empty() && hitstable.empty()) {
        error("--alignments-table is the hits table's alignments: --hits-table.");
        return -1;
    }
    if(!rankregiontm.empty() && ((rankregiontm != "0" && rankregiontm != "2") || hitstable.empty() ||
                                 !alignmentstable.empty())) {
        error("--rank-region-tm takes 0 or 2, with --hits-table, not --alignments-table.");
        return -1;
    }
    if(!rankgraded.empty() && rankregiontm != "2") {
        error("--rank-graded grades region-TM keys: --rank-region-tm=2.");
        return -1;
    }
    if(!correspondencetable.empty() && (hitstable.empty() || !alignmentstable.empty())) {
        error("--correspondence-table is the hits table's alignments without the alignment task: --hits-table, "
            "not --alignments-table.");
        return -1;
    }
    if(!hitstable.empty() && (graphwalk.empty() || s.nominatet < 0.0)) {
        error("--hits-table is the graph walk's table: --graph-walk after the nomination's two rounds (--nominate-tm).");
        return -1;
    }
    if(s.nomination != !hitstable.empty() || (!hitstable.empty() && entranceunion.empty())) {
        error("A session is the search's (--hits-table, --nominate-tm and --entrance-union=<n>) or the index build's "
            "alignment (none of them).");
        return -1;
    }
    if(!segmentindex.empty()) {
        // an index with its own vector head reads no weights
        const bool head = SegmentIndexHasHead(segmentindex);
        if(segmentkeys.empty() || (segmentweights.empty() && !head) || hitstable.empty() || entranceunion.empty()) {
            error("--segment-index needs --segment-keys, --segment-weights (unless it carries its vector head) and the "
                  "search's --hits-table and --entrance-union.");
            return -1;
        }
        if(head && !segmentweights.empty()) {
            error("--segment-index carries its vector head: no --segment-weights.");
            return -1;
        }
        if(!head && !segmentqueryvectors.empty()) {
            error("--segment-query-vectors are the vector head's: --segment-index carries none.");
            return -1;
        }
        if(!segmenttop.empty()) {
            if(!Number(segmenttop, "--segment-top", &v, true)) return -1;
            if(v < 1) { error("--segment-top takes a positive number."); return -1; }
            s.segmenttopn = (size_t)v;
        }
    } else if(!segmentkeys.empty() || !segmentweights.empty() || !segmenttop.empty() || !segmentrecord.empty() ||
              !segmentqueryvectors.empty()) {
        error("--segment-keys, --segment-weights, --segment-top, --segment-record and --segment-query-vectors are "
              "--segment-index's.");
        return -1;
    }
    if(!coarsescreen.empty()) {
        if(hitstable.empty()) { error("--coarse-screen is the search's (--hits-table)."); return -1; }
        if(!Number(coarsescreen, "--coarse-screen", &v)) return -1;
        s.coarsescreent = v;
    }
    if(!devicespare.empty()) {
        if(!Number(devicespare, "--device-spare", &v, true)) return -1;
        s.devicesparebytes = (size_t)v << 20;
    }
    if(!keeparena.empty() && !hitstable.empty()) {
        error("--keep-arena is the build's (sgseek_align), not the search's (--hits-table).");
        return -1;
    }
    if(!hitstable.empty()) {
        if(outdir.empty()) {
            error("Output directory is not specified.");
            return -1;
        }
        if(repletters.empty() || repletterkeys.empty()) {
            error("The search's list is the letter scan's: --rep-letters and --rep-letter-keys.");
            return -1;
        }
    }
    if(!outdir.empty() && !directory_exists(outdir.c_str()) && mymkdir(outdir.c_str()) < 0) {
        error(("Failed to create directory: " + outdir).c_str());
        return -1;
    }
    print_dtime(1);
    return 0;
}

// The directory Foldseek's parse is given for its search's files: the target database's own, which exists; nothing is
// written there
static std::string ParseDirectory(const std::string& prefix)
{
    const size_t slash = prefix.rfind('/');
    return slash == std::string::npos? std::string("."): slash == 0? std::string("/"): prefix.substr(0, slash);
}

// A row of the build's pairs: query and reference keys, the two TM-scores at four decimals
struct PairRow { long long q, t; double tmq, tmr; };

class Session;
// A word index (sgseek_words_open, libmycu/cuwords) and the session it was opened on (null: none, or closed since):
// the add chunk and rank part it plans with, which the session leaves room for beside a kept arena
struct WordsHandle {
    Session* session = nullptr;
    std::unique_ptr<DeviceWords> index;
    long long chunk = 1LL << 26, part = 1LL << 26;
    DeviceWords::Ranked ranked;// the last rank's, until sgseek_words_take
};

// A session
class Session {
public:
    Settings set;
    Report report;
    std::string error, reportjson;
    bool poisoned = false;
    std::atomic<bool> busy{false};
    // the coarse alignment's letters given directly (sgseek_coarse_tracks); null: the database's 3Di
    std::shared_ptr<const CoarseTracks> coarsetracks;
    // the coarse alignment's options without a view (its line, for the matrices it builds)
    CoarseOptions CoarseLine() const { return Coarse(nullptr); }
    // the segment search's list, handed over by sgseek_entrance from the caller's thread, before or during the
    // search's wait for it
    std::mutex entering;
    std::condition_variable entered;
    bool hasentrance = false;
    std::string withdrawn;
    CandidateList entrance;
    CandidateList lettercandidates;
    bool haslettercandidates = false;
    // the word indexes open on the session (sgseek_words_open), counted where the arena is sized (WordsBeside)
    std::set<WordsHandle*> words;

    // the options parsed, Foldseek's plan made; false with the error printed
    int Open(int argc, char* argv[]);
    // starts by pair, (query key << 32) | reference key, twelve floats each
    using StartMap = std::unordered_map<unsigned long long, std::vector<float>>;
    // the build's alignment of the list's pairs (its queries in the list's order; one database, --qrs and --rfs): every
    // hit's row.
    void Align(std::shared_ptr<const QueryView> view, const CandidateList& list, std::vector<PairRow>& rows,
               StartMap* record = nullptr, const std::vector<const float*>* given = nullptr, bool freestart = false);
    // the search: the letter scan, the union with the segment search's list (from awaitentrance), the two rounds, the
    // graph walk; the hits table written at --hits-table
    void Search(std::shared_ptr<const QueryView> view, const std::function<CandidateList()>& awaitentrance, size_t keep);
    // each pair's complete local alignment and structure bits, one line per pair at path in list order; the pair count
    unsigned long long LocalAlignments(const CandidateList& list, const std::string& path);
    // the last search's hits table and the aligned amino-acid pairs scored by evidence (HitsTable::WriteEvidence)
    long HitsEvidence(const std::string& path, const std::vector<::HitsEvidence>& pairs, long long targets, long* added) {
        return hitsrows_.WriteEvidence(path, pairs, targets,
                                       std::max<size_t>(1, std::min<size_t>(32, std::thread::hardware_concurrency())), added);
    }

private:
    void Begin();
    CoarseOptions Coarse(std::shared_ptr<const QueryView> view) const;
    const std::unordered_map<unsigned long long, FoldseekDBEntry>& Targets();
    double MeanLength();
    // the arena around the coarse alignment's computed reserve for the list, the device's free memory read now; kept:
    // the arena outlives the call (--keep-arena)
    CoarseReserve Reserve(std::shared_ptr<const QueryView> view, const CandidateList& list, bool kept = false);
    // the device memory the open word indexes need beside the arena: their segments (resident) and the working set of
    // the next add or rank part (room, the largest index's)
    size_t WordsBeside(bool resident, bool room) const;
    // --keep-arena: the arena an earlier call kept, when the list's coarse reserve fits in the memory beside it; else
    // freed, and Reserve's, the arena the call allocates then kept
    CoarseReserve KeptReserve(std::shared_ptr<const QueryView> view, const CandidateList& list);
    // one search over --rfs with the list and its coarse alignment as the settings stand, its hits collected record and
    // given as Align takes them
    void SearchRound(std::shared_ptr<const QueryView> view, const CandidateList& list, const CoarseReserve& reserve,
                     std::vector<std::unique_ptr<CuDeviceMemory>>* memory, StartMap* record = nullptr,
                     const std::vector<const float*>* given = nullptr, bool freestart = false);

    std::shared_ptr<const std::unordered_map<unsigned long long, FoldseekDBEntry>> targets_;
    double meanlength_ = -1.0;
    std::shared_ptr<std::shared_ptr<void>> launcherhost_ = std::make_shared<std::shared_ptr<void>>();
    HitsTable hitsrows_;
    GradedEdges graded_;   // --rank-graded's table, loaded at the session's first search
    Digest digest_;
    // --keep-arena: the device arena kept across sgseek_align calls and the bytes it was allocated with
    std::vector<std::unique_ptr<CuDeviceMemory>> arena_;
    size_t arenabytes_ = 0;
    // --device-spare: the device's free memory when the session opened (the arena is sized from it, not from what is
    // free when the search reserves it, which the bypass beside it changes)
    size_t openfree_ = 0;
};

int Session::Open(int argc, char* argv[])
{
    const int parsed = Parse(argc, argv, set);
    if(parsed) return parsed;
    CLOPTASSIGN(C_COARSEREFINE, 1);
    CLOPTASSIGN(C_CONVERGENCE, set.convergencetests);
    CLOPTASSIGN(C_SOFTREFINE, set.softiterations);
    CLOPTASSIGN(C_SOFTSTARTS, set.softstartn);
    CLOPTASSIGN(C_LAUNCHPERQUERY, set.launchperquery.empty()? 0: 1);
    CLOPTASSIGN(DEV_QRES_PER_PORTION, set.qresperportion);
    std::string why;
    if(!PrepareFoldseekPlan(Coarse(nullptr), &why)) {
        ::error(("Foldseek's plan: " + why).c_str());
        return -1;
    }
    if(set.devicesparebytes) {
        size_t devtotal = 0;
        if(cudaMemGetInfo(&openfree_, &devtotal) != cudaSuccess) {
            cudaGetLastError();
            ::error("--device-spare: the device's free memory cannot be read.");
            return -1;
        }
    }
    return 0;
}

CoarseOptions Session::Coarse(std::shared_ptr<const QueryView> view) const
{
    CoarseOptions options{set.qrydb, set.refdb, ParseDirectory(set.refdb), set.foldseekargs};
    options.view = view;
    options.starts = true;// --coarse-refine: every configured run passes it, the only setting
    options.tracks = coarsetracks;
    return options;
}

void Session::Begin()
{
    report.Clear();
    COARSESCREEN.t = set.coarsescreent;
    COARSESCREEN.held = 0;
    digest_ = Digest();
    gtSTART = std::chrono::high_resolution_clock::now();
    WARNINGSRECORDED = ERRORSRECORDED = false;
    HostLedger::Reset();
    HostLedger::DispatchedPairs() = 0;
    PAIRMASK.Clear();
    STARTTFMS.Clear();
    HITS.Take();
    HITS.TakeNames();
    HITS.CollectAlignments(false);
    CLOPTASSIGN(C_REGIONTM, 0);
    hitsrows_.Clear();
    CLOPTASSIGN(C_COARSEREFINE, 1);
    CLOPTASSIGN(C_CONVERGENCE, set.convergencetests);
    CLOPTASSIGN(C_SOFTREFINE, set.softiterations);
    CLOPTASSIGN(C_SOFTSTARTS, set.softstartn);
    CLOPTASSIGN(C_LAUNCHPERQUERY, set.launchperquery.empty()? 0: 1);
    CLOPTASSIGN(DEV_QRS_PER_PORTION, set.qrsperportion);
    CLOPTASSIGN(DEV_QRES_PER_PORTION, set.qresperportion);
    CuMemoryBase::ArenaBytes() = 0;
}

const std::unordered_map<unsigned long long, FoldseekDBEntry>& Session::Targets()
{
    if(!targets_) {
        std::shared_ptr<const FoldseekDB> refdb = FoldseekDB::Open(set.refdb);
        if(!refdb->Ok()) throw MYRUNTIME_ERROR("The coarse alignment: cannot read the reference database's index.");
        targets_ = refdb->Table();
    }
    return *targets_;
}

double Session::MeanLength()
{
    // the mean length reads every line of the reference index (66.7M at AFDB50, seconds on one thread): once a session
    if(meanlength_ < 0.0) {
        HostLedger::Scope meanlength("main-mean-length");
        meanlength_ = FoldseekDB::Open(set.refdb)->MeanSeqLength();
    }
    return meanlength_;
}

size_t Session::WordsBeside(bool resident, bool room) const
{
    // the indexes' calls are serial: the largest one's working set at a time
    size_t bytes = 0, most = 0;
    for(const WordsHandle* w: words) {
        if(resident) bytes += w->index->Resident();
        if(room) most = std::max(most, DeviceWords::Room(w->chunk, w->part));
    }
    return bytes + most;
}

CoarseReserve Session::Reserve(std::shared_ptr<const QueryView> view, const CandidateList& list, bool kept)
{
    // The device's free memory is read now, a call at a time: another user of the device (torch, between the build's
    // batches) may hold more or less of it than at the last call.
    HostLedger::Scope reserving("main-stage1-reserve");
    const auto& table = Targets();
    DEVPROPs.RegisterDevices();
    const DeviceProperties* dprop = DEVPROPs.GetDevicePropertiesAt(DEVPROPs.GetDevIdWithMinRequestedMem());
    std::string why;
    CoarseReserve reserve = CoarseDeviceReserve(Coarse(view), list, true, &why, &table);
    if(!why.empty()) throw MYRUNTIME_ERROR("The coarse alignment's reserve: " + why);
    // --device-spare
    const size_t spare = set.devicesparebytes;
    const size_t device = spare? (openfree_ > (size_t)DeviceProperties::DEVMEMORYRESERVE?
        openfree_ - DeviceProperties::DEVMEMORYRESERVE: 0): (dprop? dprop->reqmem_: 0);
    // the word indexes open on the session
    const size_t beside = WordsBeside(spare != 0, kept);
    if(!dprop || device <= reserve.upload + reserve.starts + spare + beside)
        throw MYRUNTIME_ERROR("Not enough device memory for the coarse alignment.");
    CuMemoryBase::ArenaBytes() = device - reserve.upload - reserve.starts - spare - beside;
    if(spare) {
        size_t devfree = 0, devtotal = 0;
        if(cudaMemGetInfo(&devfree, &devtotal) != cudaSuccess) { cudaGetLastError(); devfree = 0; }
        if(devfree < CuMemoryBase::ArenaBytes() + reserve.upload + reserve.starts)
            throw MYRUNTIME_ERROR("--device-spare: " + std::to_string(devfree >> 20) + " MB free, less than the arena and "
                "the coarse alignment's reserve beside it (" + std::to_string((CuMemoryBase::ArenaBytes() +
                reserve.upload + reserve.starts) >> 20) + " MB): the bypass holds more than its spare");
    }
    reserve.upload = std::max<size_t>(reserve.upload, 1);
    fprintf(stderr, "PIPELINES 1, heap %zu MB (device %zu MB less stage 1's uploads %zu MB + seeds %zu MB + spare %zu MB); "
        "KEY_TABLE %zu reference entries\n", CuMemoryBase::ArenaBytes() >> 20, device >> 20,
        reserve.upload >> 20, reserve.starts >> 20, spare >> 20, table.size());
    fflush(stderr);
    if(beside) {
        fprintf(stderr, "PIPELINES 1: %zu MB beside the heap for %zu word index(es)\n", beside >> 20, words.size());
        fflush(stderr);
        report.Set("words_mb", (unsigned long long)(beside >> 20));
    }
    report.Set("device_mb", (unsigned long long)(device >> 20));
    if(spare) report.Set("device_spare_mb", (unsigned long long)(spare >> 20));
    report.Set("arena_mb", (unsigned long long)(CuMemoryBase::ArenaBytes() >> 20));
    return reserve;
}

// Kept, the next call's coarse alignment must fit in what the arena leaves: the memory free now, less the device
// reserve Reserve keeps; the arena's size is the call that allocated it's.
CoarseReserve Session::KeptReserve(std::shared_ptr<const QueryView> view, const CandidateList& list)
{
    if(!arena_.empty()) {
        HostLedger::Scope reserving("main-stage1-reserve");
        std::string why;
        CoarseReserve reserve = CoarseDeviceReserve(Coarse(view), list, true, &why, &Targets());
        if(!why.empty()) throw MYRUNTIME_ERROR("The coarse alignment's reserve: " + why);
        size_t devfree = 0, devtotal = 0;
        if(cudaMemGetInfo(&devfree, &devtotal) != cudaSuccess) { cudaGetLastError(); devfree = 0; }
        if(reserve.upload + reserve.starts + DeviceProperties::DEVMEMORYRESERVE + set.devicesparebytes +
           WordsBeside(false, true) <= devfree) {
            CuMemoryBase::ArenaBytes() = arenabytes_;
            reserve.upload = std::max<size_t>(reserve.upload, 1);
            fprintf(stderr, "PIPELINES 1, heap %zu MB kept (stage 1's uploads %zu MB + seeds %zu MB in the %zu MB free "
                "beside it)\n", arenabytes_ >> 20, reserve.upload >> 20, reserve.starts >> 20, devfree >> 20);
            fflush(stderr);
            report.Set("arena_mb", (unsigned long long)(arenabytes_ >> 20));
            report.Set("arena_kept", 1ULL);
            return reserve;
        }
        arena_.clear();
    }
    const CoarseReserve reserve = Reserve(view, list, true);
    arenabytes_ = CuMemoryBase::ArenaBytes();
    report.Set("arena_kept", 0ULL);
    return reserve;
}

void Session::SearchRound(std::shared_ptr<const QueryView> view, const CandidateList& list, const CoarseReserve& reserve,
                          std::vector<std::unique_ptr<CuDeviceMemory>>* memory, StartMap* record,
                          const std::vector<const float*>* given, bool freestart)
{
    // the destructor joins the reader and launcher threads and frees the device arena, which on this card is tens of
    // GB; it runs after the last kernel and before the call returns
    MyMpTimer<> teardown;
    {   JobDispatcher jdisp(view, {set.refdb}, memory, nullptr, launcherhost_);
        // the list's coarse alignment on its own thread
        std::thread aligning;
        std::exception_ptr aligningerror;
        CoarseOptions options = Coarse(view);
        options.reserve = reserve;
        STARTTFMS.Activate();
        const auto& table = Targets();
        std::shared_ptr<const FoldseekDB> refdb = FoldseekDB::Open(set.refdb);
        PAIRMASK.Clear();
        PAIRMASK.Expect();
        size_t topn = set.fstopn;
        if(!topn) for(const auto& entry: list) topn = std::max(topn, entry.second.size());
        // the caller's starts: each started pair published as the coarse alignment publishes its own, the mask complete
        // before the dispatcher starts
        if(given) {
            size_t at = 0, delivered = 0;
            for(const auto& entry: list) {
                const QueryEntry* q = view->Find(entry.first);
                std::vector<std::pair<std::string, unsigned long long>> references;
                for(unsigned int key: entry.second) {
                    const float* tfm = (*given)[at++];
                    if(!q || !tfm) continue;
                    auto r = table.find(key);
                    std::string name = r != table.end()? r->second.name: refdb->NameOf(key);
                    if(name.empty()) continue;
                    if(!freestart) STARTTFMS.Add(q->name, name, tfm);
                    references.emplace_back(std::move(name), key);
                }
                if(!q) continue;
                PAIRMASK.AddQuery(q->name, references);
                delivered++;
            }
            PAIRMASK.Finish();
            fprintf(stderr, "PAIRS_IN_MEMORY %zu queries (given starts)\n", delivered);
            fflush(stderr);
        }
        if(!given) aligning = std::thread([&, options, topn]() {
            try {
                std::string why;
                size_t delivered = 0;
                auto publish = [&](unsigned int querykey, const std::vector<unsigned long long>& keys,
                                   const std::vector<float>& starts, const std::vector<int>& scores) {
                    const QueryEntry* q = view->Find(querykey);
                    if(!q) return;
                    const std::vector<char> keep = ScreenOf(scores, querykey, keys, *view, table);
                    std::vector<std::pair<std::string, unsigned long long>> references;
                    for(size_t i = 0; i < keys.size(); i++) {
                        if(!keep[i]) continue;
                        auto r = table.find(keys[i]);
                        std::string name = r != table.end()? r->second.name: refdb->NameOf(keys[i]);
                        if(name.empty()) continue;
                        // the start before the pair reaches the mask: a pairset that waits for the query finds both
                        if(!starts.empty()) STARTTFMS.Add(q->name, name, starts.data() + i * StartTransforms::NFIELDS);
                        if(record && !starts.empty())
                            (*record)[((unsigned long long)querykey << 32) | keys[i]].assign(
                                starts.data() + i * StartTransforms::NFIELDS,
                                starts.data() + (i + 1) * StartTransforms::NFIELDS);
                        references.emplace_back(std::move(name), keys[i]);
                    }
                    digest_.Query(q->name, keys, starts);
                    PAIRMASK.AddQuery(q->name, references);
                    delivered++;
                };
                const int scored = RunCoarseAlign(options, topn, publish, &why, list);
                if(scored < 0) throw MYRUNTIME_ERROR("The coarse alignment failed: " + why);
                if(scored == 0)// no starts from the CPU path, and --coarse-refine needs them
                    throw MYRUNTIME_ERROR("--coarse-refine needs the coarse alignment on the device: " + why);
                PAIRMASK.Finish();
                fprintf(stderr, "PAIRS_IN_MEMORY %zu queries\n", delivered);
                fflush(stderr);
            } catch(...) { PAIRMASK.Finish(); aligningerror = std::current_exception(); }
        });
        try {
            jdisp.SetCandidateModel(topn, MeanLength());
            jdisp.SetLongestQuery(view->MaxSeqLength());
            // The wait lets the coarse alignment allocate its device buffers before the dispatcher takes the arena.
            if(!CuMemoryBase::ArenaBytes()) PAIRMASK.WaitForAnyQuery();
            jdisp.Run();
        }
        catch(...) { if(aligning.joinable()) aligning.join(); throw; }
        if(aligning.joinable()) aligning.join();
        if(aligningerror) std::rethrow_exception(aligningerror);
        teardown.Start();
    }
    teardown.Stop();
    HostLedger::Add("dsp-teardown", teardown.GetElapsedTime());
}

void Session::Align(std::shared_ptr<const QueryView> view, const CandidateList& list, std::vector<PairRow>& rows,
                    StartMap* record, const std::vector<const float*>* given, bool freestart)
{
    Begin();
    report.Set("call", "\"align\"");
    // the superposition search in place of the starts, as the search's second round runs it
    if(freestart) CLOPTASSIGN(C_COARSEREFINE, 0);
    if(set.qrydb == set.refdb)
        for(const auto& entry: list)
            for(unsigned int t: entry.second)
                if(t == entry.first)
                    throw MYRUNTIME_ERROR("A pair of structure " + std::to_string(t) + " with itself: one database in "
                        "both roles takes none (Foldseek's own rule for one keeps it, which the device scoring lacks).");
    const bool keep = !set.keeparena.empty();
    const CoarseReserve reserve = keep? KeptReserve(view, list): Reserve(view, list);
    HITS.Activate();
    SearchRound(view, list, reserve, keep? &arena_: nullptr, record, given, freestart);
    report.Set("queries_delivered", digest_.Queries());
    report.Set("coarse_digest", digest_.Hex());
    report.Set("pairs_dispatched", HostLedger::DispatchedPairs().load());
#ifdef TILE_DP_COUNTERS
    {   // the diagnostic build's tile_dp counters over this call, by mode
        unsigned long long counts[3][tdpcN];
        TakeTileDPCounters(counts);
        std::string json = "{";
        const char* modes[3] = {"trace", "score", "local"};
        for(int m = 0; m < 3; m++) {
            json += std::string(m? ", ": "") + "\"" + modes[m] + "\": [";
            for(int k = 0; k < tdpcN; k++) json += (k? ", ": "") + std::to_string(counts[m][k]);
            json += "]";
        }
        report.Set("tile_dp_counters", json + "}");
    }
#endif
    // the keys: the queries' from the view, the references' from the pair mask
    const auto hits = HITS.Take();
    std::unordered_map<std::string, long long> qkey;
    for(const QueryEntry& entry: view->Entries()) qkey.emplace(entry.name, (long long)entry.key);
    PairMask::References names;
    for(const auto& query: hits) for(const CollectedHit& hit: query.second) names.insert(hit.reference);
    const auto rkey = PAIRMASK.KeysFor(names);
    rows.clear();
    for(const auto& query: hits) {
        auto q = qkey.find(query.first);
        if(q == qkey.end()) throw MYRUNTIME_ERROR("The pair rows: no key for query " + query.first);
        for(const CollectedHit& hit: query.second) {
            auto r = rkey->find(hit.reference);
            if(r == rkey->end()) throw MYRUNTIME_ERROR("The pair rows: no key for reference " + hit.reference);
            rows.push_back({q->second, (long long)r->second, JsonTM(hit.tmq), JsonTM(hit.tmr)});
        }
    }
    report.Set("rows", (unsigned long long)rows.size());
    // Where the wall clock went outside the GPU stages. Host clock only, so it is on at any verbosity; "wrk-" groups
    // tile the launcher thread's life, "dsp-" the dispatcher's, and the two overlap.
    report.Ledger("host ledger");
}

void Session::Search(std::shared_ptr<const QueryView> view, const std::function<CandidateList()>& awaitentrance,
                     size_t keep)
{
    Begin();
    ProfileScope firstprofile("p2-first-pass");
    report.Set("call", "\"search\"");
    HITS.CollectAlignments(!set.alignmentstable.empty() || !set.correspondencetable.empty());
    CLOPTASSIGN(C_REGIONTM, set.rankregiontm == "2"? 1: 0);
    auto members = FoldseekDB::Open(set.refdb + "_seq");
    CandidateList list;
    {   // the letter scan's list, joined with the segment search's once the caller hands it over, or, with
        // --segment-index, once this process's segment search on its own thread has made it
        CandidateList native;
        std::string nativewhy;
        bool nativeok = true;
        std::thread segmenting;
        if(!set.segmentindex.empty()) {
            SegmentSearchOptions options;
            options.view = view; options.index = set.segmentindex; options.keys = set.segmentkeys;
            options.weights = set.segmentweights; options.record = set.segmentrecord; options.top = set.segmenttopn;
            options.queryvectors = set.segmentqueryvectors;
            segmenting = std::thread([options, &native, &nativewhy, &nativeok]() {
                try { nativeok = RunSegmentSearch(options, native, &nativewhy); }
                catch(const std::exception& e) { nativeok = false; nativewhy = e.what(); }
            });
        }
        struct Join { std::thread& t; ~Join() { if(t.joinable()) t.join(); } } segmentjoin{segmenting};
        CandidateList scanned;
        // opens the scan gate when the letter scan returns or fails, releasing the sequence bypass's scan (ScanGate)
        struct Open { ~Open() { ScanGate(false); } };
        if(!set.segmentsearchonly) {
            Open opengate;
            HostLedger::Scope scanning("main-shared-scan");
            PrefilterOptions options = Coarse(view);
            options.scan.tokens = set.repletters; options.scan.keys = set.repletterkeys;
            // the list as long as the union reads it: its first keep rows (--entrance-spread: depth)
            options.scan.tracks = set.letterscantracks; options.scan.list = std::max(keep, set.entrancespread);
            options.scan.queryletters = set.letterscanqueryletters;
            options.scan.letters = coarsetracks? &coarsetracks->targets: nullptr;
            if(!set.lettercandidatesmode.empty()) {
                if(!haslettercandidates) throw MYRUNTIME_ERROR("word candidates were not supplied");
                options.scan.candidates = &lettercandidates;
            }
            std::string why;
            if(!RunLetterScan(options, scanned, &why)) throw MYRUNTIME_ERROR("The shared scan: " + why);
        }
        CandidateList segments;
        {   HostLedger::Scope waiting("main-union-wait");
            if(segmenting.joinable()) {
                segmenting.join();
                if(!nativeok) throw MYRUNTIME_ERROR("The segment search: " + nativewhy);
                segments = std::move(native);
            } else if(!set.letterscanonly)// letter-scan alone: no segment list
                segments = awaitentrance();
        }
        HostLedger::Scope joining("main-union");
        if(!set.entrancerecord.empty()) {
            std::ofstream out(set.entrancerecord);
            if(!out) throw MYRUNTIME_ERROR("cannot write entrance source lists");
            for(const auto& query: scanned)
                for(size_t i = 0; i < std::min(keep, query.second.size()); ++i)
                    out << query.first << '\t' << query.second[i] << "\tletter\n";
            for(const auto& query: segments)
                for(unsigned int target: query.second) out << query.first << '\t' << target << "\tsegment\n";
        }
        size_t added = 0;
        WalkGraph spread;
        if(set.entrancespread) {
            const std::string dir = set.graphwalk.substr(0, set.graphwalk.find(':'));
            std::string why;
            if(!LoadWalkGraph(dir, dir + "/keys-" + my_basename(set.refdb.c_str()) + ".npy", spread, &why))
                throw MYRUNTIME_ERROR("--entrance-spread: " + why);
        }
        list = Union(scanned, segments, keep, *view, &added, set.entrancespread? &spread: nullptr, set.entrancespread);
        fprintf(stderr, "STAGE1_UNION %zu rows added\n", added);
        fflush(stderr);
        report.Set("union_added", (unsigned long long)added);
    }
    const CoarseReserve reserve = Reserve(view, list);
    // Keep the arena independent of bypass allocation timing. With segment-only
    // entrance there is no letter scan whose destructor would open this gate.
    if(set.segmentsearchonly && set.bypassgate == "entrance") ScanGate(false);
    std::vector<std::unique_ptr<CuDeviceMemory>> memory;
    const int qrsperportion = CLOptions::GetDEV_QRS_PER_PORTION();
    // the nomination: round 1's device arena is kept here for round 2
    HITS.Activate();
    SearchRound(view, list, reserve, &memory);
    report.Set("queries_delivered", digest_.Queries());
    report.Set("coarse_digest", digest_.Hex());
    report.Set("round1_pairs_dispatched", HostLedger::DispatchedPairs().exchange(0));
    // the representatives' keys from round 1's mask before it is replaced; clusters and member names from the
    // cluster-search layout (<rfs>_clu, <rfs>_seq)
    std::map<std::string, std::vector<CollectedHit>> hits = HITS.Take();
    // the name that orders each query's rows: round 1's, round 2's where it aligned the query
    std::map<std::string, std::string> names = HITS.TakeNames();
    PairMask::References references;
    for(const auto& query: hits) for(const CollectedHit& hit: query.second) references.insert(hit.reference);
    auto keys = PAIRMASK.KeysFor(references);
    auto clusters = FoldseekClusters::Open(set.refdb);
    if(!clusters->Ok() || !members->Ok())
        throw MYRUNTIME_ERROR("--nominate-tm: cannot read " + set.refdb + "_clu or _seq.");
    std::vector<std::tuple<std::string,std::string,unsigned long long>> pairs;
    std::vector<InheritedMember> inherited;
    size_t most = 0;
    std::string why;
    // --nominate-tm: the cap per query from the host memory available now (the device's is reported beside it; round
    // 2's device memory does not grow with the count)
    const unsigned long long hostfree = HostMemoryAvailable();
    size_t devfree = 0, devtotal = 0;
    if(cudaMemGetInfo(&devfree, &devtotal) != cudaSuccess) { cudaGetLastError(); devfree = 0; }
    const size_t cap = NominateCap(hostfree, hits.size());
    {   HostLedger::Scope nominating("main-nominate");
        if(!Nominate(hits, cap, set.nominatec, *keys,
            [&clusters](unsigned long long key, std::vector<unsigned int>& into) { return clusters->Members(key, into); },
            [&members](unsigned long long key) { return members->NameOf(key); }, pairs, &most, &why, set.nominatet,
            std::max<size_t>(1, std::min<size_t>(32, std::thread::hardware_concurrency())), &set.sub, &inherited))
            throw MYRUNTIME_ERROR("--nominate-tm: " + why);
    }
    // round 2 over the queries that have members; its options are round 1's but for the starts (none: the fragment
    // search, the free start) and the hit cap (every member)
    auto nominated = std::make_shared<std::unordered_set<std::string>>();
    for(const auto& pair: pairs) nominated->insert(std::get<0>(pair));
    PAIRMASK.Set(pairs);
    STARTTFMS.Clear();
    CLOPTASSIGN(C_COARSEREFINE, 0);
    // round 1's ledger above the line, round 2's below it under its own name
    report.Ledger("host ledger");
    HostLedger::Reset();
    size_t capped = 0;
    {   std::unordered_map<std::string, size_t> per;
        for(const auto& pair: pairs) per[std::get<0>(pair)]++;
        for(const auto& q: per) capped += cap <= q.second;
    }
    fprintf(stderr, "NOMINATED %zu pairs %zu queries %zu most, cap %zu per query (%s), %zu queries at the cap\n",
        pairs.size(), nominated->size(), most, cap,
        ("host " + std::to_string(hostfree >> 20) + " MB available / (" + std::to_string(hits.size()) +
         " queries x " + std::to_string(NOMINATE_PAIR_BYTES) + " B per pair); device " +
         std::to_string(devfree >> 20) + " MB free, not a bound").c_str(), capped);
    fflush(stderr);
    report.Set("nominated", "{\"pairs\": " + std::to_string(pairs.size()) + ", \"queries\": " +
        std::to_string(nominated->size()) + ", \"most\": " + std::to_string(most) + ", \"cap\": " +
        std::to_string(cap) + ", \"at_cap\": " + std::to_string(capped) + "}");
    HITS.Activate();
    if(!nominated->empty()) {
        MyMpTimer<> teardown2;
        {   JobDispatcher round2(view, {set.refdb + "_seq"}, &memory, nominated, launcherhost_);
            round2.Run();
            teardown2.Start();
        }
        teardown2.Stop();
        HostLedger::Add("dsp-teardown", teardown2.GetElapsedTime());
    }
    std::map<std::string, std::vector<CollectedHit>> round2hits = HITS.Take();
    for(auto& name: HITS.TakeNames()) names[name.first] = std::move(name.second);
    // --nominate-level=sub
    size_t firstmissing = 0;
    if(!inherited.empty()) {
        HostLedger::Scope inheriting("main-inherit");
        std::map<std::string, std::vector<CollectedHit>> inheritedrows;
        firstmissing = InheritRows(inherited, round2hits, inheritedrows,
            std::max<size_t>(1, std::min<size_t>(32, std::thread::hardware_concurrency())));
        for(auto& found: inheritedrows) {
            std::vector<CollectedHit>& into = round2hits[found.first];
            into.insert(into.end(), std::make_move_iterator(found.second.begin()), std::make_move_iterator(found.second.end()));
        }
    }
    GraphWalkRun run{set.graphwalk, view, set.refdb, set.outdir, &memory, Coarse(view), qrsperportion,
                     set.nominatec, set.nominatet};
    run.hits = &hitsrows_;
    run.coarseopts.reserve = reserve;
    run.launcherhost = launcherhost_;
    run.report = &report;
    run.scored = set.scored;
    // the alignment task (--alignments-table) ranks by each row's own query-normalised TM-score
    hitsrows_.KeyByQueryTM(!set.alignmentstable.empty());
    hitsrows_.KeyByRegionTM(set.rankregiontm == "2");
    if(!set.rankgraded.empty()) {
        if(graded_.ptr.empty()) {
            std::string why;
            if(!LoadGradedEdges(set.rankgraded, graded_, &why)) throw MYRUNTIME_ERROR("--rank-graded: " + why);
        }
        hitsrows_.Graded(&graded_);
    }
    run.stream = set.walkstream;
    run.floor = set.walkfloor;
    run.table = &Targets();
    run.sub = &set.sub;
    run.firstaligned = pairs.size(); run.firstinherited = inherited.size(); run.firstmissing = firstmissing;
    run.alignments = !set.alignmentstable.empty();
    run.firstinheritedlist = &inherited;
    firstprofile.End();
    RunGraphWalk(run, hits, round2hits, *keys, names, *clusters, *members);
    report.Set("round2_pairs_dispatched", HostLedger::DispatchedPairs().exchange(0));
    {   HostLedger::Scope freeing("main-arena-free");
        memory.clear();
    }
    long n;
    {   HostLedger::Scope writing("main-hits-write");
        n = hitsrows_.Write(set.hitstable, std::max<size_t>(1, std::min<size_t>(32, std::thread::hardware_concurrency())),
                            set.alignmentstable.empty()? set.correspondencetable: set.alignmentstable);
    }
    if(n < 0) throw MYRUNTIME_ERROR("Cannot write " + set.hitstable + (set.alignmentstable.empty()? "": " or " + set.alignmentstable)
                                    + (set.correspondencetable.empty()? "": " or " + set.correspondencetable));
    fprintf(stderr, "HITS_TABLE %ld rows\n", n);
    fflush(stderr);
    report.Set("hits_rows", (unsigned long long)n);
    if(COARSESCREEN.On()) {
        fprintf(stderr, "COARSE_SCREEN %llu pairs held back from the refinement at %g\n",
                (unsigned long long)COARSESCREEN.held.load(), COARSESCREEN.t);
        fflush(stderr);
        report.Set("coarse_screened", (unsigned long long)COARSESCREEN.held.load());
    }
    report.Ledger("round2 ledger");
}

// One line per pair in the caller's order: structure bits (score * sqrt(lddt * tm), truncated as structurealign does),
// qstart, tstart (1-based), CIGAR ("0 0 *" without an alignment), score, TM-score, mean LDDT.
unsigned long long Session::LocalAlignments(const CandidateList& list, const std::string& path)
{
    typedef std::chrono::steady_clock Clock;
    const Clock::time_point t0 = Clock::now();
    Begin();
    arena_.clear();// the pass allocates its own device memory
    report.Set("call", "\"local_alignments\"");
    const std::string seqdb = set.refdb + "_seq";
    std::shared_ptr<const FoldseekDB> db = FoldseekDB::Open(seqdb);
    if(!db->Ok()) throw MYRUNTIME_ERROR("The local alignments: cannot read " + seqdb);
    // per query, targets sorted and unique
    std::map<unsigned int, std::vector<unsigned int>> targets;
    for(const auto& entry: list) {
        std::vector<unsigned int>& into = targets[entry.first];
        into.insert(into.end(), entry.second.begin(), entry.second.end());
    }
    std::vector<unsigned long long> qkeys;
    for(auto& query: targets) {
        std::sort(query.second.begin(), query.second.end());
        query.second.erase(std::unique(query.second.begin(), query.second.end()), query.second.end());
        qkeys.push_back(query.first);
    }
    auto view = std::make_shared<const QueryView>(set.qrydb, qkeys);
    if(!view->Ok()) throw MYRUNTIME_ERROR("The local alignments: " + view->Reason());
    const size_t chunk = kCoarseGroupPairs / 16;
    CandidateList lists;
    unsigned long long pairs = 0;
    for(const auto& query: targets) {
        pairs += query.second.size();
        for(size_t start = 0; start < query.second.size(); start += chunk)
            lists.emplace_back(query.first, std::vector<unsigned int>(query.second.begin() + start,
                query.second.begin() + std::min(query.second.size(), start + chunk)));
    }
    // per query and target: score and alignment
    std::map<unsigned int, std::unordered_map<unsigned int, std::pair<int, CoarseLocal>>> found;
    for(const auto& query: targets) found[query.first].reserve(query.second.size());
    unsigned long long tracedagain = 0;
    int mostruns = 0;
    size_t uploadmb = 0;
    if(!lists.empty()) {
        CoarseOptions options = Coarse(view);
        options.starts = true;
        options.targets = options.sequences = seqdb;
        std::string why;
        const auto table = db->Table();
        options.reserve = CoarseDeviceReserve(options, lists, true, &why, table.get());
        if(!why.empty()) throw MYRUNTIME_ERROR("The local alignments' reserve: " + why);
        options.reserve.upload = std::max<size_t>(options.reserve.upload, 1);
        uploadmb = options.reserve.upload >> 20;
        options.tracedagain = &tracedagain;
        options.mostruns = &mostruns;
        options.local = [&found](unsigned int qkey, const std::vector<unsigned long long>& keys,
                                 const std::vector<CoarseLocal>& alignments) {
            auto& into = found[qkey];
            for(size_t k = 0; k < keys.size(); k++) into[(unsigned int)keys[k]].second = alignments[k];
        };
        const int scored = RunCoarseAlign(options, 0,
            [&found](unsigned int qkey, const std::vector<unsigned long long>& keys, const std::vector<float>&,
                     const std::vector<int>& scores) {
                auto& into = found[qkey];
                for(size_t k = 0; k < keys.size(); k++) into[(unsigned int)keys[k]].first = scores[k];
            }, &why, lists);
        if(scored != 1) throw MYRUNTIME_ERROR("The local alignments: " + why);
    }
    // format lines on host threads, written in the caller's order
    std::vector<std::pair<unsigned int, unsigned int>> order;
    for(const auto& entry: list) for(unsigned int t: entry.second) order.emplace_back(entry.first, t);
    const size_t nchunks = std::max<size_t>(1, std::min<size_t>(64, order.size() / 4096 + 1));
    std::vector<std::string> text(nchunks);
    std::vector<unsigned long long> traced(nchunks, 0), nonfinite(nchunks, 0);
    std::vector<const std::pair<unsigned int, unsigned int>*> absent(nchunks, nullptr);
    ForEachIndex(nchunks, [&](size_t c) {
        std::string& out = text[c];
        for(size_t k = order.size() * c / nchunks; k < order.size() * (c + 1) / nchunks; k++) {
            const auto q = found.find(order[k].first);
            if(q == found.end()) { absent[c] = &order[k]; return; }
            const auto row = q->second.find(order[k].second);
            if(row == q->second.end()) { absent[c] = &order[k]; return; }
            const int score = row->second.first;
            const CoarseLocal& a = row->second.second;
            int bits = 0;
            std::string cigar;
            if(a.traced && !a.runs.empty()) {
                const double factor = std::sqrt(a.lddt * a.tm);
                if(std::isfinite(factor)) bits = (int)(score * factor);
                else nonfinite[c]++;
                traced[c]++;
                for(size_t g = 0; g < a.runs.size(); g += 3) {
                    if(g) {
                        const int i = a.runs[g] - a.runs[g - 3] - a.runs[g - 1], d = a.runs[g + 1] - a.runs[g - 2] - a.runs[g - 1];
                        if(i) cigar += std::to_string(i) + 'I';
                        if(d) cigar += std::to_string(d) + 'D';
                    }
                    cigar += std::to_string(a.runs[g + 2]) + 'M';
                }
            }
            out += std::to_string(bits); out += '\t';
            if(cigar.empty()) out += "0\t0\t*";
            else { out += std::to_string(a.runs[0] + 1); out += '\t'; out += std::to_string(a.runs[1] + 1); out += '\t'; out += cigar; }
            out += '\t'; out += std::to_string(score);
            for(const double v: {a.tm, a.lddt}) {
                out += '\t';
                out += std::isfinite(v)? PyRepr(v): std::isnan(v)? std::string("nan"): v > 0? std::string("inf"): std::string("-inf");
            }
            out += '\n';
        }
    });
    for(const auto* pair: absent)
        if(pair) throw MYRUNTIME_ERROR("The local alignments: no alignment delivered for query " + std::to_string(pair->first) +
                                       " and target " + std::to_string(pair->second));
    FILE* out = fopen(path.c_str(), "w");
    bool written = out != nullptr;
    for(const std::string& chunk: text) written = written && fwrite(chunk.data(), 1, chunk.size(), out) == chunk.size();
    if(out) written = fclose(out) == 0 && written;
    if(!written) throw MYRUNTIME_ERROR("The local alignments: cannot write " + path);
    unsigned long long ntraced = 0, nnonfinite = 0;
    for(size_t c = 0; c < nchunks; c++) { ntraced += traced[c]; nnonfinite += nonfinite[c]; }
    const double seconds = std::chrono::duration<double>(Clock::now() - t0).count();
    fprintf(stderr, "LOCAL_ALIGNMENTS %zu queries, %llu pairs, %llu traced, %llu traced again for their runs (most runs %d), "
        "%llu without finite structure bits, upload %zu MB; %.3f s\n", targets.size(), pairs, ntraced, tracedagain, mostruns,
        nnonfinite, uploadmb, seconds);
    fflush(stderr);
    report.Set("local_alignments", "{\"queries\": " + std::to_string(targets.size()) + ", \"pairs\": " +
        std::to_string(pairs) + ", \"lines\": " + std::to_string(order.size()) + ", \"traced\": " + std::to_string(ntraced) +
        ", \"traced_again\": " + std::to_string(tracedagain) + ", \"most_runs\": " + std::to_string(mostruns) +
        ", \"rows_cut\": 0, \"nonfinite_bits\": " + std::to_string(nnonfinite) + ", \"upload_mb\": " +
        std::to_string(uploadmb) + ", \"seconds\": " + Report::Seconds(seconds) + "}");
    report.Ledger("host ledger");
    return (unsigned long long)order.size();
}

// libsgseek.so's interface: a session opened once (the options, Foldseek's plan), its calls on lists in memory, its
// report and error, closed.
namespace {
std::mutex sessions;
Session* current = nullptr;// the open session
std::string openerror;// why the last sgseek_open failed
thread_local std::string scanerror;// why this thread's last sgseek_aa_scan_open or _batch failed

// a call's list from the caller's arrays: queries qkeys[i], their targets tkeys[offsets[i], offsets[i + 1])
CandidateList ListOf(const long long* qkeys, const long long* offsets, long long nq, const long long* tkeys)
{
    CandidateList list;
    list.reserve((size_t)std::max(nq, 0LL));
    for(long long i = 0; i < nq; i++) {
        if(offsets[i + 1] < offsets[i]) throw MYRUNTIME_ERROR("The list's offsets decrease at query " + std::to_string(i));
        list.emplace_back((unsigned int)qkeys[i], std::vector<unsigned int>());
        for(long long k = offsets[i]; k < offsets[i + 1]; k++) list.back().second.push_back((unsigned int)tkeys[k]);
    }
    return list;
}

// a call on the session: one at a time, not on a poisoned one; an exception poisons it with its message
template<typename F> long long Call(Session* session, F work)
{
    if(!session || session != current) return -1;
    if(session->poisoned) { session->error = "the session failed earlier: " + session->error; return -1; }
    if(session->busy.exchange(true)) { session->error = "a call is already running on the session"; return -1; }
    long long result = -1;
    try { result = work(); session->error.clear(); }
    catch(myruntime_error const& ex) { session->error = ex.pretty_format(); session->poisoned = true; }
    catch(myexception const& ex) { session->error = ex.what(); session->poisoned = true; }
    catch(std::exception const& ex) { session->error = ex.what(); session->poisoned = true; }
    catch(...) { session->error = "an unknown exception"; session->poisoned = true; }
    session->busy = false;
    if(session->poisoned) fprintf(stderr, "sgseek: %s\n", session->error.c_str());
    return result;
}

// a word index's call: on its session one call at a time (a failure does not poison the session), or alone; why it
// failed in sgseek_error of its session, or of null
template<typename F> long long WordsCall(WordsHandle* w, F work)
{
    if(!w || !w->index) { openerror = "not a word index"; return -1; }
    Session* session = w->session;
    if(session && session->busy.exchange(true)) { session->error = "a call is already running on the session"; return -1; }
    long long result = -1;
    std::string why;
    try { result = work(why); }
    catch(myruntime_error const& ex) { why = ex.pretty_format(); result = -1; }
    catch(myexception const& ex) { why = ex.what(); result = -1; }
    catch(std::exception const& ex) { why = ex.what(); result = -1; }
    catch(...) { why = "an unknown exception"; result = -1; }
    if(result < 0 && why.empty()) why = "the word index failed";
    // a failure's reason in the session's error, after a poisoned session's own (a success leaves it)
    if(session && result < 0)
        session->error = session->poisoned? session->error + "; the word index: " + why: "the word index: " + why;
    if(session) session->busy = false;
    else if(result < 0) openerror = "the word index: " + why;
    return result;
}
}// namespace

extern "C" {

// a session from the options, or null (sgseek_error(null) says why)
void* sgseek_open(int argc, char* argv[])
{
    std::lock_guard<std::mutex> lock(sessions);
    if(current) { openerror = "a session is open: one at a time a process"; return nullptr; }
    std::unique_ptr<Session> session(new Session);
    try {
        if(session->Open(argc, argv) != 0) { openerror = "the options were refused (the log says why)"; return nullptr; }
    } catch(myruntime_error const& ex) { openerror = ex.pretty_format(); return nullptr; }
    catch(std::exception const& ex) { openerror = ex.what(); return nullptr; }
    openerror.clear();
    current = session.release();
    return current;
}

// the build's alignment: nq queries qkeys (in the order their pairs are scored), query i's targets tkeys[offsets[i],
// offsets[i + 1]); every hit's row into rows (capacity rows). The rows' count, or -1.
long long sgseek_align(void* h, const long long* qkeys, const long long* offsets, long long nq, const long long* tkeys,
                        PairRow* rows, long long capacity)
{
    Session* session = static_cast<Session*>(h);
    return Call(session, [&]() -> long long {
        if(!session->set.hitstable.empty()) throw MYRUNTIME_ERROR("sgseek_align is the index build's session's call");
        const CandidateList list = ListOf(qkeys, offsets, nq, tkeys);
        std::vector<unsigned long long> keys;
        keys.reserve(list.size());
        for(const auto& entry: list) keys.push_back(entry.first);
        auto view = std::make_shared<const QueryView>(session->set.qrydb, keys);
        if(!view->Ok()) throw MYRUNTIME_ERROR(view->Reason());
        std::vector<PairRow> found;
        session->Align(view, list, found);
        if((long long)found.size() > capacity)
            throw MYRUNTIME_ERROR("The rows (" + std::to_string(found.size()) + ") exceed the capacity given (" +
                std::to_string(capacity) + ")");
        std::copy(found.begin(), found.end(), rows);
        return (long long)found.size();
    });
}

// sgseek_align, with each listed pair's start from the coarse alignment into starts (twelve floats a pair in the
// list's order; NaN where the coarse alignment delivered none). The rows' count, or -1.
long long sgseek_align_record(void* h, const long long* qkeys, const long long* offsets, long long nq,
                                const long long* tkeys, PairRow* rows, long long capacity, float* starts)
{
    Session* session = static_cast<Session*>(h);
    return Call(session, [&]() -> long long {
        if(!session->set.hitstable.empty()) throw MYRUNTIME_ERROR("sgseek_align_record is the index build's session's call");
        const CandidateList list = ListOf(qkeys, offsets, nq, tkeys);
        std::vector<unsigned long long> keys;
        for(const auto& entry: list) keys.push_back(entry.first);
        auto view = std::make_shared<const QueryView>(session->set.qrydb, keys);
        if(!view->Ok()) throw MYRUNTIME_ERROR(view->Reason());
        Session::StartMap record;
        std::vector<PairRow> found;
        session->Align(view, list, found, &record);
        if((long long)found.size() > capacity)
            throw MYRUNTIME_ERROR("The rows (" + std::to_string(found.size()) + ") exceed the capacity given (" +
                std::to_string(capacity) + ")");
        std::copy(found.begin(), found.end(), rows);
        float* out = starts;
        for(const auto& entry: list)
            for(unsigned int t: entry.second) {
                auto it = record.find(((unsigned long long)entry.first << 32) | t);
                if(it != record.end()) std::copy(it->second.begin(), it->second.end(), out);
                else std::fill(out, out + StartTransforms::NFIELDS, std::numeric_limits<float>::quiet_NaN());
                out += StartTransforms::NFIELDS;
            }
        return (long long)found.size();
    });
}

// the build's refinement of a list's pairs from the caller's starts instead of the coarse alignment's
long long sgseek_align_from(void* h, const long long* qkeys, const long long* offsets, long long nq,
                              const long long* tkeys, const float* starts, long long nstarts, PairRow* rows,
                              long long capacity, int* slots)
{
    Session* session = static_cast<Session*>(h);
    return Call(session, [&]() -> long long {
        if(!session->set.hitstable.empty()) throw MYRUNTIME_ERROR("sgseek_align_from is the index build's session's call");
        if(nstarts < 1) throw MYRUNTIME_ERROR("sgseek_align_from takes at least one start a pair");
        const CandidateList list = ListOf(qkeys, offsets, nq, tkeys);
        std::vector<unsigned long long> keys;
        for(const auto& entry: list) keys.push_back(entry.first);
        auto view = std::make_shared<const QueryView>(session->set.qrydb, keys);
        if(!view->Ok()) throw MYRUNTIME_ERROR(view->Reason());
        const size_t npairs = nq > 0? (size_t)offsets[nq]: 0;
        std::vector<PairRow> best;
        std::vector<int> bestslot;
        std::unordered_map<unsigned long long, size_t> at;// (query << 32) | reference -> its row in best
        for(long long s = 0; s < nstarts; s++) {
            std::vector<const float*> given(npairs, nullptr);
            size_t started = 0;
            for(size_t k = 0; k < npairs; k++) {
                const float* tfm = starts + (k * (size_t)nstarts + (size_t)s) * StartTransforms::NFIELDS;
                if(!std::isnan(tfm[0])) { given[k] = tfm; started++; }
            }
            if(!started) continue;
            std::vector<PairRow> found;
            session->Align(view, list, found, nullptr, &given);
            for(const PairRow& row: found) {
                const unsigned long long key = ((unsigned long long)row.q << 32) | (unsigned long long)row.t;
                auto it = at.find(key);
                if(it == at.end()) {
                    at.emplace(key, best.size());
                    best.push_back(row);
                    bestslot.push_back((int)s);
                } else if(std::max(row.tmq, row.tmr) > std::max(best[it->second].tmq, best[it->second].tmr)) {
                    best[it->second] = row;
                    bestslot[it->second] = (int)s;
                }
            }
        }
        if((long long)best.size() > capacity)
            throw MYRUNTIME_ERROR("The rows (" + std::to_string(best.size()) + ") exceed the capacity given (" +
                std::to_string(capacity) + ")");
        std::copy(best.begin(), best.end(), rows);
        if(slots) std::copy(bestslot.begin(), bestslot.end(), slots);
        return (long long)best.size();
    });
}

// the build's refinement of a list's pairs from the superposition search (no coarse alignment, no starts), as the
// search's second round runs it; every hit's row into rows (capacity rows). The rows' count, or -1.
long long sgseek_align_free(void* h, const long long* qkeys, const long long* offsets, long long nq,
                              const long long* tkeys, PairRow* rows, long long capacity)
{
    Session* session = static_cast<Session*>(h);
    return Call(session, [&]() -> long long {
        if(!session->set.hitstable.empty()) throw MYRUNTIME_ERROR("sgseek_align_free is the index build's session's call");
        const CandidateList list = ListOf(qkeys, offsets, nq, tkeys);
        std::vector<unsigned long long> keys;
        for(const auto& entry: list) keys.push_back(entry.first);
        auto view = std::make_shared<const QueryView>(session->set.qrydb, keys);
        if(!view->Ok()) throw MYRUNTIME_ERROR(view->Reason());
        static const float none[StartTransforms::NFIELDS] = {};
        const std::vector<const float*> given(nq > 0? (size_t)offsets[nq]: 0, none);
        std::vector<PairRow> found;
        session->Align(view, list, found, nullptr, &given, true);
        if((long long)found.size() > capacity)
            throw MYRUNTIME_ERROR("The rows (" + std::to_string(found.size()) + ") exceed the capacity given (" +
                std::to_string(capacity) + ")");
        std::copy(found.begin(), found.end(), rows);
        return (long long)found.size();
    });
}

// the search, its hits table written at --hits-table; 0, or -1
long long sgseek_search(void* h)
{
    Session* session = static_cast<Session*>(h);
    struct Open { ~Open() { ScanGate(false); } } opengate;// opens the scan gate on every exit
    return Call(session, [&]() -> long long {
        if(session->set.hitstable.empty()) throw MYRUNTIME_ERROR("sgseek_search is the search's session's call");
        auto view = QueryView::BySize(session->set.qrydb);
        if(!view->Ok()) throw MYRUNTIME_ERROR(view->Reason());
        session->Search(view, [session]() {
            std::unique_lock<std::mutex> lock(session->entering);
            session->entered.wait(lock, [session]() { return session->hasentrance; });
            session->hasentrance = false;
            const std::string withdrawn = std::move(session->withdrawn);
            session->withdrawn.clear();
            CandidateList list = std::move(session->entrance);
            session->entrance.clear();
            if(!withdrawn.empty()) throw MYRUNTIME_ERROR("The caller withdrew the segment search's list: " + withdrawn);
            return list;
        }, session->set.entrancekeep);
        return 0LL;
    });
}

// the coarse alignment's letters given directly for the session's next calls (CoarseTracks)
int sgseek_coarse_tracks(void* h, int ntracks, const int* sizes, const short* matrices, const int* bias,
                           double aafactor, int gapopen, int gapextend, long long nentries, const long long* keys,
                           const long long* offsets, const unsigned char* letters, long long nqentries,
                           const long long* qkeys, const long long* qoffsets, const unsigned char* qletters)
{
    Session* session = static_cast<Session*>(h);
    return (int)Call(session, [&]() -> long long {
        if(ntracks == 0) { session->coarsetracks.reset(); return 0; }
        std::shared_ptr<CoarseTracks> t(new CoarseTracks);
        t->aafactor = aafactor; t->gapopen = gapopen; t->gapextend = gapextend;
        auto fill = [ntracks](CoarseLetters& set, long long n, const long long* k, const long long* o,
                              const unsigned char* l, const char* what) {
            set.total = n > 0? o[n]: 0;
            for(int f = 0; f < std::max(ntracks, 0); f++) set.letters.push_back(l + (size_t)f * (size_t)set.total);
            set.entries.reserve((size_t)std::max(n, 0LL));
            for(long long e = 0; e < n; e++) {
                if(o[e + 1] < o[e])
                    throw MYRUNTIME_ERROR(std::string("The coarse tracks' ") + what + " offsets decrease at entry " + std::to_string(e));
                if(!set.entries.emplace((unsigned int)k[e], std::make_pair(o[e], (int)(o[e + 1] - o[e]))).second)
                    throw MYRUNTIME_ERROR(std::string("The coarse tracks name ") + what + " entry " + std::to_string(k[e]) + " twice");
            }
        };
        size_t at = 0;
        for(int f = 0; f < std::max(ntracks, 0); f++) {
            t->sizes.push_back(sizes[f]);
            t->bias.push_back(bias[f]);
            const size_t n = (size_t)std::max(sizes[f], 0) * (size_t)std::max(sizes[f], 0);
            t->matrices.emplace_back(matrices + at, matrices + at + n);
            at += n;
        }
        fill(t->targets, nentries, keys, offsets, letters, "target");
        t->apart = nqentries >= 0;
        if(t->apart) fill(t->queries, nqentries, qkeys, qoffsets, qletters, "query");
        std::string why;
        if(!CoarseTracksValid(*t, &why)) throw MYRUNTIME_ERROR("The coarse tracks: " + why);
        session->coarsetracks = t;
        return 0;
    });
}

// the matrices and gaps the coarse alignment builds from the session's line (CoarseMatrices)
int sgseek_coarse_matrices(void* h, double aafactor, short* mat3di, short* mataa, unsigned char* code3di,
                             double* backaa, int* gaps)
{
    Session* session = static_cast<Session*>(h);
    return (int)Call(session, [&]() -> long long {
        std::string why;
        if(!CoarseMatrices(session->CoarseLine(), aafactor, mat3di, mataa, code3di, backaa, gaps, &why))
            throw MYRUNTIME_ERROR("The coarse matrices: " + why);
        return 0;
    });
}

// the last search's hits table and n aligned amino-acid pairs scored by evidence beyond chance (Session::HitsEvidence);
// tms negative where not measured; the rows written, the pairs added in counts[0]
long long sgseek_hits_evidence(void* h, const char* path, long long n, const char* const* qids, const char* const* tids,
                                 const double* es, const double* tms, long long targets, long long* counts)
{
    Session* session = static_cast<Session*>(h);
    return Call(session, [&]() -> long long {
        if(!path || n < 0 || (n && (!qids || !tids || !es || !tms))) throw MYRUNTIME_ERROR("sgseek_hits_evidence: invalid pairs");
        std::vector<HitsEvidence> pairs((size_t)n);
        for(long long i = 0; i < n; i++) pairs[(size_t)i] = HitsEvidence{qids[i], tids[i], es[i], tms[i]};
        long added = 0;
        const long rows = session->HitsEvidence(path, pairs, targets, &added);
        if(rows < 0) throw MYRUNTIME_ERROR(std::string("Cannot write ") + path);
        if(counts) counts[0] = added;
        return rows;
    });
}

// local alignments of a list's pairs (Session::LocalAlignments), one line per pair at path; the pair count, or -1
long long sgseek_local_alignments(void* h, const long long* qkeys, const long long* offsets, long long nq,
                                    const long long* tkeys, const char* path)
{
    Session* session = static_cast<Session*>(h);
    return Call(session, [&]() -> long long {
        if(!path) throw MYRUNTIME_ERROR("sgseek_local_alignments writes its lines at a path");
        return (long long)session->LocalAlignments(ListOf(qkeys, offsets, nq, tkeys), path);
    });
}

// the segment search's list for the search (its queries' and the representatives' keys, as sgseek_align takes them),
// from the caller's thread before or while sgseek_search waits for it; copied before this returns.
int sgseek_letter_candidates(void* h, const long long* qkeys, const long long* offsets, long long nq, const long long* rows)
{
    Session* session = static_cast<Session*>(h);
    return (int)Call(session, [&]() -> long long {
        if(session->haslettercandidates) throw MYRUNTIME_ERROR("supply word candidates once, before search");
        session->lettercandidates = ListOf(qkeys, offsets, nq, rows);
        session->haslettercandidates = true;
        return 0;
    });
}

int sgseek_entrance(void* h, const long long* qkeys, const long long* offsets, long long nq, const long long* tkeys,
                     const char* reason)
{
    Session* session = static_cast<Session*>(h);
    if(!session || session != current) return -1;
    std::lock_guard<std::mutex> lock(session->entering);
    if(session->hasentrance) return -1;
    try {
        session->withdrawn = reason? (*reason? reason: "withdrawn"): "";
        session->entrance = reason? CandidateList(): ListOf(qkeys, offsets, nq, tkeys);
    } catch(myruntime_error const& ex) { session->withdrawn = ex.pretty_format(); session->entrance.clear(); }
    session->hasentrance = true;
    session->entered.notify_all();
    return 0;
}

void* sgseek_words_open_tracks(void* h, const void* letters, int letterbytes, long long trackstride,
                                 const long long* lens, long long n, const int* sizes, int step, int kmax, int head,
                                 int band);

// The clustering's word index (libmycu/cuwords/cuwords.cuh
void* sgseek_words_open(void* h, const void* letters, int letterbytes, const long long* lens, long long n,
                          const int* sizes, int step, int kmax, int head, int band)
{
    return sgseek_words_open_tracks(h, letters, letterbytes, 0, lens, n, sizes, step, kmax, head, band);
}

// sgseek_words_open over track-major letters: track f's letter of residue r at letters[f * trackstride + r]
void* sgseek_words_open_tracks(void* h, const void* letters, int letterbytes, long long trackstride,
                                 const long long* lens, long long n, const int* sizes, int step, int kmax, int head,
                                 int band)
{
    Session* session = static_cast<Session*>(h);
    if(session && session != current) { openerror = "the word index: not the open session"; return nullptr; }
    try {
        std::unique_ptr<WordsHandle> w(new WordsHandle);
        w->index.reset(new DeviceWords(letters, letterbytes, lens, n, sizes, step, kmax, head, band, trackstride));
        std::string why;
        if(!w->index->Ok(&why)) { openerror = "the word index: " + why; return nullptr; }
        w->session = session;
        if(session) session->words.insert(w.get());
        return w.release();
    } catch(std::exception const& ex) { openerror = std::string("the word index: ") + ex.what(); }
    catch(...) { openerror = "the word index: an unknown exception"; }
    return nullptr;
}

// the residues an add takes at most (the caller's chunks) and the postings a rank part gathers: what a session leaves
// room for beside a kept arena, and the parts rank cuts. 0, or -1.
int sgseek_words_plan(void* x, long long chunk, long long part)
{
    WordsHandle* w = static_cast<WordsHandle*>(x);
    return (int)WordsCall(w, [&](std::string&) -> long long {
        if(chunk < 1 || part < 1) throw std::runtime_error("a chunk and a part of at least one");
        w->chunk = chunk;
        w->part = part;
        return 0;
    });
}

// one segment of the structures ids (in their order), merged as a binary counter. 0, or -1.
int sgseek_words_add(void* x, const long long* ids, long long nids)
{
    WordsHandle* w = static_cast<WordsHandle*>(x);
    return (int)WordsCall(w, [&](std::string& why) -> long long { return w->index->Add(ids, nids, &why)? 0: -1; });
}

// The queries' lists (cap < 0) or their windows' word counts (cap >= 0, each at most cap)
long long sgseek_words_rank(void* x, const long long* queries, long long nq, const long long* fresh, long long nfresh,
                              long long top, const unsigned char* allowed, long long m, const long long* totals,
                              long long ntotals, long long cap, long long* stats)
{
    WordsHandle* w = static_cast<WordsHandle*>(x);
    return WordsCall(w, [&](std::string& why) -> long long {
        DeviceWords::Ranked& r = w->ranked;
        if(!w->index->Rank(queries, nq, fresh, nfresh, top, allowed, m, totals, ntotals, cap, w->part, r, &why))
            return -1;
        stats[0] = r.windows; stats[1] = r.skipped; stats[2] = r.postings;
        std::copy(r.read.begin(), r.read.end(), stats + 3);
        return cap >= 0? r.windows: (long long)r.targets.size();
    });
}

// the last rank's arrays (each may be null): offsets (queries + 1), targets and scores (the pairs listed), counts
// ((kmax - 1) x windows); then released. The pairs listed, or -1.
long long sgseek_words_take(void* x, long long* offsets, long long* targets, long long* scores, long long* counts)
{
    WordsHandle* w = static_cast<WordsHandle*>(x);
    return WordsCall(w, [&](std::string&) -> long long {
        DeviceWords::Ranked& r = w->ranked;
        if(offsets) std::copy(r.offsets.begin(), r.offsets.end(), offsets);
        if(targets) std::copy(r.targets.begin(), r.targets.end(), targets);
        if(scores) std::copy(r.scores.begin(), r.scores.end(), scores);
        if(counts) std::copy(r.counts.begin(), r.counts.end(), counts);
        const long long listed = (long long)r.targets.size();
        r = DeviceWords::Ranked();
        return listed;
    });
}

// out: the segments' device bytes, the room a session leaves beside a kept arena (its next add or rank part), the
// segments, the windows held, a window's bytes, the device's free memory now (with its pool's unused).
int sgseek_words_bytes(void* x, long long* out)
{
    WordsHandle* w = static_cast<WordsHandle*>(x);
    return (int)WordsCall(w, [&](std::string&) -> long long {
        out[0] = (long long)w->index->Resident();
        out[1] = (long long)DeviceWords::Room(w->chunk, w->part);
        out[2] = w->index->Segments();
        out[3] = w->index->Windows();
        out[4] = (long long)w->index->WindowBytes();
        out[5] = (long long)DeviceWords::DeviceFree();
        return 0;
    });
}

// the index's device memory handed back; off its session
void sgseek_words_close(void* x)
{
    WordsHandle* w = static_cast<WordsHandle*>(x);
    if(!w) return;
    std::lock_guard<std::mutex> lock(sessions);
    if(w->session && w->session == current) w->session->words.erase(w);
    delete w;
}

// the last call's report, JSON, the session's until its next call
const char* sgseek_report(void* h)
{
    Session* session = static_cast<Session*>(h);
    if(!session || session != current) return "{}";
    session->reportjson = session->report.Json();
    return session->reportjson.c_str();
}

// why the last call failed (the empty string if it did not); with null, why the last sgseek_open failed
const char* sgseek_error(void* h)
{
    Session* session = static_cast<Session*>(h);
    if(!session) return openerror.c_str();
    return session == current? session->error.c_str(): "not the open session";
}

// the sequence bypass's prefilter (RunAaPrefilter) for a query database against a padded AA database into the prefilter
// database `out`, without a session (it uses the device on its own and frees it)
long long sgseek_aa_prefilter(const char* query, const char* target, long long maxseqs, const char* out)
{
    std::lock_guard<std::mutex> lock(sessions);
    try {
        openerror.clear();
        const long long n = RunAaPrefilter(query, target, (size_t)std::max(maxseqs, 1LL), out, &openerror);
        return n;
    } catch(std::exception const& ex) { openerror = ex.what(); }
    catch(...) { openerror = "an unknown exception"; }
    return -1;
}


long long sgseek_seq_align(const char* query, const char* target, const long long* qkeys, const long long* offsets,
                             long long nq, const long long* tkeys, int segcap, double tmcover, long long dbresidues,
                             long long budget, void* rows, int* segs, double* seconds)
{
    std::lock_guard<std::mutex> lock(sessions);
    const auto began = std::chrono::steady_clock::now();
    try {
        openerror.clear();
        const long long n = RunSeqAlign(query, target, qkeys, offsets, nq, tkeys, segcap, (float)tmcover, dbresidues,
                                        budget, static_cast<SeqAlignRow*>(rows), segs, seconds? seconds + 1: nullptr,
                                        &openerror);
        if(seconds) *seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
        return n;
    } catch(std::exception const& ex) { openerror = ex.what(); }
    catch(...) { openerror = "an unknown exception"; }
    return -1;
}

// learned letters of n structures by the encoder in `model`, without a session: factor t's letters at letters + t *
// offsets[n], for the encoder's `tracks` factors; 0, or -1 (sgseek_error(nullptr))
int sgseek_learned_letters(const char* model, const float* ca, const long long* offsets, long long n,
                             unsigned char* letters, int tracks)
{
    std::lock_guard<std::mutex> lock(sessions);
    try {
        openerror.clear();
        LetterWeights weights;
        LetterEncoder encoder;
        std::vector<std::vector<unsigned char>> out;
        const std::vector<long long> offs(offsets, offsets + n + 1);
        if(!weights.Read(model, &openerror) || !encoder.Load(weights, &openerror))
            return -1;
        if(tracks != encoder.Tracks()) {
            openerror = std::string(model) + " has " + std::to_string(encoder.Tracks()) + " factors, not " + std::to_string(tracks);
            return -1;
        }
        if(!encoder.Letters(ca, offs, out, &openerror, 1 << 16))
            return -1;
        for(int t = 0; t < tracks; t++) std::copy(out[t].begin(), out[t].end(), letters + t * offs.back());
        return 0;
    } catch(std::exception const& ex) { openerror = ex.what(); }
    catch(...) { openerror = "an unknown exception"; }
    return -1;
}

// vectors of sets by the encoder in `model` and the vector head in `head` (export_vector_head), without a session: set
// k the residues start[k] ..
int sgseek_segment_vectors(const char* model, const char* head, const float* ca, const long long* offsets, long long n,
                             const long long* owner, const long long* start, const long long* end, long long sets,
                             float* out, int size)
{
    std::lock_guard<std::mutex> lock(sessions);
    try {
        openerror.clear();
        LetterWeights weights;
        VectorHeadWeights headweights;
        LetterEncoder encoder;
        std::vector<float> vectors;
        const std::vector<long long> offs(offsets, offsets + n + 1);
        if(!weights.Read(model, &openerror) || !encoder.Load(weights, &openerror) ||
           !headweights.Read(head, &openerror) || !encoder.LoadHead(headweights, &openerror))
            return -1;
        if(size != encoder.VectorSize()) {
            openerror = std::string(head) + " writes " + std::to_string(encoder.VectorSize()) + "-d vectors, not " + std::to_string(size);
            return -1;
        }
        if(!encoder.Vectors(ca, offs, owner, start, end, sets, vectors, &openerror, 1 << 16))
            return -1;
        std::copy(vectors.begin(), vectors.end(), out);
        return 0;
    } catch(std::exception const& ex) { openerror = ex.what(); }
    catch(...) { openerror = "an unknown exception"; }
    return -1;
}

// sgseek_learned_letters' letters and sgseek_segment_vectors' vectors from one pass of the encoder's trunk: factor t's
// letters at letters + t * offsets[n], set k's vector at out + k * size; 0, or -1 (sgseek_error(nullptr))
int sgseek_encode(const char* model, const char* head, const float* ca, const long long* offsets, long long n,
                  unsigned char* letters, int tracks, const long long* owner, const long long* start, const long long* end,
                  long long sets, float* out, int size)
{
    std::lock_guard<std::mutex> lock(sessions);
    try {
        openerror.clear();
        LetterWeights weights;
        VectorHeadWeights headweights;
        LetterEncoder encoder;
        std::vector<std::vector<unsigned char>> lettered;
        std::vector<float> vectors;
        const std::vector<long long> offs(offsets, offsets + n + 1);
        if(!weights.Read(model, &openerror) || !encoder.Load(weights, &openerror) ||
           !headweights.Read(head, &openerror) || !encoder.LoadHead(headweights, &openerror))
            return -1;
        if(tracks != encoder.Tracks()) {
            openerror = std::string(model) + " has " + std::to_string(encoder.Tracks()) + " factors, not " + std::to_string(tracks);
            return -1;
        }
        if(size != encoder.VectorSize()) {
            openerror = std::string(head) + " writes " + std::to_string(encoder.VectorSize()) + "-d vectors, not " + std::to_string(size);
            return -1;
        }
        if(!encoder.Encode(ca, offs, &lettered, owner, start, end, sets, &vectors, &openerror, 1 << 16))
            return -1;
        for(int t = 0; t < tracks; t++) std::copy(lettered[t].begin(), lettered[t].end(), letters + t * offs.back());
        std::copy(vectors.begin(), vectors.end(), out);
        return 0;
    } catch(std::exception const& ex) { openerror = ex.what(); }
    catch(...) { openerror = "an unknown exception"; }
    return -1;
}

// the segment search (RunSegmentSearch) of every query of `querydb` (QueryView::BySize, the search's view) against the
// segment index, without a session
long long sgseek_segment_list(const char* querydb, const char* index, const char* keys, const char* weights,
                                long long top, long long capacity, long long* qkeys, long long* targets)
{
    std::lock_guard<std::mutex> lock(sessions);
    try {
        openerror.clear();
        auto view = QueryView::BySize(querydb);
        if(!view->Ok()) { openerror = view->Reason(); return -1; }
        SegmentSearchOptions options;
        options.view = view; options.index = index; options.keys = keys; options.weights = weights? weights: "";
        options.top = (size_t)top;
        CandidateList list;
        if(!RunSegmentSearch(options, list, &openerror)) return -1;
        if((long long)list.size() > capacity) {
            openerror = std::to_string(list.size()) + " queries, room for " + std::to_string(capacity);
            return -1;
        }
        for(size_t q = 0; q < list.size(); q++) {
            qkeys[q] = list[q].first;
            for(long long i = 0; i < top; i++)
                targets[q * top + i] = i < (long long)list[q].second.size()? (long long)list[q].second[i]: -1;
        }
        return (long long)list.size();
    } catch(std::exception const& ex) { openerror = ex.what(); }
    catch(...) { openerror = "an unknown exception"; }
    return -1;
}

// a structure database without 3Di (WriteStructureDB) from n inputs (one directory, or structure files), on threads,
// without a session; counts (optional, 5): files, unreadable, too short, not protein, entries.
long long sgseek_structure_db(const char* const* inputs, long long n, const char* out, int threads, long long* counts)
{
    std::lock_guard<std::mutex> lock(sessions);
    try {
        openerror.clear();
        std::vector<std::string> given(inputs, inputs + std::max(n, 0LL));
        StructureDBCounts c;
        const long long written = WriteStructureDB(given, out, threads, &c, &openerror);
        if(counts) { counts[0] = c.files; counts[1] = c.incorrect; counts[2] = c.tooshort; counts[3] = c.notprotein; counts[4] = c.entries; }
        return written;
    } catch(std::exception const& ex) { openerror = ex.what(); }
    catch(...) { openerror = "an unknown exception"; }
    return -1;
}

// the sequence bypass's prefilter by our scan (RunAaScan), without a session; seconds (optional): wall, load, profiles,
// scans, gate wait. nq, or -1 with the reason in sgseek_error(nullptr)
long long sgseek_aa_scan(const char* tokens, const unsigned char* letters, const long long* offsets, long long nq,
                           long long maxseqs, int cut, long long* counts, int* entries, float* scores, double* seconds)
{
    std::lock_guard<std::mutex> lock(sessions);
    const auto began = std::chrono::steady_clock::now();
    try {
        openerror.clear();
        const long long n = RunAaScan(tokens, letters, offsets, nq, maxseqs, cut, counts, entries, scores,
                                      seconds? seconds + 1: nullptr, &openerror);
        if(seconds) *seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
        return n;
    } catch(std::exception const& ex) { openerror = ex.what(); }
    catch(...) { openerror = "an unknown exception"; }
    return -1;
}

// RunAaScan in parts: tokens loaded once, then batches.
void* sgseek_aa_scan_open(const char* tokens, double* seconds)
{
    try {
        scanerror.clear();
        return AaScanOpen(tokens, seconds, &scanerror);
    } catch(std::exception const& ex) { scanerror = ex.what(); }
    catch(...) { scanerror = "an unknown exception"; }
    return nullptr;
}

// a batch of nq queries against the handle's tokens; seconds (optional): wall, profiles, scans, gate wait. nq, or -1
long long sgseek_aa_scan_batch(void* h, const unsigned char* letters, const long long* offsets, long long nq,
                                 long long maxseqs, int cut, long long* counts, int* entries, float* scores,
                                 double* seconds)
{
    const auto began = std::chrono::steady_clock::now();
    try {
        scanerror.clear();
        const long long n = AaScanRun(static_cast<AaScanIndex*>(h), letters, offsets, nq, maxseqs, cut, counts, entries,
                                      scores, seconds? seconds + 1: nullptr, &scanerror);
        if(seconds) *seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
        return n;
    } catch(std::exception const& ex) { scanerror = ex.what(); }
    catch(...) { scanerror = "an unknown exception"; }
    return -1;
}

void sgseek_aa_scan_close(void* h) { AaScanClose(static_cast<AaScanIndex*>(h)); }

const char* sgseek_aa_scan_error() { return scanerror.c_str(); }

// holds sgseek_seq_align's databases open until sgseek_seq_align_release; 0, or -1 (sgseek_error(nullptr))
int sgseek_seq_align_hold(const char* query, const char* target)
{
    std::lock_guard<std::mutex> lock(sessions);
    try {
        openerror.clear();
        return SeqAlignHold(query, target, &openerror)? 0: -1;
    } catch(std::exception const& ex) { openerror = ex.what(); }
    catch(...) { openerror = "an unknown exception"; }
    return -1;
}

void sgseek_seq_align_release()
{
    std::lock_guard<std::mutex> lock(sessions);
    SeqAlignRelease();
}

// closes (1) or opens (0) the scan gate; 0
int sgseek_scan_gate(int closed)
{
    ScanGate(closed != 0);
    return 0;
}

// codes and masks n target entries (AaTokens) into codes at the same offsets; the number of residues masked
long long sgseek_aa_tokens(const unsigned char* letters, const long long* offsets, long long n, unsigned char* codes)
{
    return AaTokens(letters, offsets, n, codes);
}

// for the tests: AaScore's tables, bias, mask and statistics, or MMseqs2's with reference 1 (AaReference). 0, or -1
// when the reference has no BLOSUM62
int sgseek_aa_tables(int reference, unsigned char* code, short* blosum, double* background, double* ratio)
{
    if(reference) return AaReferenceTables(code, blosum, background, ratio)? 0: -1;
    std::copy(aascore::kCode, aascore::kCode + 256, code);
    for(int a = 0; a < aascore::kAlphabet; a++) {
        background[a] = aascore::kBackground[a];
        for(int b = 0; b < aascore::kAlphabet; b++) {
            blosum[a * aascore::kAlphabet + b] = aascore::kBlosum62[a][b];
            ratio[a * aascore::kAlphabet + b] = aascore::kRatio[a][b];
        }
    }
    return 0;
}

int sgseek_aa_bias(int reference, const unsigned char* codes, int n, float* bias)
{
    if(reference) return AaReferenceBias(codes, n, bias)? 0: -1;
    aascore::LocalBias(codes, n, bias);
    return 0;
}

int sgseek_aa_mask(int reference, const char* letters, int n, unsigned char* codes)
{
    if(reference) return AaReferenceMask(letters, n, codes)? 0: -1;
    aascore::Codes(reinterpret_cast<const unsigned char*>(letters), (size_t)n, codes);
    aascore::Mask(codes, n, reinterpret_cast<const unsigned char*>(letters));
    return 0;
}

int sgseek_aa_stats(int reference, const double* scores, const double* qlens, long long n, long long dbresidues,
                      double* evalue, double* bits)
{
    if(reference) return AaReferenceStats(scores, qlens, n, dbresidues, evalue, bits)? 0: -1;
    for(long long i = 0; i < n; i++) {
        evalue[i] = aascore::Evalue(scores[i], qlens[i], (double)dbresidues);
        bits[i] = aascore::BitScore(scores[i]);
    }
    return 0;
}

void sgseek_close(void* h)
{
    ScanGate(false);// open before taking the lock: a scan waiting at the gate may hold it
    std::lock_guard<std::mutex> lock(sessions);
    Session* session = static_cast<Session*>(h);
    if(!session || session != current) return;
    // its word indexes outlive it, alone
    for(WordsHandle* w: session->words) w->session = nullptr;
    delete session;
    current = nullptr;
}

}// extern "C"
