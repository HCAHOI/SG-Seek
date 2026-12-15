// The streamed walk (method/sgseek/src/polish/WalkStream.h, --graph-walk-stream=1) against the walk with the round
// barrier (sgseek.cpp RunGraphWalk's rounds): on random graphs with a TM-score a function of the pair, items completed
// in a random order, every query's picks are the barrier walk's, in the same order, by Pick and (--graph-walk-scored) by
// PickScored with a random key a candidate; and the pieces the device side adds to the hit collector, the pair mask and
// the starts (header-only). Exit 0 when every check holds.
#include "polish/GraphWalk.h"
#include "polish/WalkStream.h"
#include "libgenp/gproc/HitCollector.h"
#include "libgenp/gproc/PairMask.h"
#include "libgenp/gproc/StartTransforms.h"

#include <cstdio>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

static int failures = 0;
#define CHECK(c) do { if(!(c)) { fprintf(stderr, "FAILED line %d: %s\n", __LINE__, #c); failures++; } } while(0)

// a pair's TM_avg: a hash of (query, node) into [0, 1)
static double TM(size_t q, int node)
{
    unsigned long long h = 1469598103934665603ULL ^ (q * 1000003ULL + (unsigned long long)node * 7919ULL);
    h ^= h >> 33; h *= 0xff51afd7ed558ccdULL; h ^= h >> 33;
    return (double)(h % 10000) / 10000.0;
}

// a candidate's key for query q: a hash of (query, node, edge) plus the parent's TM, -inf for one node in eleven (a
// candidate without a score); the edge's key differs between a node's parents, so the pool re-keys
static WalkScoring RandomScoring(size_t q)
{
    WalkScoring s;
    s.key = [q](int node, int64_t edge, double tm) {
        if(node % 11 == 4) return -std::numeric_limits<double>::infinity();
        unsigned long long h = 0x9e3779b97f4a7c15ULL ^ (q * 2654435761ULL + (unsigned long long)node * 40503ULL +
                                                        (unsigned long long)edge * 104729ULL);
        h ^= h >> 31; h *= 0xbf58476d1ce4e5b9ULL; h ^= h >> 29;
        return (double)(h % 1000) / 1000.0 + tm;
    };
    return s;
}

static WalkGraph RandomGraph(std::mt19937& rng, int nodes, int degree)
{
    std::vector<std::set<int>> adj(nodes);
    std::uniform_int_distribution<int> any(0, nodes - 1);
    for(int u = 0; u < nodes; u++)
        for(int k = 0; k < degree; k++) { const int v = any(rng); if(v != u) { adj[u].insert(v); adj[v].insert(u); } }
    WalkGraph g;
    g.ptr.push_back(0);
    for(int u = 0; u < nodes; u++) {
        for(int v: adj[u]) g.dst.push_back(v);
        g.ptr.push_back((int64_t)g.dst.size());
    }
    for(int u = 0; u < nodes; u++) g.keyof.push_back(u % 17 == 5? -1: 1000 + u);  // some nodes without a key
    g.Index();
    return g;
}

// scored: the first pass's nodes through StartScored
static std::vector<WalkQuery> Starts(std::mt19937& rng, const WalkGraph& g, size_t nq, bool scored)
{
    std::vector<WalkQuery> walks(nq);
    std::uniform_int_distribution<int> any(0, (int)g.keyof.size() - 1);
    for(size_t q = 0; q < nq; q++)
        for(int k = 0; k < 5; k++) {
            const int node = any(rng);
            if(scored) walks[q].StartScored(node, TM(q, node));
            else walks[q].Start(node, TM(q, node));
        }
    return walks;
}

// one query's round and a hit's push, as RunGraphWalk's: Pick and Push, or (scorings given) PickScored and the scored Push
struct Walker {
    const WalkGraph& g;
    size_t budget, width;
    const std::vector<WalkScoring>* scorings = nullptr;
    std::vector<int> Pick(WalkQuery& walk, size_t q) const {
        if(!scorings) return walk.Pick(g, budget, width);
        PickStats stats;
        return walk.PickScored(g, budget, width, nullptr, (*scorings)[q], &stats);
    }
    void Push(WalkQuery& walk, size_t q, int node) const {
        if(scorings) walk.Push(g, node, TM(q, node), (*scorings)[q]);
        else walk.Push(node, TM(q, node));
    }
};

// the barrier walk: every query picks, then every pick's hit is pushed, round after round
static std::vector<std::vector<int>> Barrier(const Walker& w, std::vector<WalkQuery> walks)
{
    std::vector<std::vector<int>> picks(walks.size());
    for(;;) {
        std::vector<std::vector<int>> round(walks.size());
        bool any = false;
        for(size_t q = 0; q < walks.size(); q++) {
            round[q] = w.Pick(walks[q], q);
            any = any || !round[q].empty();
        }
        if(!any) break;
        for(size_t q = 0; q < walks.size(); q++)
            for(int node: round[q]) { picks[q].push_back(node); w.Push(walks[q], q, node); }
    }
    return picks;
}

// the streamed walk: items completed a random few at a time in a random order
static std::vector<std::vector<int>> Streamed(const Walker& w, std::vector<WalkQuery> walks, const WalkStreamShape& shape,
                                              std::mt19937& rng, size_t* items, size_t* mostinflight)
{
    std::vector<std::vector<int>> picks(walks.size());
    std::map<size_t, WalkItem> inflight;
    std::vector<int> busy(walks.size(), 0);
    *mostinflight = 0;
    auto pick = [&](size_t q) {
        CHECK(!busy[q]);  // one round in flight a query
        return w.Pick(walks[q], q);
    };
    auto issue = [&](WalkItem&& item) {
        CHECK(!item.rounds.empty() && item.rounds.size() <= shape.capacity);
        for(const WalkRound& round: item.rounds) { CHECK(!busy[round.query]); busy[round.query] = 1; }
        inflight.emplace(item.id, std::move(item));
        *mostinflight = std::max(*mostinflight, inflight.size());
    };
    auto await = [&]() {
        std::vector<size_t> ids;
        for(const auto& entry: inflight) ids.push_back(entry.first);
        std::shuffle(ids.begin(), ids.end(), rng);
        ids.resize(1 + rng() % ids.size());
        for(size_t id: ids) {
            for(const WalkRound& round: inflight.at(id).rounds) {
                // the hits in any order: the queue's order is total
                std::vector<int> nodes = round.picks;
                std::shuffle(nodes.begin(), nodes.end(), rng);
                for(int node: nodes) w.Push(walks[round.query], round.query, node);
                picks[round.query].insert(picks[round.query].end(), round.picks.begin(), round.picks.end());
                busy[round.query] = 0;
            }
            inflight.erase(id);
        }
        return ids;
    };
    *items = WalkStream(walks.size(), shape, pick, issue, await);
    CHECK(inflight.empty());
    return picks;
}

int main()
{
    std::mt19937 rng(7);
    size_t checked = 0;
    size_t scoredchecked = 0;
    for(int trial = 0; trial < 24; trial++) {
        // the second twelve: the scored walk, a random key a query
        const bool scored = trial >= 12;
        const int t = trial % 12;
        const WalkGraph g = RandomGraph(rng, 300 + 100 * t, 3 + t % 5);
        const size_t nq = 1 + (size_t)t * 7, budget = t % 3 == 0? 50: 1000, width = t % 2? 8: 3;
        const std::vector<WalkQuery> walks = Starts(rng, g, nq, scored);
        std::vector<WalkScoring> scorings;
        for(size_t q = 0; q < nq; q++) scorings.push_back(RandomScoring(q));
        const Walker w{g, budget, width, scored? &scorings: nullptr};
        const std::vector<std::vector<int>> barrier = Barrier(w, walks);
        for(size_t capacity: {(size_t)1, (size_t)3, (size_t)25}) {
            for(size_t window: {(size_t)1, (size_t)2, (size_t)4}) {
                WalkStreamShape shape;
                shape.capacity = capacity;
                shape.window = window;
                shape.length = t % 2? 0: 3 * 100;
                shape.lengthof = [](size_t q) { return 50 + 13 * q % 120; };
                size_t items = 0, mostinflight = 0;
                const std::vector<std::vector<int>> streamed = Streamed(w, walks, shape, rng, &items, &mostinflight);
                CHECK(streamed == barrier);
                for(size_t q = 0; q < nq; q++) {
                    CHECK(streamed[q].size() <= budget);
                    CHECK(std::set<int>(streamed[q].begin(), streamed[q].end()).size() == streamed[q].size());
                }
                CHECK(items > 0 || barrier == std::vector<std::vector<int>>(nq));
                checked++;
                scoredchecked += scored;
            }
        }
    }
    // the hit collector: a query's hits drained, the others kept; the pairsets handed and finalised; the listener
    {   HitCollector hits;
        hits.Activate();
        hits.Add("q1", {"r1", 0.5f, 0.5f, 0.5f, 10, 0, 100});
        hits.Add("q2", {"r2", 0.6f, 0.6f, 0.6f, 10, 0, 100});
        hits.Add("q1", {"r3", 0.7f, 0.7f, 0.7f, 10, 0, 100});
        auto drained = hits.Drain({"q1", "q9"});
        CHECK(drained.size() == 1 && drained["q1"].size() == 2 && drained["q1"][1].reference == "r3");
        CHECK(hits.Active());
        int calls = 0;
        hits.Listen([&calls]() { calls++; });
        hits.Hand(); hits.Hand(); hits.Finalise();
        CHECK(hits.Handed() == 2 && hits.Finalised() == 1 && calls == 1 && !hits.Failed());
        hits.Fail();
        CHECK(hits.Failed() && calls == 2);
        hits.Listen(nullptr);
        hits.Finalise();
        CHECK(calls == 2);
        auto rest = hits.Take();
        CHECK(rest.size() == 1 && rest.count("q2") && !hits.Active());
    }
    // the mask: open without a filling, a query's set replaced whole; the starts: a query's dropped
    {   PairMask mask;
        mask.Open();
        CHECK(mask.Active());
        mask.WaitForQueries({"q1"});  // returns: nothing is awaited
        mask.ReplaceQuery("q1", {{"r1", 1}, {"r2", 2}});
        mask.ReplaceQuery("q2", {{"r3", 3}});
        CHECK(mask.SelectReferences({"q1", "q2"})->size() == 3);
        mask.ReplaceQuery("q1", {{"r4", 4}});
        auto refs = mask.SelectReferences({"q1"});
        CHECK(refs->size() == 1 && refs->count("r4"));
        CHECK(mask.KeysFor({"r1", "r4"})->size() == 2);
        mask.ReplaceQuery("q1", {});
        CHECK(mask.SelectReferences({"q1"})->empty());
        StartTransforms starts;
        starts.Activate();
        const float tfm[StartTransforms::NFIELDS] = {1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0};
        starts.Add("q1", "r1", tfm);
        starts.Add("q2", "r3", tfm);
        starts.ClearQuery("q1");
        int n1 = 0, n2 = 0;
        starts.ForQuery("q1", [&n1](const std::string&, const float*) { n1++; });
        starts.ForQuery("q2", [&n2](const std::string&, const float*) { n2++; });
        CHECK(n1 == 0 && n2 == 1);
    }
    printf("%zu streamed walks checked (%zu scored), %d failures\n", checked, scoredchecked, failures);
    return failures != 0;
}
