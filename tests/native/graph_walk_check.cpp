// The graph walk's per-query state (method/sgseek/src/polish/GraphWalk.h), header-only, checked without the GPU:
// (i) the default Pick is today's (ReferencePick, a verbatim copy of the walk before --graph-walk-scored) on random
// graphs; (ii) PickScored counts today's count from the same state with the same expansion, draws the pool's best, each
// node admitted once at its best key, ties the lowest node id, the unscored last; the end rule: with no unexpanded node
// and nothing counted, min(room, pool); (iii) the pool is filled at push time: a neighbour of an above-threshold node
// the walk never expands is drawn in round 1, one of a node pushed at 0.0 never.
#include "polish/GraphWalk.h"

#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <tuple>

static int failures = 0;
#define CHECK(cond, ...) do { if(!(cond)) { failures++; fprintf(stderr, "FAIL %s:%d: %s: ", __FILE__, __LINE__, #cond); \
    fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); } } while(0)

// The walk this check is a reference for, verbatim but for the name
class ReferenceWalk {
public:
    void Push(int node, double tm) { queue_.emplace(tm, node); }
    void Start(int node, double tm) { seen_.insert(node); Push(node, tm); }
    size_t Spent() const { return spent_; }
    std::vector<int> Pick(const WalkGraph& g, size_t budget, size_t width, size_t* keyless = nullptr) {
        std::vector<int> chosen;
        const size_t room = budget > spent_? budget - spent_: 0;
        size_t expanded = 0;
        while(!queue_.empty() && chosen.size() < room && (expanded < width || chosen.empty())) {
            const int u = queue_.top().second;
            queue_.pop();
            expanded++;
            for(int64_t e = g.ptr[u]; e < g.ptr[u + 1]; ++e) {
                const int c = g.dst[e];
                if(chosen.size() < room && seen_.insert(c).second) {
                    if(g.keyof[c] < 0) { if(keyless) ++*keyless; continue; }
                    chosen.push_back(c);
                }
            }
        }
        spent_ += chosen.size();
        return chosen;
    }
private:
    struct Order {
        bool operator()(const std::pair<double,int>& a, const std::pair<double,int>& b) const {
            return a.first != b.first? a.first < b.first: a.second > b.second;
        }
    };
    std::priority_queue<std::pair<double,int>, std::vector<std::pair<double,int>>, Order> queue_;
    std::unordered_set<int> seen_;
    size_t spent_ = 0;
};

// the walk's private state, for the checks
struct GraphWalkCheck {
    static size_t Queue(const WalkQuery& w) { return w.queue_.size(); }
    static std::pair<double,int> Top(const WalkQuery& w) { return w.queue_.empty()? std::make_pair(-1.0, -1): w.queue_.top(); }
    static size_t Admitted(const WalkQuery& w) { return w.admitted_; }
    // the pool's live candidates (not drawn, at their current key), best first: (key, node)
    static std::vector<std::pair<double, int>> Pool(const WalkQuery& w) {
        auto pool = w.pool_;
        std::vector<std::pair<double, int>> out;
        for(; !pool.empty(); pool.pop()) {
            auto at = w.pooled_.find(pool.top().node);
            if(at != w.pooled_.end() && at->second == pool.top().key) out.emplace_back(pool.top().key, pool.top().node);
        }
        return out;
    }
};

// A random undirected graph in CSR (both directions, as the index build writes it), some nodes keyless
static WalkGraph RandomGraph(std::mt19937& rng, int nodes, int degree)
{
    std::vector<std::set<int>> adj(nodes);
    std::uniform_int_distribution<int> pick(0, nodes - 1);
    for(int u = 0; u < nodes; u++)
        for(int d = 0; d < degree; d++) { const int v = pick(rng); if(v != u) { adj[u].insert(v); adj[v].insert(u); } }
    WalkGraph g;
    g.ptr.push_back(0);
    for(int u = 0; u < nodes; u++) {
        std::vector<int> row(adj[u].begin(), adj[u].end());
        std::shuffle(row.begin(), row.end(), rng);  // the graph's order is not the node order
        for(int v: row) g.dst.push_back(v);
        g.ptr.push_back((int64_t)g.dst.size());
    }
    std::uniform_real_distribution<double> unit(0, 1);
    for(int u = 0; u < nodes; u++) g.keyof.push_back(unit(rng) < 0.05? -1: 1000 + u);
    g.Index();
    return g;
}

// (i) the default Pick is the reference's, round by round, with the same pushes between rounds
static void DefaultIsToday(int trials)
{
    std::mt19937 rng(7);
    for(int trial = 0; trial < trials; trial++) {
        const int nodes = 50 + (int)(rng() % 400);
        const WalkGraph g = RandomGraph(rng, nodes, 1 + (int)(rng() % 8));
        const size_t budget = 1 + rng() % 300, width = 1 + rng() % 10;
        WalkQuery walk;
        ReferenceWalk ref;
        std::uniform_real_distribution<double> unit(0, 1);
        const int starts = 1 + (int)(rng() % 20);
        for(int s = 0; s < starts; s++) {
            const int node = (int)(rng() % nodes);
            const double tm = unit(rng) < 0.3? 0.0: unit(rng);
            walk.Start(node, tm); ref.Start(node, tm);
        }
        size_t k1 = 0, k2 = 0;
        for(int round = 0; round < 1000; round++) {
            const std::vector<int> a = walk.Pick(g, budget, width, &k1), b = ref.Pick(g, budget, width, &k2);
            CHECK(a == b, "trial %d round %d: %zu picks against %zu", trial, round, a.size(), b.size());
            if(a != b || a.empty()) break;
            for(int c: a) { const double tm = unit(rng) < 0.5? 0.0: unit(rng); walk.Push(c, tm); ref.Push(c, tm); }
        }
        CHECK(walk.Spent() == ref.Spent() && k1 == k2, "trial %d: spent %zu/%zu keyless %zu/%zu", trial, walk.Spent(),
              ref.Spent(), k1, k2);
    }
}

// (ii) scored: k and the expansion are today's from the same state (a copy), but for the end rule's round (today's
// finds nothing and no node is left to expand: min(room, pool)); the draw is the pool's best in order (ties the lowest
// node id), no node is admitted or drawn twice, the unscored come last
static void ScoredCountsAndDraws(int trials)
{
    std::mt19937 rng(11);
    const double inf = std::numeric_limits<double>::infinity();
    for(int trial = 0; trial < trials; trial++) {
        const int nodes = 50 + (int)(rng() % 400);
        const WalkGraph g = RandomGraph(rng, nodes, 1 + (int)(rng() % 8));
        const size_t budget = 1 + rng() % 300, width = 1 + rng() % 10;
        std::uniform_real_distribution<double> unit(0, 1);
        // keys: a few distinct values (ties), some nodes unscored
        std::vector<double> keys(nodes);
        for(double& k: keys) k = unit(rng) < 0.1? -inf: (double)(rng() % 7);
        WalkScoring scoring{[&keys](int node, int64_t, double) { return keys[node]; }};
        WalkQuery walk;
        std::set<int> started, drawn;
        const int starts = 1 + (int)(rng() % 20);
        for(int s = 0; s < starts; s++) {
            const int node = (int)(rng() % nodes);
            const double tm = unit(rng) < 0.3? 0.0: unit(rng);
            walk.StartScored(node, tm);
            started.insert(node);
        }
        size_t keyless = 0, drawntotal = 0;
        for(int round = 0; round < 1000; round++) {
            // today's count from the same queue and seen nodes (a copy; the pool leaves both untouched)
            WalkQuery before = walk;
            size_t refkeyless = keyless;
            const std::vector<int> counted = before.Pick(g, budget, width, &refkeyless);
            PickStats stats;
            std::vector<double> drawnkeys;
            const std::vector<int> picks = walk.PickScored(g, budget, width, &keyless, scoring, &stats, &drawnkeys);
            const size_t room = budget - before.Spent() + counted.size();
            const size_t k = counted.empty() && GraphWalkCheck::Queue(before) == 0? std::min(room, stats.pool_before): counted.size();
            CHECK(picks.size() == k, "trial %d round %d: k %zu against %zu (today's %zu)", trial, round, picks.size(), k,
                  counted.size());
            CHECK(keyless == refkeyless, "trial %d round %d: keyless", trial, round);
            CHECK(GraphWalkCheck::Queue(walk) == GraphWalkCheck::Queue(before) &&
                  GraphWalkCheck::Top(walk) == GraphWalkCheck::Top(before), "trial %d round %d: expansion differs", trial, round);
            CHECK(stats.drawn == picks.size() && drawnkeys.size() == picks.size(), "trial %d round %d: drawn", trial, round);
            // the draw's (key, node) order, and nothing left in the pool better than the last drawn
            for(size_t i = 0; i < picks.size(); i++) {
                CHECK(drawnkeys[i] == keys[picks[i]], "trial %d round %d: key", trial, round);
                if(i) CHECK(keys[picks[i]] < keys[picks[i - 1]] || (keys[picks[i]] == keys[picks[i - 1]] && picks[i] > picks[i - 1]),
                            "trial %d round %d: draw out of order", trial, round);
            }
            size_t unscored = 0;
            for(int c: picks) {
                unscored += std::isinf(keys[c]);
                CHECK(!started.count(c) && drawn.insert(c).second, "trial %d round %d: node %d aligned twice", trial, round, c);
                CHECK(g.keyof[c] >= 0, "trial %d: keyless node %d drawn", trial, c);
            }
            CHECK(unscored == stats.unscored, "trial %d round %d: unscored %zu against %zu", trial, round, unscored, stats.unscored);
            const auto pool = GraphWalkCheck::Pool(walk);
            CHECK(pool.size() == walk.Pooled(), "trial %d round %d: the pool's live entries", trial, round);
            if(!picks.empty() && !pool.empty())
                CHECK(pool.front().first < keys[picks.back()] || (pool.front().first == keys[picks.back()] &&
                      pool.front().second > picks.back()), "trial %d round %d: a better candidate left", trial, round);
            drawntotal += picks.size();
            CHECK(GraphWalkCheck::Admitted(walk) == drawntotal + walk.Pooled(), "trial %d round %d: pool_left", trial, round);
            if(picks.empty()) break;
            for(int c: picks) walk.Push(g, c, unit(rng) < 0.5? 0.0: unit(rng), scoring);
        }
        CHECK(walk.Spent() == drawntotal && walk.Spent() <= budget, "trial %d: spent %zu", trial, walk.Spent());
    }
}

// ties: equal keys are drawn lowest node first
static void TiesByNode()
{
    // 0 (tm 0.5) -> 3, 2; 1 (tm 0.9) -> 5, 4; all keys equal
    WalkGraph g;
    g.ptr = {0, 2, 4, 5, 6, 7, 8};
    g.dst = {3, 2, 5, 4, 0, 0, 1, 1};
    g.keyof = {10, 11, 12, 13, 14, 15};
    g.Index();
    WalkScoring scoring{[](int, int64_t, double) { return 1.0; }};
    WalkQuery walk;
    walk.StartScored(0, 0.5);
    walk.StartScored(1, 0.9);
    PickStats stats;
    const std::vector<int> picks = walk.PickScored(g, 100, 8, nullptr, scoring, &stats);
    CHECK((picks == std::vector<int>{2, 3, 4, 5}), "ties: %d %d %d %d", picks.size() > 0? picks[0]: -1,
          picks.size() > 1? picks[1]: -1, picks.size() > 2? picks[2]: -1, picks.size() > 3? picks[3]: -1);
}

// a parent-dependent key (the graph source's: the parent's TM): a candidate takes its best parent's key, is drawn once
// at it, and its older entry is passed over
static void BestParentKey()
{
    // 0 - 2, 0 - 4, 1 - 2, 1 - 3
    WalkGraph g;
    g.ptr = {0, 2, 4, 6, 7, 8};
    g.dst = {2, 4, 2, 3, 0, 1, 1, 0};
    g.keyof = {10, 11, 12, 13, 14};
    g.Index();
    WalkScoring scoring{[](int, int64_t, double tm) { return tm; }};
    WalkQuery walk;
    walk.Push(g, 0, 0.4, scoring);
    walk.Push(g, 1, 0.8, scoring);
    CHECK(walk.Pooled() == 3 && GraphWalkCheck::Admitted(walk) == 3, "best parent: pooled %zu", walk.Pooled());
    PickStats stats;
    std::vector<double> keys;
    const std::vector<int> picks = walk.PickScored(g, 100, 8, nullptr, scoring, &stats, &keys);
    CHECK((picks == std::vector<int>{2, 3, 4}) && (keys == std::vector<double>{0.8, 0.8, 0.4}),
          "best parent: %zu picks", picks.size());
    CHECK(walk.Pooled() == 0 && walk.PickScored(g, 100, 8, nullptr, scoring, &stats).empty(), "best parent: the end");
}

// the end rule: when the expansions leave no node and count nothing, the round takes min(room, pool); the walk ends with
// both empty, leftovers recorded. 0 (tm .9) - 1, 2; 3 (tm .5) - 4, 5, 6; width 1; 4, 5, 6 keyed above 1, 2.
static void EndRule()
{
    WalkGraph g;
    g.ptr = {0, 2, 3, 4, 7, 8, 9, 10};
    g.dst = {1, 2, 0, 0, 4, 5, 6, 3, 3, 3};
    g.keyof = {10, 11, 12, 13, 14, 15, 16};
    g.Index();
    WalkScoring scoring{[](int node, int64_t, double) { return node >= 4? 10.0 - node: 1.0; }};
    for(size_t budget: {100, 4}) {
        WalkQuery walk;
        walk.StartScored(0, 0.9);
        walk.StartScored(3, 0.5);
        PickStats stats;
        // round 1: 0 expanded, k = 2 (1, 2), the pool's best two drawn: 4, 5
        CHECK((walk.PickScored(g, budget, 1, nullptr, scoring, &stats) == std::vector<int>{4, 5}), "end: round 1");
        walk.Push(g, 4, 0.0, scoring); walk.Push(g, 5, 0.0, scoring);
        // round 2: 3 expanded, k = 1 (6), drawn: 6
        CHECK((walk.PickScored(g, budget, 1, nullptr, scoring, &stats) == std::vector<int>{6}), "end: round 2");
        walk.Push(g, 6, 0.0, scoring);
        // round 3: 4, 5, 6 expanded, nothing counted, the queue empty: min(room, pool) of 1, 2
        const std::vector<int> last = walk.PickScored(g, budget, 1, nullptr, scoring, &stats);
        CHECK(last == (budget == 100? std::vector<int>{1, 2}: std::vector<int>{1}), "end: round 3 at budget %zu: %zu",
              budget, last.size());
        CHECK(walk.Spent() == (budget == 100? 5u: 4u) && walk.Pooled() == (budget == 100? 0u: 1u), "end: spent");
        CHECK(walk.PickScored(g, budget, 1, nullptr, scoring, &stats).empty(), "end: the walk ends");
    }
}

// (iii) the fill at push time: a star whose hub's leaves fill the round's room, and a second above-threshold node off
// the hub whose one neighbour has the highest key. Expansions alone never reach it; the push-time pool draws it in
// round 1. Pushed at 0.0 that node pools nothing.
static void PushTimeFill()
{
    const int leaves = 100, hub = 0, side = leaves + 1, far = leaves + 2;
    WalkGraph g;
    std::vector<std::vector<int>> adj(leaves + 3);
    for(int l = 1; l <= leaves; l++) { adj[hub].push_back(l); adj[l].push_back(hub); }
    adj[side].push_back(far); adj[far].push_back(side);
    g.ptr.push_back(0);
    for(const auto& row: adj) { for(int v: row) g.dst.push_back(v); g.ptr.push_back((int64_t)g.dst.size()); }
    for(int n = 0; n < leaves + 3; n++) g.keyof.push_back(n);
    g.Index();
    auto key = [far](int node, int64_t, double) { return node == far? 100.0: (double)node / 1000; };
    for(int variant = 0; variant < 2; variant++) {
        // 0: side above the threshold; 1: side at 0.0
        WalkScoring scoring{key};
        WalkQuery walk;
        walk.StartScored(hub, 0.9);
        walk.StartScored(side, variant == 0? 0.5: 0.0);
        PickStats stats;
        const std::vector<int> picks = walk.PickScored(g, 50, 8, nullptr, scoring, &stats);
        const bool reached = std::find(picks.begin(), picks.end(), far) != picks.end();
        CHECK(picks.size() == 50, "fill %d: k %zu, the room 50 (the hub's leaves)", variant, picks.size());
        CHECK(reached == (variant != 1), "fill %d: the far node %s", variant, reached? "drawn": "not drawn");
        CHECK(stats.unexpanded == (variant != 1? 1u: 0u), "fill %d: drawn_from_unexpanded %zu", variant, stats.unexpanded);
        CHECK(stats.pool_before == (variant != 1? 101u: 100u) && walk.Pooled() == stats.pool_before - 50,
              "fill %d: pool %zu, left %zu", variant, stats.pool_before, walk.Pooled());
        // the room is spent: the side node is never expanded, the walk ends
        CHECK(walk.PickScored(g, 50, 8, nullptr, scoring, &stats).empty() && walk.Spent() == 50, "fill %d: spent", variant);
    }
    // the default walk never takes the far node within the room
    WalkQuery today;
    today.Start(hub, 0.9);
    today.Start(side, 0.5);
    const std::vector<int> picks = today.Pick(g, 50, 8);
    CHECK(std::find(picks.begin(), picks.end(), far) == picks.end() && picks.size() == 50, "today's walk reaches far");
    // a push above the threshold pools the node's unseen neighbours, one at 0.0 nothing
    WalkScoring plain{key};
    WalkQuery pushed;
    pushed.Push(g, side, 0.4, plain);
    CHECK(pushed.Pooled() == 1, "push at 0.4 pools %zu", pushed.Pooled());
    WalkQuery zero;
    zero.Push(g, side, 0.0, plain);
    CHECK(zero.Pooled() == 0, "push at 0.0 pools %zu", zero.Pooled());
}

int main()
{
    DefaultIsToday(200);
    ScoredCountsAndDraws(200);
    TiesByNode();
    BestParentKey();
    EndRule();
    PushTimeFill();
    if(failures) { fprintf(stderr, "%d failures\n", failures); return 1; }
    printf("graph walk: ok\n");
    return 0;
}
