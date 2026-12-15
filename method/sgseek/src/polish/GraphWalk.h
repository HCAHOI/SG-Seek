/* --graph-walk */
#ifndef __GraphWalk_h__
#define __GraphWalk_h__

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <queue>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

// The graph: ptr[nodes + 1], dst (both directions, as the index build writes them), and each node's key in the
// representatives' database (-1: a name the database lacks; never picked).
struct WalkGraph {
    std::vector<int64_t> ptr;
    std::vector<int32_t> dst;
    std::vector<int64_t> keyof;
    std::vector<int32_t> nodeofkey;  // key -> node, -1 for none
    std::vector<uint8_t> aligned;
    void Index() {
        int64_t most = -1;
        for(int64_t k: keyof) most = k > most? k: most;
        nodeofkey.assign((size_t)(most + 1), -1);
        for(size_t n = 0; n < keyof.size(); ++n) if(keyof[n] >= 0) nodeofkey[(size_t)keyof[n]] = (int32_t)n;
    }
    int Node(unsigned long long key) const { return key < nodeofkey.size()? nodeofkey[key]: -1; }
};

// --graph-walk-scored
struct WalkScoring {
    std::function<double(int node, int64_t edge, double tm)> key;
};

// One scored round of one query
struct PickStats { size_t pool_before = 0, pool_added = 0, drawn = 0, unscored = 0, unexpanded = 0; };

// One query: run.walk's arena of (-TM_avg, node) (TM_avg as the JSON prints it),
// the nodes seen (aligned or picked) and the alignments spent.
class WalkQuery {
public:
    // A node the query has aligned: pushed at its TM_avg.
    void Push(int node, double tm) { queue_.emplace(tm, node); }
    // A node of the first pass's: seen, and pushed.
    void Start(int node, double tm) { seen_.insert(node); Push(node, tm); }
    // Scored: as Push, and at tm > 0 the node admits its neighbours to the pool.
    void Push(const WalkGraph& g, int node, double tm, const WalkScoring& s) {
        Push(node, tm);
        if(tm > 0) Admit(g, node, tm, s);
    }
    // Scored: as Start; the node admits its neighbours at the first PickScored, once every first-pass node is seen, in
    // the queue's order (the highest TM first, ties the lowest node).
    void StartScored(int node, double tm) { Start(node, tm); starts_.emplace_back(tm, node); }
    size_t Spent() const { return spent_; }
    // The pool's size: the nodes admitted and not drawn.
    size_t Pooled() const { return pooled_.size(); }
    // One round's picks: while room is left, the next best aligned node is expanded (WIDTH a round, and more while none
    // of their neighbours is new) and its unseen neighbours taken in the graph's order.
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

    std::vector<int> PickScored(const WalkGraph& g, size_t budget, size_t width, size_t* keyless, const WalkScoring& s,
                                PickStats* stats, std::vector<double>* keys = nullptr) {
        if(!starts_.empty()) {
            std::sort(starts_.begin(), starts_.end(), [](const std::pair<double,int>& a, const std::pair<double,int>& b) {
                return Order()(b, a);
            });
            for(const auto& start: starts_) if(start.first > 0) Admit(g, start.second, start.first, s);
            starts_.clear();
        }
        const size_t room = budget > spent_? budget - spent_: 0;
        size_t expanded = 0, added = 0;
        while(!queue_.empty() && added < room && (expanded < width || added == 0)) {
            const double tm = queue_.top().first;
            const int u = queue_.top().second;
            queue_.pop();
            expanded++;
            expanded_.insert(u);
            for(int64_t e = g.ptr[u]; e < g.ptr[u + 1]; ++e) {
                const int c = g.dst[e];
                if(added < room && seen_.insert(c).second) {
                    if(g.keyof[c] < 0) { if(keyless) ++*keyless; continue; }
                    added++;
                    if(!pooled_.count(c)) Enter(c, s.key(c, e, tm));
                }
            }
        }
        const size_t k = queue_.empty() && added == 0? std::min(room, pooled_.size()): added;
        PickStats round;
        round.pool_before = pooled_.size();
        round.pool_added = admitted_ - reported_;
        reported_ = admitted_;
        std::vector<int> chosen;
        if(keys) keys->clear();
        while(chosen.size() < k && !pool_.empty()) {
            const Candidate top = pool_.top();
            pool_.pop();
            auto at = pooled_.find(top.node);
            if(at == pooled_.end() || at->second != top.key) continue;  // drawn, or re-keyed higher since
            pooled_.erase(at);
            seen_.insert(top.node);
            chosen.push_back(top.node);
            if(keys) keys->push_back(top.key);
            round.unscored += std::isinf(top.key);
            bool reached = false;
            for(int64_t e = g.ptr[top.node]; e < g.ptr[top.node + 1] && !reached; ++e) reached = expanded_.count(g.dst[e]);
            round.unexpanded += !reached;
        }
        round.drawn = chosen.size();
        if(stats) *stats = round;
        spent_ += chosen.size();
        return chosen;
    }
private:
    friend struct GraphWalkCheck;  // tests/native/graph_walk_check.cpp
    // the top is run.walk's heappop: the highest TM, ties the lowest node
    struct Order {
        bool operator()(const std::pair<double,int>& a, const std::pair<double,int>& b) const {
            return a.first != b.first? a.first < b.first: a.second > b.second;
        }
    };
    struct Candidate { double key; int node; };
    // the top is the highest key, ties the lowest node id
    struct PoolOrder {
        bool operator()(const Candidate& a, const Candidate& b) const {
            return a.key != b.key? a.key < b.key: a.node > b.node;
        }
    };
    // a node into the pool at key
    void Enter(int c, double key) {
        pooled_.emplace(c, key);
        admitted_++;
        pool_.push({key, c});
    }
    // node's keyed neighbours into the pool: one neither seen nor pooled enters, one in the pool takes the greater of
    // its keys (the heap's older entry is passed over when drawn)
    void Admit(const WalkGraph& g, int node, double tm, const WalkScoring& s) {
        for(int64_t e = g.ptr[node]; e < g.ptr[node + 1]; ++e) {
            const int c = g.dst[e];
            if(g.keyof[c] < 0) continue;
            auto at = pooled_.find(c);
            if(at == pooled_.end()) { if(!seen_.count(c)) Enter(c, s.key(c, e, tm)); continue; }
            const double key = s.key(c, e, tm);
            if(at->second < key) { at->second = key; pool_.push({key, c}); }
        }
    }
    std::priority_queue<std::pair<double,int>, std::vector<std::pair<double,int>>, Order> queue_;
    std::unordered_set<int> seen_;
    size_t spent_ = 0;
    // scored only
    std::priority_queue<Candidate, std::vector<Candidate>, PoolOrder> pool_;
    std::unordered_map<int, double> pooled_;    // the pool: each node admitted and not drawn, at its best key
    std::unordered_set<int> expanded_;          // the nodes the rounds expanded
    std::vector<std::pair<double,int>> starts_;  // the first pass's nodes, not yet admitting
    size_t admitted_ = 0, reported_ = 0;         // nodes admitted ever; as of the last round
};

// The search graph from the index's cache beside graph.npz (graph.beam/, scripts/index_caches.py: ptr.npy int64,
// dst.npy int32) and keys, its map from node to the key of the representatives' database.
bool LoadWalkGraph(const std::string& dir, const std::string& keys, WalkGraph& graph, std::string* reason);

// --graph-walk-scored=graph: each edge's kind from the cache beside it (graph.beam/aligned.npy, uint8 per edge of dst,
// scripts/edge_kinds.py) into graph.aligned. False with reason on failure.
bool LoadEdgeKinds(const std::string& dir, WalkGraph& graph, std::string* reason);

// --rank-graded=<dir>: names.txt (one structure id a node), ptr.npy int64 (nodes + 1), dst.npy int32, w.npy float32
// (the index's clu/graded, algorithms.sgseek.index.graded_edges) into edges. False with reason on failure.
struct GradedEdges;
bool LoadGradedEdges(const std::string& dir, GradedEdges& edges, std::string* reason);

#endif// __GraphWalk_h__
