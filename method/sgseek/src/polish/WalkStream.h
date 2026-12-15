/* Header-only; the device side is the * caller's (sgseek.cpp RunGraphWalk). * */
#ifndef __WalkStream_h__
#define __WalkStream_h__

#include <cstddef>
#include <deque>
#include <functional>
#include <unordered_map>
#include <utility>
#include <vector>

// One query's round: its picks (WalkQuery::Pick's, in their order).
struct WalkRound { size_t query; std::vector<int> picks; };
// Rounds aligned together: their pairs one list, one coarse alignment, about one pairset.
struct WalkItem { size_t id = 0; std::vector<WalkRound> rounds; };

// The walk's shape
struct WalkStreamShape {
    size_t capacity = 1, length = 0, window = 2;
    std::function<size_t(size_t)> lengthof;
};

// The walk to its end over queries [0, n)
inline size_t WalkStream(size_t n, const WalkStreamShape& shape, const std::function<std::vector<int>(size_t)>& pick,
                         const std::function<void(WalkItem&&)>& issue, const std::function<std::vector<size_t>()>& await)
{
    std::deque<WalkRound> pending;
    std::unordered_map<size_t, std::vector<size_t>> inflight;  // item -> its queries
    std::vector<size_t> ready(n);
    for(size_t q = 0; q < n; q++) ready[q] = q;
    size_t issued = 0;
    for(;;) {
        for(size_t q: ready) {
            std::vector<int> picks = pick(q);
            if(!picks.empty()) pending.push_back({q, std::move(picks)});
        }
        ready.clear();
        // whole items go at once; the rest when the device would otherwise run short
        for(;;) {
            size_t take = 0, length = 0;
            while(take < pending.size() && take < shape.capacity) {
                const size_t l = shape.lengthof? shape.lengthof(pending[take].query): 0;
                if(take && shape.length && shape.length < length + l) break;
                length += l;
                take++;
            }
            const bool full = take < pending.size() || take == shape.capacity;
            if(!take || (!full && inflight.size() >= shape.window)) break;
            WalkItem item;
            item.id = issued++;
            std::vector<size_t>& queries = inflight[item.id];
            for(size_t k = 0; k < take; k++) {
                queries.push_back(pending.front().query);
                item.rounds.push_back(std::move(pending.front()));
                pending.pop_front();
            }
            issue(std::move(item));
        }
        if(inflight.empty()) break;  // nothing pending either: every query is done
        for(size_t id: await()) {
            auto it = inflight.find(id);
            if(it == inflight.end()) continue;
            ready.insert(ready.end(), it->second.begin(), it->second.end());
            inflight.erase(it);
        }
    }
    return issued;
}

#endif// __WalkStream_h__
