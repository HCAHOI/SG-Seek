/* Pair mask: restrict a query-set x reference-set dispatch to the * requested (query, reference) pairs. * */
#ifndef __PairMask_h__
#define __PairMask_h__

#include <algorithm>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <utility>
#include <tuple>
#include <memory>
#include <mutex>
#include <condition_variable>
#include <cstdint>

// Pairs are keyed by structure file basename, as they appear at the end of CTalign structure descriptions ("<path>
// Chn:A (M:1)", possibly truncated from the left). Callers stage inputs under unique basenames.
class PairMask {
public:
    using References = std::unordered_set<std::string>;
    class Batch;
    bool Active() const { return active_; }

    void Clear() { active_ = false; expecting_ = finished_ = false; pairs_.clear(); keys_.clear(); }

    // The mask is about to be filled query by query from another thread (Expect), which adds each query's references as
    // they are known (AddQuery) and says when no more will come (Finish)
    void Expect() { std::lock_guard<std::mutex> lock(mutex_); active_ = expecting_ = true; finished_ = false; }
    // Each reference with its database key, kept beside the name for the file list.
    void AddQuery(const std::string& query, const std::vector<std::pair<std::string, unsigned long long>>& references) {
        {   std::lock_guard<std::mutex> lock(mutex_);
            References& set = pairs_[query];
            for(const auto& reference: references) {
                set.insert(reference.first);
                keys_.emplace(reference.first, reference.second);
            }
        }
        filled_.notify_all();
    }
    // --graph-walk-stream
    void Open() { std::lock_guard<std::mutex> lock(mutex_); active_ = true; expecting_ = false; }
    void ReplaceQuery(const std::string& query, const std::vector<std::pair<std::string, unsigned long long>>& references) {
        std::lock_guard<std::mutex> lock(mutex_);
        References& set = pairs_[query];
        set.clear();
        for(const auto& reference: references) {
            set.insert(reference.first);
            keys_.emplace(reference.first, reference.second);
        }
    }
    // The keys of these names, for the names that have one.
    std::shared_ptr<const std::unordered_map<std::string, unsigned long long>> KeysFor(const References& names) const {
        std::lock_guard<std::mutex> lock(mutex_);
        auto keyed = std::make_shared<std::unordered_map<std::string, unsigned long long>>();
        keyed->reserve(names.size());
        for(const std::string& name: names) {
            auto it = keys_.find(name);
            if(it != keys_.end()) keyed->emplace(name, it->second);
        }
        return keyed;
    }
    void Finish() { { std::lock_guard<std::mutex> lock(mutex_); finished_ = true; } filled_.notify_all(); }
    // Block until every key is in the mask or the filling has finished (a query the stage produced no result for stays
    // absent, and the pairset runs without it).
    void WaitForQueries(const std::vector<std::string>& keys) {
        std::unique_lock<std::mutex> lock(mutex_);
        if(!expecting_) return;
        filled_.wait(lock, [&]() {
            if(finished_) return true;
            for(const std::string& key: keys) if(!pairs_.count(key)) return false;
            return true;
        });
    }

    // Block until any query is in the mask or the filling has finished: the coarse alignment has then allocated its
    // device buffers.
    void WaitForAnyQuery() {
        std::unique_lock<std::mutex> lock(mutex_);
        if(!expecting_) return;
        filled_.wait(lock, [&]() { return finished_ || !pairs_.empty(); });
    }

    // Take the pairs from memory, for a caller that produced them itself: query, reference, the reference's database
    // key.
    void Set(const std::vector<std::tuple<std::string,std::string,unsigned long long>>& requested) {
        Clear();
        for(const auto& pair: requested) {
            pairs_[std::get<0>(pair)].insert(std::get<1>(pair));
            keys_.emplace(std::get<1>(pair), std::get<2>(pair));
        }
        active_ = !pairs_.empty();
    }

    // Basename of the structure file named in a description.
    static std::string Key(const char* description) {
        std::string desc(description? description: "");
        std::string::size_type pos = desc.rfind(" Chn:");
        if(pos == std::string::npos) pos = desc.rfind(" (M:");
        if(pos != std::string::npos) desc.erase(pos);
        pos = desc.find_last_of("/\\");
        return (pos == std::string::npos)? desc: desc.substr(pos + 1);
    }


    // Select files before readers open/parse them. Preserve the reader's file order; this set only controls membership
    // in the current query batch.
    std::shared_ptr<const References> SelectReferences(const std::vector<std::string>& queries) const {
        std::lock_guard<std::mutex> lock(mutex_);
        auto selected = std::make_shared<References>();
        for(const auto& query: queries) {
            auto it = pairs_.find(query);
            if(it != pairs_.end()) selected->insert(it->second.begin(), it->second.end());
        }
        return selected;
    }

private:
    bool active_ = false;
    bool expecting_ = false, finished_ = false;
    mutable std::mutex mutex_;
    std::condition_variable filled_;
    std::unordered_map<std::string, std::unordered_set<std::string>> pairs_;
    std::unordered_map<std::string, unsigned long long> keys_;// reference name -> database key
};

// The requested pairs of one query batch among a reference portion.
class PairMask::Batch {
public:
    Batch(const PairMask& mask, const char** descriptions, size_t count) {
        // a query's set is complete once the mask holds it (the filler never touches it again), so a pointer to it
        // outlives this lookup; the map itself may still grow
        std::lock_guard<std::mutex> lock(mask.mutex_);
        queries_.reserve(count);
        for(size_t q = 0; q < count; ++q) {
            auto it = mask.pairs_.find(Key(descriptions[q]));
            queries_.push_back(it == mask.pairs_.end()? nullptr: &it->second);
        }
    }


    // Packed dispatch: every requested pair among these references as (query, reference) indices, query-major, a
    // query's references in their order here. A name two references share pairs with both, as the rectangle did.
    void Pairs(const char** descriptions, size_t count,
               std::vector<unsigned int>& query, std::vector<unsigned int>& reference) const {
        std::unordered_multimap<std::string, unsigned int> position;
        position.reserve(count);
        for(size_t r = 0; r < count; r++) position.emplace(Key(descriptions[r]), (unsigned int)r);
        query.clear(); reference.clear();
        std::vector<unsigned int> found;
        for(size_t q = 0; q < queries_.size(); q++) {
            if(!queries_[q]) continue;
            found.clear();
            for(const std::string& name: *queries_[q]) {
                auto range = position.equal_range(name);
                for(auto it = range.first; it != range.second; ++it) found.push_back(it->second);
            }
            std::sort(found.begin(), found.end());
            for(unsigned int r: found) { query.push_back((unsigned int)q); reference.push_back(r); }
        }
    }

private:
    std::vector<const References*> queries_;
};

// the process's
inline PairMask& PairMaskOfProcess() { static PairMask mask; return mask; }
#define PAIRMASK (PairMaskOfProcess())

#endif// __PairMask_h__
