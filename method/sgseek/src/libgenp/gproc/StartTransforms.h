
#ifndef __StartTransforms_h__
#define __StartTransforms_h__

#include <algorithm>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "PairMask.h"

// Keyed as PairMask keys pairs (the structure's name, PairMask::Key of its description), so the mask and the starts
// name pairs the same way.
class StartTransforms {
public:
    static constexpr int NFIELDS = 12;

    void Activate() { active_ = true; }
    bool Active() const { return active_; }
    void Clear() { std::lock_guard<std::mutex> lock(mutex_); active_ = false; starts_.clear(); }

    // From the coarse alignment's thread, before the pair is added to the mask.
    void Add(const std::string& query, const std::string& reference, const float* tfm) {
        std::lock_guard<std::mutex> lock(mutex_);
        std::vector<float>& t = starts_[query][reference];
        t.assign(tfm, tfm + NFIELDS);
    }

    // --graph-walk-stream: the query's transforms dropped before its next round's are added
    void ClearQuery(const std::string& query) { std::lock_guard<std::mutex> lock(mutex_); starts_.erase(query); }

    // f(reference, transform) for every transform supplied for the query.
    template<typename F>
    void ForQuery(const std::string& query, F f) const {
        std::lock_guard<std::mutex> lock(mutex_);
        auto q = starts_.find(query);
        if(q == starts_.end()) return;
        for(const auto& r: q->second) f(r.first, r.second.data());
    }

    class Batch;

private:
    mutable std::mutex mutex_;
    bool active_ = false;
    std::unordered_map<std::string, std::unordered_map<std::string, std::vector<float>>> starts_;
};

// One query pairset against one reference portion, for a single upload: the started pairs alone, each its cell in the
// device's query-major grid (q * nrefs + r) and its transform.
class StartTransforms::Batch {
public:
    Batch(const StartTransforms& starts, const char** querydescs, size_t nqueries): starts_(&starts) {
        querykeys_.reserve(nqueries);
        for(size_t q = 0; q < nqueries; q++) querykeys_.push_back(PairMask::Key(querydescs[q]));
    }


    // Packed dispatch: the portion is one row whose field s is the pair (query fieldquery[s], reference s), so a field
    // is its own cell. Returns the number of started fields.
    size_t BuildFields(const char** refdescs, size_t nfields, const unsigned int* fieldquery) {
        cells_.clear();
        transforms_.clear();
        std::vector<std::unordered_map<std::string, std::vector<float>>> byquery(querykeys_.size());
        std::vector<bool> read(querykeys_.size(), false);
        for(size_t s = 0; s < nfields; s++) {
            const unsigned int q = fieldquery[s];
            if(!read[q]) {
                read[q] = true;
                starts_->ForQuery(querykeys_[q], [&](const std::string& reference, const float* tfm) {
                    byquery[q].emplace(reference, std::vector<float>(tfm, tfm + NFIELDS));
                });
            }
            auto it = byquery[q].find(PairMask::Key(refdescs[s]));
            if(it == byquery[q].end()) continue;
            cells_.push_back((unsigned int)s);
            transforms_.insert(transforms_.end(), it->second.begin(), it->second.end());
        }
        return cells_.size();
    }

    const std::vector<float>& Transforms() const { return transforms_; }
    const std::vector<unsigned int>& Cells() const { return cells_; }

private:
    const StartTransforms* starts_;
    std::vector<std::string> querykeys_;
    std::vector<float> transforms_;
    std::vector<unsigned int> cells_;
};

// the process's
inline StartTransforms& StartTransformsOfProcess() { static StartTransforms starts; return starts; }
#define STARTTFMS (StartTransformsOfProcess())

#endif// __StartTransforms_h__
