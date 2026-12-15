/* The hits of a round kept in memory */
#ifndef __HitCollector_h__
#define __HitCollector_h__

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

// Keyed as PairMask keys pairs (PairMask::Key of the descriptions).
struct CollectedHit {
    std::string reference;
    float tmq, tmr;// TM-scores normalized by the query and by the reference
    float score;// the finalizer's sort key, the greater of the two TM-scores, which orders a query's hits
    int naligned, ngaps, length;// aligned residue pairs, gap columns, reference length
    // --alignments-table: the alignment behind the TM-scores as "<qstart>\t<tstart>\t<CIGAR>" (AlignmentText); empty
    // when alignments are not collected
    std::string alignment;
    // an inherited member's row (InheritRows): its TM-scores and alignment are its sub-representative's
    bool inherited = false;
    // --rank-region-tm: the packed region L_shell + autonomy of the final alignment (ProductionRegion); an inherited
    // member's is its sub-representative's; 0 when off
    float region = 0.0f;
};

// A final alignment's text as the alignments table writes it, "<qstart>\t<tstart>\t<CIGAR>"
inline std::string AlignmentText(const char* qrow, const char* trow, int columns, unsigned int begcoords, int* matched)
{
    std::string text = std::to_string(begcoords & 0xffff) + '\t' + std::to_string(begcoords >> 16) + '\t';
    *matched = 0;
    char state = 0;
    int run = 0;
    for(int k = 0; k <= columns; k++) {
        const char op = k == columns? 0: qrow[k] == '-'? 'D': trow[k] == '-'? 'I': 'M';
        if(op == state) { run++; continue; }
        if(run) { text += std::to_string(run); text += state; }
        if(state == 'M') *matched += run;
        state = op; run = 1;
    }
    return text;
}

class HitCollector {
public:
    void Activate() {
        std::lock_guard<std::mutex> lock(mutex_);
        active_ = true; names_.clear();
    }
    bool Active() const { return active_; }
    // --alignments-table: the finalizers attach each hit's alignment (CollectedHit::alignment); off by default
    void CollectAlignments(bool on) { alignments_ = on; }
    bool Alignments() const { return alignments_.load(); }
    // The name that orders a query's rows in the hits table (the finalizer's QueryOrderName).
    void Named(const std::string& query, const std::string& name) {
        std::lock_guard<std::mutex> lock(mutex_);
        names_[query] = name;
    }
    std::map<std::string, std::string> TakeNames() {
        std::lock_guard<std::mutex> lock(mutex_);
        return std::move(names_);
    }
    void Add(const std::string& query, CollectedHit hit) {
        std::lock_guard<std::mutex> lock(mutex_);
        hits_[query].push_back(std::move(hit));
    }
    // Every query's hits; collection stops.
    std::map<std::string, std::vector<CollectedHit>> Take() {
        std::lock_guard<std::mutex> lock(mutex_);
        active_ = false;
        return std::move(hits_);
    }
    // --graph-walk-stream: these queries' hits so far, taken out; collection goes on
    std::map<std::string, std::vector<CollectedHit>> Drain(const std::vector<std::string>& queries) {
        std::lock_guard<std::mutex> lock(mutex_);
        std::map<std::string, std::vector<CollectedHit>> drained;
        for(const std::string& query: queries) {
            auto it = hits_.find(query);
            if(it == hits_.end()) continue;
            drained.emplace(query, std::move(it->second));
            hits_.erase(it);
        }
        return drained;
    }
    // The pairsets the launchers handed to the finalizers (TdFinalizer::SetCuBPBDbdata) and those finalised, their hits
    // added, over the process's life
    unsigned long long Handed() const { return handed_.load(); }
    unsigned long long Finalised() const { return finalised_.load(); }
    bool Failed() const { return failed_.load(); }
    void Hand() { handed_++; }
    void Finalise() { finalised_++; Notify(); }
    void Fail() { failed_ = true; Notify(); }
    void Listen(std::function<void()> listener) { std::lock_guard<std::mutex> lock(listening_); listener_ = std::move(listener); }
private:
    void Notify() {
        std::lock_guard<std::mutex> lock(listening_);
        if(listener_) listener_();
    }
    std::atomic<unsigned long long> handed_{0}, finalised_{0};
    std::atomic<bool> failed_{false};
    std::atomic<bool> alignments_{false};
    std::mutex listening_;
    std::function<void()> listener_;
    bool active_ = false;
    std::map<std::string, std::string> names_;
    std::mutex mutex_;
    std::map<std::string, std::vector<CollectedHit>> hits_;
};

// the process's
inline HitCollector& HitCollectorOfProcess() { static HitCollector hits; return hits; }
#define HITS (HitCollectorOfProcess())

// A TM-score at four decimals ("%.4f"), as the deleted per-query JSON printed it and every recorded key read it.
inline double JsonTM(float tm) { char buf[32]; snprintf(buf, sizeof(buf), "%.4f", tm); return strtod(buf, nullptr); }

// The rank key (ranking key): the two TM-scores at four decimals (JsonTM) averaged, less c times the alignment's
// columns (aligned pairs and gap columns) over the reference length.
inline double RankKey(const CollectedHit& hit, double c)
{
    const double tm = (JsonTM(hit.tmq) + JsonTM(hit.tmr)) / 2;
    const double columns = (double)(hit.naligned + hit.ngaps);
    return tm - c * columns / (double)hit.length;
}

// --nominate-level=sub:<sub-names.tsv>: the index's second level (scripts/sub_cluster.py), each representative's
// members re-clustered at min-TM >= tau into sub-representative (the representative the first of them).
struct SubLevel {
    bool on = false;
    std::unordered_map<std::string, std::string> of;
    // the sub-representative a member inherits from, or null: aligned (a sub-representative, the representative, or a
    // member the file does not name)
    const std::string* From(const std::string& member) const {
        if(!on) return nullptr;
        auto it = of.find(member);
        return it == of.end() || it->second == member? nullptr: &it->second;
    }
};

// A nominated member left unaligned
struct InheritedMember {
    std::string query, member, from;
    const CollectedHit* representative;
    unsigned long long key = 0;
};

// The inherited members' rows
inline size_t InheritRows(const std::vector<InheritedMember>& inherited,
                          const std::map<std::string, std::vector<CollectedHit>>& aligned,
                          std::map<std::string, std::vector<CollectedHit>>& into, size_t threads = 1)
{
    std::unordered_map<std::string, size_t> place;
    std::vector<std::vector<const InheritedMember*>> byquery;
    for(const InheritedMember& member: inherited) {
        auto at = place.emplace(member.query, byquery.size()).first;
        if(at->second == byquery.size()) byquery.emplace_back();
        byquery[at->second].push_back(&member);
    }
    std::vector<std::vector<CollectedHit>> rows(byquery.size());
    std::vector<size_t> missing(byquery.size(), 0);
    std::atomic<size_t> next{0};
    auto work = [&]() {
        for(size_t q; (q = next++) < byquery.size(); ) {
            std::unordered_map<std::string, const CollectedHit*> rowof;
            auto found = aligned.find(byquery[q].front()->query);
            if(found != aligned.end())
                for(const CollectedHit& hit: found->second) {
                    auto at = rowof.emplace(hit.reference, &hit);
                    // a reference twice: the greater score's row
                    if(!at.second && at.first->second->score < hit.score) at.first->second = &hit;
                }
            for(const InheritedMember* member: byquery[q]) {
                auto row = rowof.find(member->from);
                const CollectedHit* source = row != rowof.end()? row->second:
                    member->representative && member->representative->reference == member->from? member->representative: nullptr;
                if(!source) { missing[q]++; continue; }
                CollectedHit hit = *source;
                hit.reference = member->member;
                hit.inherited = true;
                rows[q].push_back(std::move(hit));
            }
        }
    };
    std::vector<std::thread> pool;
    for(size_t t = 1; t < std::min(threads, byquery.size()); t++) pool.emplace_back(work);
    work();
    for(std::thread& thread: pool) thread.join();
    size_t total = 0;
    for(size_t q = 0; q < byquery.size(); q++) {
        total += missing[q];
        if(rows[q].empty()) continue;
        std::vector<CollectedHit>& to = into[byquery[q].front()->query];
        to.insert(to.end(), std::make_move_iterator(rows[q].begin()), std::make_move_iterator(rows[q].end()));
    }
    return total;
}

// One query's nomination (Nominate's, below): its hits' representatives in tm-stretch order, each one's cluster
// appended to pairs whole until the query has n members; *collected the query's count.
inline bool NominateQuery(
    const std::string& query, const std::vector<CollectedHit>& hits, size_t n, double c,
    const std::unordered_map<std::string, unsigned long long>& keys,
    const std::function<bool(unsigned long long, std::vector<unsigned int>&)>& membersof,
    const std::function<std::string(unsigned long long)>& nameof,
    std::vector<std::tuple<std::string,std::string,unsigned long long>>& pairs,
    size_t* collected, std::string* why, double tm,
    const SubLevel* sub = nullptr, std::vector<InheritedMember>* inherited = nullptr)
{
    const bool level = sub && sub->on && inherited;
    std::vector<std::string> names;
    std::unordered_set<std::string> inside;
    std::vector<std::pair<double, const CollectedHit*>> ranked;
    std::vector<unsigned int> members;
    for(const CollectedHit& hit: hits) {
        ranked.emplace_back(RankKey(hit, c), &hit);
    }
    std::stable_sort(ranked.begin(), ranked.end(),
        [](const auto& a, const auto& b) { return a.second->score > b.second->score; });
    std::stable_sort(ranked.begin(), ranked.end(),
        [](const auto& a, const auto& b) { return a.first > b.first; });
    *collected = 0;
    for(const auto& entry: ranked) {
        if(n <= *collected) break;
        if(0.0 <= tm && (JsonTM(entry.second->tmq) + JsonTM(entry.second->tmr)) / 2 < tm) continue;
        auto rep = keys.find(entry.second->reference);
        members.clear();
        if(rep == keys.end() || !membersof(rep->second, members)) {
            *why = "representative " + entry.second->reference + " has no key or no cluster";
            return false;
        }
        // the representative first: round 1 aligned it already, against its own entry
        std::vector<unsigned long long> order{rep->second};
        for(unsigned int m: members) if(m != rep->second) order.push_back(m);
        names.clear();
        for(unsigned long long m: order) {
            names.push_back(nameof(m));
            if(names.back().empty()) { *why = "member " + std::to_string(m) + " has no name"; return false; }
        }
        if(level) { inside.clear(); inside.insert(names.begin(), names.end()); }
        for(size_t i = 0; i < order.size(); i++) {
            // the sub level: a member inherits when its sub-representative is of this cluster and is itself aligned
            const std::string* from = level && i? sub->From(names[i]): nullptr;
            if(from && inside.count(*from) && !sub->From(*from)) {
                inherited->push_back(InheritedMember{query, std::move(names[i]), *from, entry.second, order[i]});
                continue;
            }
            pairs.emplace_back(query, std::move(names[i]), order[i]);
            (*collected)++;
        }
    }
    return true;
}

// Per query, the representatives in tm-stretch order, (tm_q + tm_r)/2 - c * (n_aligned + n_gaps) / refn_length
// (RankKey), ties by the finalizer's score descending, then in the order collected
inline bool Nominate(
    const std::map<std::string, std::vector<CollectedHit>>& hits, size_t n, double c,
    const std::unordered_map<std::string, unsigned long long>& keys,
    const std::function<bool(unsigned long long, std::vector<unsigned int>&)>& membersof,
    const std::function<std::string(unsigned long long)>& nameof,
    std::vector<std::tuple<std::string,std::string,unsigned long long>>& pairs,
    size_t* most, std::string* why, double tm = -1.0, size_t threads = 1,
    const SubLevel* sub = nullptr, std::vector<InheritedMember>* inherited = nullptr)
{
    *most = 0;
    std::vector<const std::pair<const std::string, std::vector<CollectedHit>>*> queries;
    for(const auto& query: hits) queries.push_back(&query);
    std::vector<std::vector<std::tuple<std::string,std::string,unsigned long long>>> found(queries.size());
    std::vector<std::vector<InheritedMember>> left(queries.size());
    std::vector<size_t> collected(queries.size(), 0);
    std::vector<std::string> whys(queries.size());
    std::vector<char> ok(queries.size(), 1);
    std::atomic<size_t> next{0};
    auto work = [&]() {
        for(size_t q; (q = next++) < queries.size(); )
            ok[q] = NominateQuery(queries[q]->first, queries[q]->second, n, c, keys, membersof, nameof, found[q],
                                  &collected[q], &whys[q], tm, sub, inherited? &left[q]: nullptr);
    };
    std::vector<std::thread> pool;
    for(size_t t = 1; t < std::min(threads, queries.size()); t++) pool.emplace_back(work);
    work();
    for(std::thread& thread: pool) thread.join();
    for(size_t q = 0; q < queries.size(); q++) {
        if(!ok[q]) { *why = whys[q]; return false; }
        pairs.insert(pairs.end(), std::make_move_iterator(found[q].begin()), std::make_move_iterator(found[q].end()));
        if(inherited)
            inherited->insert(inherited->end(), std::make_move_iterator(left[q].begin()), std::make_move_iterator(left[q].end()));
        *most = std::max(*most, collected[q]);
    }
    return true;
}

// --nominate-tm's cap on members per query, derived when round 1 ends from the memory the nominated pairs take: the
// host's available bytes over (queries x bytes per pair).
constexpr size_t NOMINATE_PAIR_BYTES = 4096;

inline size_t NominateCap(unsigned long long available, size_t queries, size_t perpair = NOMINATE_PAIR_BYTES)
{
    if(!queries || !perpair) return 0;
    return (size_t)(available / ((unsigned long long)queries * perpair));
}

#endif// __HitCollector_h__
