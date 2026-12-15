/* The hits table the benchmark reads (--hits-table) */
#ifndef __HitsTable_h__
#define __HitsTable_h__

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <vector>

#include "HitCollector.h"

// --rank-graded: the index's verified edges as a graded-inheritance table (the index's clu/graded, algorithms.sgseek.index.graded_edges):
// node ids by structure id, CSR adjacency, each edge's score (the edge's own TM_avg from the index's clustering, the
// larger of its two directions)
struct GradedEdges {
    std::unordered_map<std::string, int32_t> id;
    std::vector<int64_t> ptr;
    std::vector<int32_t> dst;
    std::vector<float> w;
};

// A double as Python's repr prints it: the shortest digits that read back to it, fixed notation when the decimal point
// falls within -4 < point <= 16, scientific (at least two exponent digits) otherwise.
inline std::string PyRepr(double v)
{
    char buf[64];
    auto res = std::to_chars(buf, buf + sizeof(buf), v, std::chars_format::scientific);
    std::string s(buf, res.ptr);
    std::string sign;
    if(!s.empty() && s[0] == '-') { sign = "-"; s.erase(0, 1); }
    const size_t e = s.find('e');
    std::string digits = s.substr(0, e);
    digits.erase(std::remove(digits.begin(), digits.end(), '.'), digits.end());
    const int exp10 = std::stoi(s.substr(e + 1));
    const int point = exp10 + 1, n = (int)digits.size();
    if(point <= -4 || point > 16) {
        std::string out = sign + digits.substr(0, 1);
        if(n > 1) out += "." + digits.substr(1);
        char ebuf[16];
        snprintf(ebuf, sizeof(ebuf), "e%c%02d", exp10 < 0? '-': '+', exp10 < 0? -exp10: exp10);
        return out + ebuf;
    }
    if(point <= 0) return sign + "0." + std::string(-point, '0') + digits;
    if(point >= n) return sign + digits + std::string(point - n, '0') + ".0";
    return sign + digits.substr(0, point) + "." + digits.substr(point);
}

// base.structure_id of a description's first word: its file name, every structure suffix (.pdb, .ent, .cif, .gz, any
// case) dropped from the end, dashes removed, a trailing _MODEL_<digits>_<alnum> (any case) cut.
inline std::string StructureId(const std::string& description)
{
    std::string name = description.substr(0, description.find_first_of(" \t\n\r\f\v"));
    if(name.find('/') != std::string::npos && name != "." && name != "..") {
        while(name.size() > 1 && name.back() == '/') name.pop_back();
        name = name.substr(name.rfind('/') + 1);
        if(name == "." || name == "..") name.clear();
    }
    static const char* suffixes[] = {".pdb", ".ent", ".cif", ".gz"};
    for(bool more = true; more; ) {
        more = false;
        const size_t dot = name.rfind('.');
        if(dot == std::string::npos || dot == 0 || dot + 1 >= name.size()) break;
        std::string ext = name.substr(dot);
        for(char& c: ext) c = (char)std::tolower((unsigned char)c);
        for(const char* s: suffixes) if(ext == s) { name.erase(dot); more = true; break; }
    }
    name.erase(std::remove(name.begin(), name.end(), '-'), name.end());
    // _MODEL_\d+_[A-Za-z0-9]+$, case-insensitive
    const size_t under = name.rfind('_');
    if(under != std::string::npos && under + 1 < name.size()) {
        bool alnum = true;
        for(size_t i = under + 1; i < name.size(); i++) alnum = alnum && std::isalnum((unsigned char)name[i]);
        size_t d = under;
        while(d > 0 && std::isdigit((unsigned char)name[d - 1])) d--;
        if(alnum && d < under && d >= 7) {
            std::string tag = name.substr(d - 7, 7);
            for(char& c: tag) c = (char)std::toupper((unsigned char)c);
            if(tag == "_MODEL_") name.erase(d - 7);
        }
    }
    return name;
}

struct HitsTableRow {
    std::string qid, tid;
    double key = 0, tm = 0, share = 1;
    int columns = 0, length = 0;
    std::string alignment;// the hit's alignment text (CollectedHit::alignment), empty when none was collected
};

// An aligned amino-acid pair for HitsTable::WriteEvidence: its ids as the table names them, its alignment's E-value and
// the TM_avg of its correspondence superposed (negative: not measured)
struct HitsEvidence { std::string qid, tid; double e = 0.0, tm = -1.0; };

class HitsTable {
public:
    // A hit's key: TM_avg over the TM-scores at four decimals (JsonTM) - c * columns / reference length.
    static double Key(const CollectedHit& hit, double c) {
        const double tm = (JsonTM(hit.tmq) + JsonTM(hit.tmr)) / 2;
        return tm - c * ((double)(hit.naligned + hit.ngaps) / (double)hit.length);
    }
    // A query's rows under the name that orders it (the finalizer's QueryOrderName)
    void Add(const std::string& name, const std::string& query, std::vector<const CollectedHit*> hits, double c) {
        std::sort(hits.begin(), hits.end(), [](const CollectedHit* x, const CollectedHit* y) {
            return x->score != y->score? x->score > y->score: x->reference < y->reference; });
        std::vector<HitsTableRow> rows;
        rows.reserve(hits.size());
        const std::string qid = StructureId(query);
        for(const CollectedHit* hit: hits) {
            HitsTableRow r{qid, StructureId(hit->reference)};
            r.tm = (JsonTM(hit->tmq) + JsonTM(hit->tmr)) / 2;
            r.columns = hit->naligned + hit->ngaps;
            r.length = hit->length;
            r.key = qtmkey_? (double)hit->tmq: regiontmkey_? RegionTM(*hit): Key(*hit, c);
            r.share = regiontmkey_? Share(*hit): 1.0;
            r.alignment = hit->alignment;
            rows.push_back(std::move(r));
        }
        // --rank-graded: K'(t) = max(K(t), max over rows n joined to t by an index edge of min(K(n), w(n, t)))
        if(graded_) Grade(rows);
        std::lock_guard<std::mutex> lock(mutex_);
        queries_.emplace_back(name, std::move(rows));
    }
    // --alignments-table (the alignment task): each row keyed by its TM-score normalised by the query (tmq, as a
    // double), in place of the rank key; off by default and after Clear.
    void KeyByQueryTM(bool on) { std::lock_guard<std::mutex> lock(mutex_); qtmkey_ = on; }
    // --rank-region-tm=2: each row keyed by its region TM: TM_avg with the reference half re-normalised by the contact
    // shell of the matched residues (L_shell, the integer part of what ProductionRegion packs; its fraction, the
    // region's autonomy, is not used); the search's own decisions (nomination, a reference's best row) keep the rank
    // key. Off by default and after Clear.
    void KeyByRegionTM(bool on) { std::lock_guard<std::mutex> lock(mutex_); regiontmkey_ = on; }
    static double RegionTM(const CollectedHit& h) {
        const double shell = std::floor((double)h.region);
        const double tq = JsonTM(h.tmq), tr = JsonTM(h.tmr);
        const double scaled = shell > 0? tr * (double)h.length / shell: tr;
        return (tq + scaled) / 2;
    }
    // the share of the reference the query's region covers, L_shell / Lr: an index edge's whole-reference evidence is
    // counted in this share (Grade)
    static double Share(const CollectedHit& h) {
        const double shell = std::floor((double)h.region);
        return shell > 0 && h.length > 0? std::min(1.0, shell / (double)h.length): 1.0;
    }
    // --rank-graded: each query's keys graded through the index's edges (null: off); the table must outlive the rows'
    // adding. Off after Clear.
    void Graded(const GradedEdges* edges) { std::lock_guard<std::mutex> lock(mutex_); graded_ = edges; }
    // One query's rows: every key raised to the best bottleneck of a one-edge path from another row, from the keys as
    // they stood (no row's raised key feeds another's)
    void Grade(std::vector<HitsTableRow>& rows) const {
        const GradedEdges& g = *graded_;
        std::unordered_map<int32_t, size_t> at;
        at.reserve(rows.size() * 2);
        std::vector<int32_t> ids(rows.size(), -1);
        for(size_t i = 0; i < rows.size(); i++) {
            auto f = g.id.find(rows[i].tid);
            if(f != g.id.end()) { ids[i] = f->second; at.emplace(f->second, i); }
        }
        std::vector<double> raised(rows.size());
        for(size_t i = 0; i < rows.size(); i++) {
            double best = rows[i].key;
            if(ids[i] >= 0)
                for(int64_t e = g.ptr[ids[i]]; e < g.ptr[ids[i] + 1]; e++) {
                    auto f = at.find(g.dst[e]);
                    if(f == at.end() || f->second == i) continue;
                    const double lim = std::min(rows[f->second].key, (double)g.w[e]);
                    if(lim > rows[i].key) best = std::max(best, rows[i].key + rows[i].share * (lim - rows[i].key));
                }
            raised[i] = best;
        }
        for(size_t i = 0; i < rows.size(); i++) rows[i].key = raised[i];
    }
    // No rows (a session's next call).
    void Clear() { std::lock_guard<std::mutex> lock(mutex_); queries_.clear(); qtmkey_ = false; regiontmkey_ = false; graded_ = nullptr; }
    // Queries in name order, rows in each query's order, then a stable sort by the key, descending; csv.writer's text
    // (tab-delimited, "\r\n").
    long Write(const std::string& path, size_t threads = 1, const std::string& alnpath = std::string()) {
        std::lock_guard<std::mutex> lock(mutex_);
        const std::vector<const HitsTableRow*> rows = Ordered(threads);
        const size_t n = std::max<size_t>(1, std::min(threads, rows.size()));
        std::vector<size_t> cut(n + 1);
        for(size_t i = 0; i <= n; i++) cut[i] = rows.size() * i / n;
        std::vector<std::string> text(n), alntext(alnpath.empty()? 0: n);
        Parallel(n, [&](size_t i) {
            if(!alnpath.empty()) {
                std::string& aln = alntext[i];
                for(size_t k = cut[i]; k < cut[i + 1]; k++) {
                    const HitsTableRow* r = rows[k];
                    aln += r->qid; aln += '\t'; aln += r->tid; aln += '\t'; aln += PyRepr(r->key); aln += '\t';
                    aln += r->alignment.empty()? "0\t0\t*": r->alignment; aln += '\n';
                }
            }
            std::string& out = text[i];
            out.reserve((cut[i + 1] - cut[i]) * 72);
            char number[16];
            auto integer = [&out, &number](int v) {
                out.append(number, std::to_chars(number, number + sizeof(number), v).ptr);
            };
            for(size_t k = cut[i]; k < cut[i + 1]; k++) {
                const HitsTableRow* r = rows[k];
                out += r->qid; out += '\t'; out += r->tid; out += '\t';
                out += PyRepr(r->key); out += '\t'; out += PyRepr(r->tm); out += '\t';
                integer(r->columns); out += '\t'; integer(r->length);
                out += "\r\n";
            }
        });
        auto write = [](const std::string& to, const std::vector<std::string>& chunks) {
            FILE* out = fopen(to.c_str(), "w");
            if(!out) return false;
            bool written = true;
            for(const std::string& chunk: chunks) written = written && fwrite(chunk.data(), 1, chunk.size(), out) == chunk.size();
            return fclose(out) == 0 && written;
        };
        if(!write(path, text) || (!alnpath.empty() && !write(alnpath, alntext))) return -1;
        return (long)rows.size();
    }
    // The sequence bypass's merge (run.py's engine_merge): the table's rows and every aligned amino-acid pair in one list, each scored by its
    // evidence beyond chance in a library of `targets` entries (TMEvidence: geometry, max(0, -log10(targets P(TM >= x)))
    // with x the better of the row's key and its pair's correspondence TM; sequence, max(0, -log10 E)); a millionth of
    // the key breaks ties. Rows written per query, the table's first, then its pairs the table lacks.
    long WriteEvidence(const std::string& path, const std::vector<HitsEvidence>& pairs, long long targets, size_t threads,
                       long* added) {
        std::lock_guard<std::mutex> lock(mutex_);
        const std::vector<const HitsTableRow*> rows = Ordered(threads);
        const double logn = std::log10((double)std::max<long long>(1, targets));
        auto score = [logn](double key, double tm, double e) {
            const double g = std::max(0.0, TMEvidence(std::max(key, tm)) - logn);
            const double s = e >= 0.0? std::max(0.0, -std::log10(std::max(e, 1e-300))): 0.0;
            return g + s + 1e-6 * std::max(key, 0.0);
        };
        std::unordered_map<std::string, size_t> at;
        at.reserve(pairs.size() * 2);
        for(size_t i = 0; i < pairs.size(); i++) {
            auto [it, fresh] = at.emplace(pairs[i].qid + '\t' + pairs[i].tid, i);
            if(!fresh && pairs[i].e < pairs[it->second].e) it->second = i;
        }
        std::vector<char> used(pairs.size(), 0);
        const size_t n = std::max<size_t>(1, std::min(threads, rows.size()));
        std::vector<size_t> cut(n + 1);
        for(size_t i = 0; i <= n; i++) cut[i] = rows.size() * i / n;
        std::vector<std::string> text(n);
        Parallel(n, [&](size_t i) {
            std::string& t = text[i];
            t.reserve((cut[i + 1] - cut[i]) * 48);
            std::string id;
            for(size_t k = cut[i]; k < cut[i + 1]; k++) {
                const HitsTableRow* r = rows[k];
                id.assign(r->qid); id += '\t'; id += r->tid;
                auto it = at.find(id);
                double tm = -1.0, e = -1.0;
                if(it != at.end()) { tm = pairs[it->second].tm; e = pairs[it->second].e; used[it->second] = 1; }
                t += id; t += '\t'; t += PyRepr(score(r->key, tm, e)); t += '\n';
            }
        });
        std::string tail;
        long more = 0;
        for(const auto& [id, i]: at) {
            if(used[i]) continue;
            tail += id; tail += '\t'; tail += PyRepr(score(0.0, pairs[i].tm, pairs[i].e)); tail += '\n';
            more++;
        }
        FILE* f = fopen(path.c_str(), "w");
        if(!f) return -1;
        bool written = true;
        for(const std::string& t: text) written = written && fwrite(t.data(), 1, t.size(), f) == t.size();
        written = written && fwrite(tail.data(), 1, tail.size(), f) == tail.size();
        if(fclose(f) != 0 || !written) return -1;
        if(added) *added = more;
        return (long)rows.size() + more;
    }
    // -log10 P(TM >= x) for a random structure pair: the extreme-value null of Xu & Zhang 2010
    // (10.1093/bioinformatics/btq066), location 0.1512, scale 0.0242
    static double TMEvidence(double x) {
        const double z = (x - 0.1512) / 0.0242;
        if(z > 30.0) return z / std::log(10.0);
        return -std::log10(std::max(-std::expm1(-std::exp(-z)), 1e-300));
    }
private:
    // count tasks over threads: fn(0) on this one, the rest each on its own
    template<typename F> static void Parallel(size_t count, const F& fn) {
        std::vector<std::thread> pool;
        for(size_t i = 1; i < count; i++) pool.emplace_back(fn, i);
        fn(0);
        for(std::thread& t: pool) t.join();
    }
    // Write's order (the caller holds the lock): queries in name order, rows in each query's order, then a stable sort
    // by the key, descending, as chunks sorted stably over `threads` and merged stably in order
    std::vector<const HitsTableRow*> Ordered(size_t threads) {
        std::sort(queries_.begin(), queries_.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        std::vector<const HitsTableRow*> rows;
        for(const auto& q: queries_) for(const HitsTableRow& r: q.second) rows.push_back(&r);
        auto bykey = [](const HitsTableRow* a, const HitsTableRow* b) { return a->key > b->key; };
        const size_t n = std::max<size_t>(1, std::min(threads, rows.size()));
        std::vector<size_t> cut(n + 1);
        for(size_t i = 0; i <= n; i++) cut[i] = rows.size() * i / n;
        Parallel(n, [&](size_t i) { std::stable_sort(rows.begin() + cut[i], rows.begin() + cut[i + 1], bykey); });
        for(size_t width = 1; width < n; width *= 2) {
            std::vector<size_t> firsts;
            for(size_t i = 0; i + width < n; i += 2 * width) firsts.push_back(i);
            Parallel(firsts.size(), [&](size_t k) {
                const size_t i = firsts[k];
                std::inplace_merge(rows.begin() + cut[i], rows.begin() + cut[i + width],
                                   rows.begin() + cut[std::min(n, i + 2 * width)], bykey);
            });
        }
        return rows;
    }
    std::mutex mutex_;
    std::vector<std::pair<std::string, std::vector<HitsTableRow>>> queries_;
    bool qtmkey_ = false;
    bool regiontmkey_ = false;
    const GradedEdges* graded_ = nullptr;
};

#endif// __HitsTable_h__
