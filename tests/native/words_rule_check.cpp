// The engine's word index on the CPU for tests/test_words_rule.py: libmycu/cuwords/cuwords.cu's steps one after another
// on the host, each element through cuwords_rule.cuh as the kernels call it (windows, segments sorted stably by code
// then tail, merges by rank, the word chosen by nested ranges, hit keys, two-hit pairs, per query by score then
// target). Reads its case on stdin, writes the lists or the counts on stdout.
#include "../../method/sgseek/src/libmycu/cuwords/cuwords_rule.cuh"

#include <algorithm>
#include <cstdio>
#include <map>
#include <numeric>
#include <vector>

using namespace cuwords;
typedef long long ll;

struct Seg { std::vector<ll> code; std::vector<int> tail, pos, sid; ll batches = 0; };

static std::vector<ll> ReadN(ll n) { std::vector<ll> v(n); for(ll& x: v) if(scanf("%lld", &x) != 1) throw 1; return v; }
static ll Read() { ll x; if(scanf("%lld", &x) != 1) throw 1; return x; }

struct Index {
    Shape s;
    std::vector<ll> lens, toff, tok;
    std::vector<Seg> segs;
    bool tail() const { return s.head < s.kmax; }
    // the kept windows of ids: code, tail, position, row
    void Windows(const std::vector<ll>& ids, std::vector<ll>& code, std::vector<int>& tl, std::vector<int>& pos,
                 std::vector<int>& row) const
    {
        for(size_t r = 0; r < ids.size(); r++) {
            const ll letters = lens[ids[r]] * s.step, at0 = toff[ids[r]];
            const ll nwin = std::max(0LL, letters - 2 + s.step) / s.step;
            for(ll p = 0; p < nwin; p++) {
                ll c; int t;
                if(!Window(s, tok.data(), at0 + p * s.step, at0 + letters, c, t)) continue;
                code.push_back(c); tl.push_back(t); pos.push_back((int)p); row.push_back((int)r);
            }
        }
    }
    Seg Build(const std::vector<ll>& ids, ll batches) const
    {
        std::vector<ll> code; std::vector<int> tl, pos, row;
        Windows(ids, code, tl, pos, row);
        std::vector<int> o(code.size());
        std::iota(o.begin(), o.end(), 0);
        // the two stable sorts: by tail, then by code
        if(tail()) std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return tl[a] < tl[b]; });
        std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return code[a] < code[b]; });
        Seg g; g.batches = batches;
        for(int i: o) { g.code.push_back(code[i]); g.tail.push_back(tl[i]); g.pos.push_back(pos[i]); g.sid.push_back((int)ids[row[i]]); }
        return g;
    }
    Seg Merge(const Seg& x, const Seg& y) const
    {
        Seg m; m.batches = x.batches + y.batches;
        const ll n = (ll)(x.code.size() + y.code.size());
        m.code.resize(n); m.tail.resize(n); m.pos.resize(n); m.sid.resize(n);
        for(int side = 0; side < 2; side++) {
            const Seg& a = side? y: x; const Seg& o = side? x: y;
            for(ll i = 0; i < (ll)a.code.size(); i++) {
                const ll at = i + RankOf(o.code.data(), tail()? o.tail.data(): nullptr, (ll)o.code.size(), a.code[i],
                                         a.tail[i], side == 1);
                m.code[at] = a.code[i]; m.tail[at] = a.tail[i]; m.pos[at] = a.pos[i]; m.sid[at] = a.sid[i];
            }
        }
        return m;
    }
};

int main()
{
    try {
        Index ix;
        Shape& s = ix.s;
        s.step = (int)Read(); s.kmax = (int)Read(); s.head = (int)Read(); s.band = (int)Read(); s.n = Read();
        const int merge = (int)Read();
        std::vector<ll> sizes = ReadN(s.step);
        for(int j = 0; j < s.kmax; j++) s.size[j] = (int)sizes[j % s.step];
        for(int k = 0; k <= s.kmax; k++) {
            ll span = 1, tl = 1;
            for(int j = k; j < s.head; j++) span *= s.size[j] + 2;
            for(int j = std::max(k, s.head); j < s.kmax; j++) tl *= s.size[j] + 2;
            s.span[k] = span; s.tailspan[k] = tl;
        }
        ix.lens = ReadN(s.n);
        ix.toff.assign(s.n + 1, 0);
        for(ll i = 0; i < s.n; i++) ix.toff[i + 1] = ix.toff[i] + ix.lens[i] * s.step;
        ix.tok = ReadN(ix.toff[s.n]);
        const ll adds = Read();
        for(ll a = 0; a < adds; a++) {
            ix.segs.push_back(ix.Build(ReadN(Read()), 1));
            while(merge && ix.segs.size() >= 2 && ix.segs.back().batches >= ix.segs[ix.segs.size() - 2].batches) {
                Seg m = ix.Merge(ix.segs[ix.segs.size() - 2], ix.segs.back());
                ix.segs.pop_back(); ix.segs.back() = m;
            }
        }
        const std::vector<ll> queries = ReadN(Read());
        const std::vector<ll> fresh = ReadN(Read());
        const ll top = Read(), m = Read(), cap = Read(), part = Read();
        const std::vector<ll> allowed = Read()? ReadN(s.n): std::vector<ll>();
        const ll ntotals = Read();
        const std::vector<ll> totals = ReadN(ntotals);
        std::vector<Seg> segs = ix.segs;
        if(!fresh.empty()) segs.push_back(ix.Build(fresh, 0));
        std::vector<ll> qcode; std::vector<int> qtail, qpos, qrow;
        ix.Windows(queries, qcode, qtail, qpos, qrow);
        const ll nw = (ll)qcode.size(), nq = (ll)queries.size();
        // Choose
        std::vector<int> chosen(nw, 0);
        std::vector<ll> own(nw, 0), counts;
        if(cap >= 0) counts.assign((size_t)(s.kmax - 1) * nw, 0);
        for(ll w = 0; w < nw; w++) {
            const ll c = qcode[w], t = qtail[w];
            const int valid = ValidLetters(s, c, t);
            const int last = cap >= 0? s.kmax: (ntotals? 0: valid);
            ll total[kMaxLetters + 1] = {};
            for(const Seg& g: segs) {
                ll lo = 0, hi = (ll)g.code.size();
                for(int k = 2; k <= last && lo < hi; k++) {
                    Narrow(s, g.code.data(), ix.tail()? g.tail.data(): nullptr, c, t, k, lo, hi);
                    total[k] += hi - lo;
                }
            }
            if(cap >= 0) for(int k = 2; k <= s.kmax; k++) counts[(size_t)(k - 2) * nw + w] = std::min(total[k], cap);
            int pick = 0;
            for(int k = 2; k <= valid; k++)
                if((ntotals? totals[(size_t)(k - 2) * nw + w]: total[k]) <= m) { pick = k; break; }
            ll mine = 0;
            if(pick && last >= pick) mine = total[pick];
            else if(pick)
                for(const Seg& g: segs) {
                    ll lo, hi;
                    Range(s, g.code.data(), ix.tail()? g.tail.data(): nullptr, (ll)g.code.size(), c, t, pick, lo, hi);
                    mine += hi - lo;
                }
            chosen[w] = pick; own[w] = mine;
        }
        std::vector<ll> read(s.kmax - 1, 0);
        ll skipped = 0, postings = 0;
        for(ll w = 0; w < nw; w++) { if(chosen[w]) read[chosen[w] - 2]++; else skipped++; postings += own[w]; }
        printf("stats %lld %lld %lld", nw, cap >= 0? 0LL: skipped, cap >= 0? 0LL: postings);
        for(ll r: read) printf(" %lld", r);
        printf("\n");
        if(cap >= 0) {
            printf("counts");
            for(ll x: counts) printf(" %lld", x);
            printf("\n");
            return 0;
        }
        // parts of about `part` postings, at least one query each
        std::vector<ll> perq(nq, 0), cum(nq + 1, 0), bounds(nq + 1, 0);
        for(ll w = 0; w < nw; w++) perq[qrow[w]] += own[w];
        for(ll i = 0; i < nq; i++) cum[i + 1] = cum[i] + perq[i];
        for(ll q = 0; q <= nq; q++) bounds[q] = LowerBound(qrow.data(), 0, nw, q);
        std::vector<ll> rows, targets, scores;
        for(ll a0 = 0; a0 < nq;) {
            const ll after = (ll)(std::upper_bound(cum.begin(), cum.end(), cum[a0] + part) - cum.begin()) - 1;
            const ll b0 = std::min(std::max(a0 + 1, after), nq);
            std::vector<ll> keys;
            for(ll w = bounds[a0]; w < bounds[b0]; w++) {
                if(!chosen[w]) continue;
                for(const Seg& g: segs) {
                    ll lo, hi;
                    Range(s, g.code.data(), ix.tail()? g.tail.data(): nullptr, (ll)g.code.size(), qcode[w], qtail[w],
                          chosen[w], lo, hi);
                    for(ll e = lo; e < hi; e++) {
                        const ll target = g.sid[e];
                        const bool keep = target != queries[qrow[w]] && (allowed.empty() || allowed[target]);
                        keys.push_back(keep? HitKey(qrow[w] - a0, s.n, target, g.pos[e], qpos[w], s.band): kNoKey);
                    }
                }
            }
            std::sort(keys.begin(), keys.end());
            // runs of two or more, their pairs' most hits in a band (pairs consecutive)
            std::vector<ll> pk, best;
            for(size_t i = 0; i < keys.size();) {
                size_t j = i;
                while(j < keys.size() && keys[j] == keys[i]) j++;
                if(j - i >= 2 && keys[i] != kNoKey) {
                    const ll pair = FloorDiv(keys[i], kDiagonals);
                    if(!pk.empty() && pk.back() == pair) best.back() = std::max(best.back(), (ll)(j - i));
                    else { pk.push_back(pair); best.push_back((ll)(j - i)); }
                }
                i = j;
            }
            std::vector<int> o(pk.size());
            std::iota(o.begin(), o.end(), 0);
            std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return -best[a] < -best[b]; });
            std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return FloorDiv(pk[a], s.n) < FloorDiv(pk[b], s.n); });
            ll first = 0;
            for(size_t i = 0; i < o.size(); i++) {
                const ll r = FloorDiv(pk[o[i]], s.n);
                if(i == 0 || r != FloorDiv(pk[o[i - 1]], s.n)) first = (ll)i;
                if((ll)i - first < top) { rows.push_back(r + a0); targets.push_back(FloorMod(pk[o[i]], s.n)); scores.push_back(best[o[i]]); }
            }
            a0 = b0;
        }
        std::vector<ll> offsets(nq + 1, 0);
        for(ll r: rows) offsets[r + 1]++;
        for(ll i = 0; i < nq; i++) offsets[i + 1] += offsets[i];
        printf("offsets"); for(ll x: offsets) printf(" %lld", x); printf("\n");
        printf("targets"); for(ll x: targets) printf(" %lld", x); printf("\n");
        printf("scores"); for(ll x: scores) printf(" %lld", x); printf("\n");
    } catch(...) { fprintf(stderr, "bad input\n"); return 1; }
    return 0;
}
