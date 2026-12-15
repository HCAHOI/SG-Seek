#include "libmycu/cuscan/cuscan.cuh"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

int main() {
    std::mt19937 rng(17);
    const int n = 91;
    std::vector<int> lengths(n);
    std::vector<long long> offsets(n);
    long long total = 0;
    for(int i = 0; i < n; ++i) { lengths[i] = 8 + rng() % 180; offsets[i] = total; total += lengths[i]; }
    std::vector<unsigned char> a(total), b(total);
    for(long long i = 0; i < total; ++i) { a[i] = rng() % 21; b[i] = rng() % 16; }
    ScanTargets t;
    t.tracks = 2; t.targets = n; t.total = total;
    t.tokens[0] = a.data(); t.tokens[1] = b.data(); t.lengths = lengths.data(); t.offsets = offsets.data();
    DeviceScan scan, background(ScanStream::Background);
    std::string reason;
    assert(scan.Load(t, &reason) && background.Load(t, &reason));
    const int rows[] = {21, 16};
    // a target's best local ungapped score by its definition: per diagonal, the running sum restarted at zero
    auto reference = [&](const std::vector<float>& p, int m, int t) {
        float top = 0;
        for(int d = -lengths[t] + 1; d < m; ++d) {
            float h = 0;
            for(int j = std::max(0, -d); j < lengths[t] && j + d < m; ++j) {
                const int i = j + d;
                h = std::max(0.f, h + p[(size_t)a[offsets[t] + j] * m + i] + p[(size_t)(21 + b[offsets[t] + j]) * m + i]);
                top = std::max(top, h);
            }
        }
        return top;
    };
    // Short queries keep their byte tiles; long ones fit R to several G = 4 tiles. A score of -130 forces the
    // two-track TileShape fallback. The long lengths cover fitted R = 24, 28, 36, 44, 52, 60.
    for(int wide: {0, 1})
    for(int m: {47, 123, 401, 513, 600, 900, 1100, 1300, 2048, 4096}) {
        std::vector<float> p(37 * m);
        for(float& v: p) v = int(rng() % 31) - 15;
        if(wide) p[m / 2] = -130;
        std::vector<int> dense, sparse;
        std::vector<float> ds, ss;
        assert(scan.Scan(p.data(), m, rows, 2, n, dense, ds, &reason));
        for(int k = 0; k < n; ++k) assert(ds[k] == reference(p, m, dense[k]));
        // on a least-priority stream: the same ranking and scores
        std::vector<int> own;
        std::vector<float> os;
        assert(background.Scan(p.data(), m, rows, 2, n, own, os, &reason) && own == dense && os == ds);
        std::vector<int> selected;
        for(int i = 0; i < n; i += 3) selected.push_back(i);
        auto wanted = dense;
        wanted.erase(std::remove_if(wanted.begin(), wanted.end(), [&](int i) { return i % 3 != 0; }), wanted.end());
        assert(scan.Scan(p.data(), m, rows, 2, n, sparse, ss, &reason, &selected));
        assert(sparse == wanted);
        for(size_t i = 0; i < sparse.size(); ++i) {
            auto at = std::find(dense.begin(), dense.end(), sparse[i]);
            assert(ss[i] == ds[at - dense.begin()]);
        }
        selected.clear();
        assert(scan.Scan(p.data(), m, rows, 2, n, sparse, ss, &reason, &selected));
        assert(sparse.empty() && ss.empty());
    }
    // One track in both encodings, including every new fitted R above 512 positions.
    std::vector<unsigned> words;
    for(int i = 0; i < n; ++i)
        for(int w = 0; w < (lengths[i] + 5) / 6; ++w) {
            unsigned word = 0;
            for(int k = 0; k < 6 && 6 * w + k < lengths[i]; ++k) word |= (unsigned)a[offsets[i] + 6 * w + k] << (5 * k);
            words.push_back(word);
        }
    words.push_back(0);
    ScanTargets one, packed;
    one.tracks = 1; one.targets = n; one.total = total; one.tokens[0] = a.data(); one.lengths = lengths.data();
    one.offsets = offsets.data();
    packed.tracks = 1; packed.targets = n; packed.lengths = lengths.data(); packed.packed = words.data();
    packed.words = (long long)words.size();
    DeviceScan bytes1, packed1;
    assert(bytes1.Load(one, &reason) && packed1.Load(packed, &reason));
    const int rows1[] = {21};
    for(int m: {47, 401, 513, 600, 900, 1100, 1300, 2048, 4096}) {
        std::vector<float> p(21 * m);
        for(float& v: p) v = int(rng() % 31) - 15;
        for(DeviceScan* s: {&bytes1, &packed1}) {
            std::vector<int> ranked;
            std::vector<float> scores;
            assert(s->Scan(p.data(), m, rows1, 1, n, ranked, scores, &reason));
            for(int k = 0; k < n; ++k) {
                float top = 0;
                const int t = ranked[k];
                for(int d = -lengths[t] + 1; d < m; ++d) {
                    float h = 0;
                    for(int j = std::max(0, -d); j < lengths[t] && j + d < m; ++j) {
                        h = std::max(0.f, h + p[(size_t)a[offsets[t] + j] * m + j + d]);
                        top = std::max(top, h);
                    }
                }
                assert(scores[k] == top);
            }
        }
    }
    puts("letter scores equal their definition's (byte and half profiles); one track's, as bytes and "
         "packed, too; selected letter scores and tie order equal dense scores; the background stream's "
         "equal the legacy stream's");
}
