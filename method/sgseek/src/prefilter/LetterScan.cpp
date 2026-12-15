/* The prefilter's candidate list from our own scan, in this process */
#include "Prefilter.h"
#include "Letters.h"
#include "coarse/CoarseAlign.h"
#include "libmycu/culetters/culetters.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>


#include "libmycu/cuscan/cuscan.cuh"
#include "libutil/hostledger.h"

// the .npy files pack writes
bool NpyHeader(const std::string& header, const std::string& path, Npy& out, size_t& itemsize, std::string* reason)
{
    auto field = [&](const char* name) -> std::string {
        const size_t at = header.find(name);
        if(at == std::string::npos) return "";
        const size_t colon = header.find(':', at);
        return header.substr(colon + 1);
    };
    std::string descr = field("'descr'");
    const size_t q1 = descr.find('\''), q2 = descr.find('\'', q1 + 1);
    if(q1 == std::string::npos || q2 == std::string::npos) { *reason = path + ": unreadable dtype"; return false; }
    out.descr = descr.substr(q1 + 1, q2 - q1 - 1);
    std::string shape = field("'shape'");
    const size_t p1 = shape.find('('), p2 = shape.find(')');
    if(p1 == std::string::npos || p2 == std::string::npos) { *reason = path + ": unreadable shape"; return false; }
    std::stringstream dims(shape.substr(p1 + 1, p2 - p1 - 1));
    out.shape.clear();
    std::string dim;
    while(std::getline(dims, dim, ',')) if(dim.find_first_of("0123456789") != std::string::npos) out.shape.push_back(std::stoull(dim));
    itemsize = 0;
    if(out.descr == "|u1" || out.descr == "|i1") itemsize = 1;
    else if(out.descr == "<f2" || out.descr == "<i2" || out.descr == "<u2") itemsize = 2;
    else if(out.descr == "<i8" || out.descr == "<u8" || out.descr == "<f8") itemsize = 8;
    else if(out.descr == "<i4" || out.descr == "<u4" || out.descr == "<f4") itemsize = 4;
    else { *reason = path + ": dtype " + out.descr + " is not one the scan reads"; return false; }
    return true;
}

bool ReadNpy(const std::string& path, Npy& out, std::string* reason)
{
    std::ifstream in(path, std::ios::binary);
    if(!in) { *reason = "cannot read " + path; return false; }
    char magic[8];
    in.read(magic, 8);
    if(!in || memcmp(magic, "\x93NUMPY", 6) != 0) { *reason = path + " is not a .npy file"; return false; }
    size_t hlen = 0;
    if(magic[6] == 1) { uint16_t h; in.read((char*)&h, 2); hlen = h; }
    else { uint32_t h; in.read((char*)&h, 4); hlen = h; }
    std::string header(hlen, '\0');
    in.read(&header[0], hlen);
    size_t itemsize = 0;
    if(!NpyHeader(header, path, out, itemsize, reason)) return false;
    out.data.resize(out.count() * itemsize);
    in.read(out.data.data(), out.data.size());
    if(!in) { *reason = path + ": short read"; return false; }
    return true;
}

namespace {

// the alphabets, as scripts/alphabet_eval.py
const char* THREEDI = "ACDEFGHIKLMNPQRSTVWY";

// mat3di.out's scores (bit/2), the 3Di row and column order of THREEDI.
const int MAT3DI[20][20] = {
    {  6, -3,  1,  2,  3, -2, -2, -7, -3, -3,-10, -5, -1,  1, -4, -7, -5, -6,  0, -2},
    { -3,  6, -2, -8, -5, -4, -4,-12,-13,  1,-14,  0,  0,  1, -1,  0, -8,  1, -7, -9},
    {  1, -2,  4, -3,  0,  1,  1, -3, -5, -4, -5, -2,  1, -1, -1, -4, -2, -3, -2, -2},
    {  2, -8, -3,  9, -2, -7, -4,-12,-10, -7,-17, -8, -6, -3, -8,-10,-10,-13, -6, -3},
    {  3, -5,  0, -2,  7, -3, -3, -5,  1, -3, -9, -5, -2,  2, -5, -8, -3, -7,  4, -4},
    { -2, -4,  1, -7, -3,  6,  3,  0, -7, -7, -1, -2, -2, -4,  3, -3,  4, -6, -4, -2},
    { -2, -4,  1, -4, -3,  3,  6, -4, -7, -6, -6,  0, -1, -3,  1, -3, -1, -5, -5,  3},
    { -7,-12, -3,-12, -5,  0, -4,  8, -5,-11,  7, -7, -6, -6, -3, -9,  6,-12, -5, -8},
    { -3,-13, -5,-10,  1, -7, -7, -5,  9,-11, -8,-12, -6, -5, -9,-14, -5,-15,  5, -8},
    { -3,  1, -4, -7, -3, -7, -6,-11,-11,  6,-16, -3, -2,  2, -4, -4, -9,  0, -8, -9},
    {-10,-14, -5,-17, -9, -1, -6,  7, -8,-16, 10, -9, -9,-10, -5,-10,  3,-16, -6, -9},
    { -5,  0, -2, -8, -5, -2,  0, -7,-12, -3, -9,  7,  0, -2,  2,  3, -4,  0, -8, -5},
    { -1,  0,  1, -6, -2, -2, -1, -6, -6, -2, -9,  0,  4,  0,  0, -2, -4,  0, -4, -5},
    {  1,  1, -1, -3,  2, -4, -3, -6, -5,  2,-10, -2,  0,  5, -2, -4, -5, -1, -2, -5},
    { -4, -1, -1, -8, -5,  3,  1, -3, -9, -4, -5,  2,  0, -2,  6,  2,  0, -1, -6, -3},
    { -7,  0, -4,-10, -8, -3, -3, -9,-14, -4,-10,  3, -2, -4,  2,  6, -6,  0,-11, -9},
    { -5, -8, -2,-10, -3,  4, -1,  6, -5, -9,  3, -4, -4, -5,  0, -6,  8, -9, -5, -5},
    { -6,  1, -3,-13, -7, -6, -5,-12,-15,  0,-16,  0,  0, -1, -1,  0, -9,  3,-10,-11},
    {  0, -7, -2, -6,  4, -4, -5, -5,  5, -8, -6, -8, -4, -2, -6,-11, -5,-10,  8, -6},
    { -2, -9, -2, -3, -4, -2,  3, -8, -8, -9, -9, -5, -5, -5, -3, -9, -5,-11, -6,  9}};

}// namespace

// contact5's hand matrix (alphabet_eval.contact5_matrix), in half-bits x 2 so it is integral: class match x 10,
// separation buckets one apart 5, the same 10, minus 10.
int Contact5Twice(int a, int b)
{
    const int ca = a / 5, sa = a % 5, cb = b / 5, sb = b % 5;
    return 10 * (ca == cb) + 5 * std::max(0, 2 - std::abs(sa - sb)) - 10;
}

bool ParseTracks(const std::string& text, std::vector<Track>& tracks, std::string* reason)
{
    std::stringstream in(text);
    std::string item;
    while(std::getline(in, item, ',')) {
        const size_t colon = item.rfind(':');
        Track t{colon == std::string::npos? item: item.substr(0, colon), colon == std::string::npos? 1.0: atof(item.c_str() + colon + 1), 0, {}};
        if(t.alphabet == "3di") t.size = 20;
        else if(LearnedAlphabet(t.alphabet)) t.size = 0;  // its matrix's size, read with it
        else if(t.alphabet == "contact5d") t.size = 15;
        else if(t.alphabet == "aa") t.size = 20;  // the coarse alignment's track; the scan has none
        else { *reason = "the tracks are 3di, aa, contact5d and learned_a, learned_b, ..., not " + t.alphabet; return false; }
        tracks.push_back(t);
    }
    if(tracks.empty() || tracks.size() > 3) { *reason = "the scan takes one to three tracks"; return false; }
    return true;
}

namespace {

// The score x weight x 2 (the profile's units) of query letter q against target letter l.
int Score2(const Track& t, int q, int l)
{
    if(q >= t.size || l >= t.size) return 0;
    if(!t.matrix.empty()) return (int)std::lround(t.matrix[(size_t)q * t.size + l] * t.weight);
    if(t.alphabet == "3di") return (int)std::lround(2.0 * MAT3DI[q][l] * t.weight);
    return (int)std::lround(Contact5Twice(q, l) * t.weight);
}

}// namespace

// the query's tokens contact5d from CA coordinates (alphabet_eval.tokens_contact5d in double precision)
std::vector<unsigned char> Contact5dTokens(const std::vector<double>& x, const std::vector<double>& y, const std::vector<double>& z)
{
    const int n = (int)x.size();
    std::vector<unsigned char> out(n, 15);
    if(n < 1) return out;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> theta(n, nan), tau(n, nan);
    if(n >= 4) {
        std::vector<double> bx(n - 1), by(n - 1), bz(n - 1), nb(n - 1);
        for(int i = 0; i + 1 < n; ++i) {
            bx[i] = x[i + 1] - x[i]; by[i] = y[i + 1] - y[i]; bz[i] = z[i + 1] - z[i];
            nb[i] = std::sqrt(bx[i] * bx[i] + by[i] * by[i] + bz[i] * bz[i]);
        }
        for(int i = 1; i + 1 < n; ++i) {
            const double dot = bx[i - 1] * bx[i] + by[i - 1] * by[i] + bz[i - 1] * bz[i];
            double c = -dot / (nb[i - 1] * nb[i] + 1e-9);
            c = std::min(1.0, std::max(-1.0, c));
            theta[i] = std::acos(c) * 180.0 / M_PI;
        }
        for(int i = 1; i + 2 < n; ++i) {
            // n1 = b[i-1] x b[i], n2 = b[i] x b[i+1], m1 = n1 x (b[i] / |b[i]|)
            const double n1x = by[i - 1] * bz[i] - bz[i - 1] * by[i], n1y = bz[i - 1] * bx[i] - bx[i - 1] * bz[i], n1z = bx[i - 1] * by[i] - by[i - 1] * bx[i];
            const double n2x = by[i] * bz[i + 1] - bz[i] * by[i + 1], n2y = bz[i] * bx[i + 1] - bx[i] * bz[i + 1], n2z = bx[i] * by[i + 1] - by[i] * bx[i + 1];
            const double s = 1.0 / (nb[i] + 1e-9), ux = bx[i] * s, uy = by[i] * s, uz = bz[i] * s;
            const double m1x = n1y * uz - n1z * uy, m1y = n1z * ux - n1x * uz, m1z = n1x * uy - n1y * ux;
            const double xx = n1x * n2x + n1y * n2y + n1z * n2z;
            const double yy = m1x * n2x + m1y * n2y + m1z * n2z;
            tau[i] = -std::atan2(yy, xx) * 180.0 / M_PI;
        }
    }
    std::vector<int> cls(n, 3);
    for(int i = 0; i < n; ++i) {
        if(std::isnan(theta[i]) || std::isnan(tau[i])) continue;
        cls[i] = 2;
        if(theta[i] > 80 && theta[i] < 100 && tau[i] > 30 && tau[i] < 75) cls[i] = 0;
        else if(theta[i] > 105 && std::fabs(tau[i]) > 150) cls[i] = 1;
    }
    // the nearest CA at least 6 apart; the first of equals, as numpy's argmin
    std::vector<int> part(n, -1);
    if(n > 6)
        for(int i = 0; i < n; ++i) {
            double bestd = std::numeric_limits<double>::infinity();
            int bestj = -1;
            for(int j = 0; j < n; ++j) {
                if(std::abs(i - j) < 6) continue;
                const double dx = x[i] - x[j], dy = y[i] - y[j], dz = z[i] - z[j];
                const double d = std::sqrt(dx * dx + dy * dy + dz * dz);
                if(d < bestd) { bestd = d; bestj = j; }
            }
            part[i] = bestj;
        }
    static const int edges[4] = {10, 20, 40, 100};
    for(int i = 0; i < n; ++i) {
        if(cls[i] == 3 || part[i] < 0) continue;
        const int sep = std::abs(part[i] - i);
        int bucket = 0;
        while(bucket < 4 && sep >= edges[bucket]) ++bucket;
        out[i] = (unsigned char)std::min(14, cls[i] * 5 + bucket);
    }
    return out;
}

// A Foldseek _ca record (float32 x[L] y[L] z[L], or Coordinate16: per axis an int32 start and L-1 int16 differences,
// thousandths), as FoldseekDBRead::ReadEntry decodes it.
bool DecodeCA(const std::vector<char>& rec, size_t L, std::vector<double>& x, std::vector<double>& y, std::vector<double>& z)
{
    x.assign(L, 0); y.assign(L, 0); z.assign(L, 0);
    std::vector<double>* axes[3] = {&x, &y, &z};
    if(3 * L * sizeof(float) <= rec.size()) {
        const float* f = reinterpret_cast<const float*>(rec.data());
        for(int a = 0; a < 3; ++a) for(size_t i = 0; i < L; ++i) (*axes[a])[i] = f[a * L + i];
        return true;
    }
    if(3 * (sizeof(int32_t) + (L - 1) * sizeof(int16_t)) > rec.size()) return false;
    const char* data = rec.data();
    for(int a = 0; a < 3; ++a) {
        int32_t start; int64_t sum = 0; int16_t diff;
        memcpy(&start, data, 4); data += 4;
        (*axes[a])[0] = start / 1000.0;
        for(size_t i = 1; i < L; ++i) { memcpy(&diff, data, 2); data += 2; sum += diff; (*axes[a])[i] = (start + sum) / 1000.0; }
    }
    return true;
}

// the resident index and its queries The scan's resident token database with its key map and tracks.
struct LetterScanIndex {
    DeviceScan device;
    std::vector<Track> tracks;
    std::vector<int> rows_per;   // per track its letters and X
    Npy keys;                    // token entry -> the key of the database sgseek reads (-1: none)
};

namespace {

// The queries' codes per track as the scan reads them: 3Di letters from the view's <queries>_ss records, contact5d from
// the CA of its <queries>_ca records, each read by offset. Both handles closed on each way out.
class ScanQueries {
public:
    // learned tracks: the given query letters, or if none, computed here by the index's encoder (learned_model.bin)
    ScanQueries(const QueryView& view, const std::string& learned, const std::string& tokens)
    : view_(view), learned_(learned), tokens_(tokens),
      ssfd_(open((view.Database() + "_ss").c_str(), O_RDONLY)),
      cafd_(open((view.Database() + "_ca").c_str(), O_RDONLY)) {}
    ~ScanQueries() { if(ssfd_ >= 0) close(ssfd_); if(cafd_ >= 0) close(cafd_); }
    ScanQueries(const ScanQueries&) = delete;
    ScanQueries& operator=(const ScanQueries&) = delete;
    // a database without 3Di (QueryView::HasSs) has no <queries>_ss to open: learned tracks only
    bool Ok() const { return (ssfd_ >= 0 || !view_.HasSs()) && cafd_ >= 0; }
    size_t Size() const { return view_.Entries().size(); }
    unsigned int Key(size_t id) const { return (unsigned int)view_.Entries()[id].key; }
    // The 3Di record's residues (the record less its newline and terminator).
    size_t Length(size_t id) const { const size_t n = view_.Entries()[id].sslength; return n < 2? 0: n - 2; }
    // Whether the query has a 3Di record: one without is not scanned.
    bool HasLetters(size_t id) const { return view_.Entries()[id].sslength > 0; }
    // Query id's codes per track (X: the alphabet's size).
    bool Tokens(size_t id, const std::vector<Track>& tracks, std::vector<std::vector<unsigned char>>& qtok, std::string* why) {
        const QueryEntry& entry = view_.Entries()[id];
        const size_t L = Length(id);
        for(const Track& t: tracks)
            if(LearnedAlphabet(t.alphabet) && !LoadLearned(tracks, why)) return false;
        ss_.resize(entry.sslength);
        if(ssfd_ < 0) {
            for(const Track& t: tracks)
                if(t.alphabet == "3di") { *why = view_.Database() + " has no 3Di records (_ss) for the 3di track"; return false; }
            std::fill(ss_.begin(), ss_.end(), '\0');
        } else if(pread(ssfd_, ss_.data(), ss_.size(), entry.ssoffset) != (ssize_t)ss_.size()) {
            *why = "cannot read the 3Di record of query " + std::to_string(entry.key); return false;
        }
        const char* letters = ss_.data();
        qtok.assign(tracks.size(), {});
        for(size_t k = 0; k < tracks.size(); ++k) {
            if(tracks[k].alphabet == "3di") {
                qtok[k].resize(L);
                for(size_t i = 0; i < L; ++i) { const char* at = strchr(THREEDI, letters[i]); qtok[k][i] = (at && letters[i])? (unsigned char)(at - THREEDI): 20; }
            } else if(LearnedAlphabet(tracks[k].alphabet)) {
                const auto found = learnedat_.find(entry.key);
                if(found == learnedat_.end()) { *why = "no learned letters for query " + std::to_string(entry.key); return false; }
                const auto [offset, n] = found->second;
                if((size_t)n != L) { *why = "query " + std::to_string(entry.key) + "'s learned letters are " + std::to_string(n) + " for " + std::to_string(L) + " residues"; return false; }
                const unsigned char* from = learnedtok_[k].data() + offset;
                qtok[k].assign(from, from + L);
            } else {
                if(!entry.calength) { *why = "query " + std::to_string(entry.key) + " has no CA record"; return false; }
                rec_.resize(entry.calength);
                if(pread(cafd_, rec_.data(), rec_.size(), entry.caoffset) != (ssize_t)rec_.size() || !DecodeCA(rec_, L, x_, y_, z_)) {
                    *why = "cannot decode the CA record of query " + std::to_string(entry.key); return false;
                }
                qtok[k] = Contact5dTokens(x_, y_, z_);
            }
        }
        return true;
    }
private:
    // The given query letters (keys.npy, <alphabet>_tok.npy, <alphabet>_len.npy), read once; learnedtok_ by track.
    bool LoadLearned(const std::vector<Track>& tracks, std::string* why) {
        if(!learnedat_.empty() || tracks.empty()) return true;
        if(learned_.empty()) return EncodeLearned(tracks, why);
        Npy keys, lens;
        if(!ReadNpy(learned_ + "/keys.npy", keys, why)) return false;
        learnedtok_.assign(tracks.size(), {});
        bool first = true;
        for(size_t k = 0; k < tracks.size(); ++k) {
            if(!LearnedAlphabet(tracks[k].alphabet)) continue;
            Npy tok;
            if(!ReadNpy(learned_ + "/" + tracks[k].alphabet + "_tok.npy", tok, why)) return false;
            learnedtok_[k].assign(tok.data.begin(), tok.data.end());
            if(first) {
                if(!ReadNpy(learned_ + "/" + tracks[k].alphabet + "_len.npy", lens, why)) return false;
                first = false;
            }
        }
        if(keys.descr != "<i8" || lens.descr != "<i8" || keys.count() != lens.count()) { *why = "the query letters' keys and lengths are int64 of one length"; return false; }
        const int64_t* K = reinterpret_cast<const int64_t*>(keys.data.data());
        const int64_t* N = reinterpret_cast<const int64_t*>(lens.data.data());
        long long offset = 0;
        for(size_t i = 0; i < keys.count(); ++i) { learnedat_[(unsigned int)K[i]] = {offset, N[i]}; offset += N[i]; }
        return true;
    }
    // Every query's learned letters on the device by the index's encoder; timed as stage1-scan-letters.
    bool EncodeLearned(const std::vector<Track>& tracks, std::string* why) {
        HostLedger::Scope lettering("stage1-scan-letters");
        LetterWeights weights;
        LetterEncoder encoder;
        if(!weights.Read(tokens_ + "/learned_model.bin", why) || !encoder.Load(weights, why)) return false;
        std::vector<float> ca;
        std::vector<long long> offsets(1, 0);
        std::vector<unsigned int> keys;
        for(size_t id = 0; id < Size(); ++id) {
            if(!HasLetters(id)) continue;
            const QueryEntry& entry = view_.Entries()[id];
            const size_t L = Length(id);
            if(!entry.calength) { *why = "query " + std::to_string(entry.key) + " has no CA record"; return false; }
            rec_.resize(entry.calength);
            if(pread(cafd_, rec_.data(), rec_.size(), entry.caoffset) != (ssize_t)rec_.size() || !DecodeCA(rec_, L, x_, y_, z_)) {
                *why = "cannot decode the CA record of query " + std::to_string(entry.key); return false;
            }
            for(size_t i = 0; i < L; ++i) { ca.push_back((float)x_[i]); ca.push_back((float)y_[i]); ca.push_back((float)z_[i]); }
            offsets.push_back(offsets.back() + (long long)L);
            keys.push_back((unsigned int)entry.key);
        }
        for(const Track& t: tracks)
            if(LearnedFactor(t.alphabet) >= encoder.Tracks()) {
                *why = "the index's encoder has " + std::to_string(encoder.Tracks()) + " factors: no " + t.alphabet; return false;
            } else if(LearnedAlphabet(t.alphabet) && encoder.Size(LearnedFactor(t.alphabet)) != t.size) {
                *why = t.alphabet + "_matrix.npy has " + std::to_string(t.size) + " letters, the encoder's factor " +
                       std::to_string(encoder.Size(LearnedFactor(t.alphabet)));
                return false;
            }
        std::vector<std::vector<unsigned char>> letters;
        if(keys.size() && !encoder.Letters(ca.data(), offsets, letters, why)) return false;
        learnedtok_.assign(tracks.size(), {});
        for(size_t k = 0; k < tracks.size(); ++k)
            if(LearnedAlphabet(tracks[k].alphabet) && !letters.empty()) learnedtok_[k] = letters[LearnedFactor(tracks[k].alphabet)];
        for(size_t q = 0; q < keys.size(); ++q) learnedat_[keys[q]] = {offsets[q], offsets[q + 1] - offsets[q]};
        return true;
    }
    const QueryView& view_;
    std::string learned_, tokens_;
    std::unordered_map<unsigned int, std::pair<long long, long long>> learnedat_;
    std::vector<std::vector<unsigned char>> learnedtok_;
    int ssfd_ = -1, cafd_ = -1;
    std::vector<char> ss_, rec_;
    std::vector<double> x_, y_, z_;
};

// The plain query's profile: per track its letters' rows, Score2 over every query position.
void PlainProfile(const std::vector<Track>& tracks, const std::vector<std::vector<unsigned char>>& qtok, int L,
                  std::vector<float>& profile)
{
    int rows = 0;
    for(const Track& t: tracks) rows += t.size + 1;
    profile.assign((size_t)rows * L, 0.f);
    int row0 = 0;
    for(size_t k = 0; k < tracks.size(); ++k) {
        for(int l = 0; l <= tracks[k].size; ++l)
            for(int i = 0; i < L; ++i)
                profile[(size_t)(row0 + l) * L + i] = (float)Score2(tracks[k], qtok[k][i], l);
        row0 += tracks[k].size + 1;
    }
}

}// namespace

bool RunLetterScan(const PrefilterOptions& options, CandidateList& list, std::string* reason)
{
    auto fail = [reason](const std::string& why) { if(reason) *reason = why; return false; };
    std::string why;
    auto index = std::make_shared<LetterScanIndex>();
    std::vector<Track>& tracks = index->tracks;
    if(!ParseTracks(options.scan.tracks, tracks, &why)) return fail(why);
    for(const Track& t: tracks) if(t.alphabet == "aa") return fail("the scan has no aa track");
    // the resident index: the tracks' token arrays, the lengths, the rfs keys
    std::vector<Npy> toks(tracks.size());
    std::vector<std::vector<unsigned char>> taken;  // the tracks' letters taken from the coarse letters
    Npy lens;
    Npy& keys = index->keys;
    std::vector<int> lengths;
    std::vector<long long> offsets;
    {
        HostLedger::Scope loading("stage1-scan-load");
        if(!ReadNpy(options.scan.keys, keys, &why)) return fail(why);
        if(keys.descr != "<i8") return fail("the scan's key array is int64");
        const int64_t* rowkey = reinterpret_cast<const int64_t*>(keys.data.data());
        struct stat st;
        const bool files = stat((options.scan.tokens + "/" + tracks[0].alphabet + "_tok.npy").c_str(), &st) == 0;
        long long total = 0;
        ScanTargets targets;
        if(files) {
            for(size_t k = 0; k < tracks.size(); ++k)
                if(!ReadNpy(options.scan.tokens + "/" + tracks[k].alphabet + "_tok.npy", toks[k], &why)) return fail(why);
            if(!ReadNpy(options.scan.tokens + "/" + tracks[0].alphabet + "_len.npy", lens, &why)) return fail(why);
            if(lens.descr != "<i8") return fail("the scan's length array is int64");
            for(auto& t: toks) if(t.descr != "|u1" || t.count() != toks[0].count()) return fail("the scan's token arrays are bytes of one length per track");
            if(keys.count() != lens.count()) return fail("the scan's key map has " + std::to_string(keys.count()) + " entries for " + std::to_string(lens.count()) + " targets");
            const int64_t* L = reinterpret_cast<const int64_t*>(lens.data.data());
            lengths.resize(lens.count()); offsets.resize(lens.count());
            for(size_t i = 0; i < lens.count(); ++i) { lengths[i] = (int)L[i]; offsets[i] = total; total += L[i]; }
            if((size_t)total != toks[0].count()) return fail("the scan's lengths do not sum to its tokens");
            for(size_t k = 0; k < tracks.size(); ++k) targets.tokens[k] = reinterpret_cast<const unsigned char*>(toks[k].data.data());
        } else {
            // each representative's letters from the session's coarse letters, by its key
            const CoarseLetters* c = options.scan.letters;
            if(!c) return fail("no " + options.scan.tokens + "/" + tracks[0].alphabet + "_tok.npy and no coarse letters given (sgseek_coarse_tracks)");
            std::vector<long long> first(keys.count());
            lengths.resize(keys.count()); offsets.resize(keys.count());
            for(size_t i = 0; i < keys.count(); ++i) {
                const auto at = rowkey[i] < 0? c->entries.end(): c->entries.find((unsigned int)rowkey[i]);
                if(at == c->entries.end()) return fail("the coarse letters lack the scan's target " + std::to_string(rowkey[i]));
                first[i] = at->second.first; lengths[i] = at->second.second; offsets[i] = total; total += lengths[i];
            }
            taken.resize(tracks.size());
            for(size_t k = 0; k < tracks.size(); ++k) {
                const int f = LearnedFactor(tracks[k].alphabet);
                if(f < 0 || f >= (int)c->letters.size()) return fail("the coarse letters have no factor for track " + tracks[k].alphabet);
                taken[k].resize((size_t)total);
                for(size_t i = 0; i < keys.count(); ++i)
                    memcpy(taken[k].data() + offsets[i], c->letters[f] + first[i], (size_t)lengths[i]);
                targets.tokens[k] = taken[k].data();
            }
        }
        targets.tracks = (int)tracks.size(); targets.total = total; targets.targets = (int)keys.count();
        targets.offsets = offsets.data(); targets.lengths = lengths.data();
        if(!index->device.Load(targets, &why)) return fail(why);
    }
    const int64_t* rfskey = reinterpret_cast<const int64_t*>(keys.data.data());
    for(Track& t: tracks) {
        if(!LearnedAlphabet(t.alphabet)) continue;
        Npy m;
        if(!ReadNpy(options.scan.tokens + "/" + t.alphabet + "_matrix.npy", m, &why)) return fail(why);
        if(m.descr != "<i4" || m.shape.size() != 2 || m.shape[0] != m.shape[1] || m.shape[0] < 1 || m.shape[0] > 255)
            return fail(t.alphabet + "_matrix.npy is not a square int32 matrix of 1 to 255 letters");
        t.size = (int)m.shape[0];
        const int32_t* v = reinterpret_cast<const int32_t*>(m.data.data());
        t.matrix.assign(v, v + m.count());
    }
    for(const Track& t: tracks) index->rows_per.push_back(t.size + 1);

    if(!options.view) return fail("the letter scan has no queries");
    ScanQueries queries(*options.view, options.scan.queryletters, options.scan.tokens);
    if(!queries.Ok()) return fail("cannot read " + options.view->Database() + "_ss or _ca");
    list.clear();
    HostLedger::Scope scanning("stage1-scan");
    double kernelseconds = 0;
    std::vector<std::vector<unsigned char>> qtok;
    std::unordered_map<unsigned int, const std::vector<unsigned int>*> candidates;
    if(options.scan.candidates)
        for(const auto& row: *options.scan.candidates) candidates.emplace(row.first, &row.second);
    // every query's profile, then the scan over them all (shard by shard when the targets are; word candidates query by
    // query, the targets resident)
    std::vector<std::vector<float>> profiles;
    std::vector<int> lengths_q;
    std::vector<std::vector<unsigned int>> selected;
    for(size_t id = 0; id < queries.Size(); ++id) {
        if(!queries.HasLetters(id)) continue;
        const unsigned int key = queries.Key(id);
        const size_t L = queries.Length(id);
        if(!queries.Tokens(id, tracks, qtok, &why)) return fail(why);
        list.emplace_back(key, std::vector<unsigned int>());
        profiles.emplace_back();
        lengths_q.push_back((int)L);
        if(L > 0) PlainProfile(tracks, qtok, (int)L, profiles.back());
        if(options.scan.candidates) {
            auto found = candidates.find(key);
            if(L > 0 && found == candidates.end()) return fail("word candidates lack query " + std::to_string(key));
            selected.emplace_back(L > 0? *found->second: std::vector<unsigned int>());
        }
    }
    std::vector<std::vector<int>> rankedall;
    std::vector<std::vector<float>> bestall;
    const auto started = std::chrono::steady_clock::now();
    if(options.scan.candidates) {
        rankedall.resize(profiles.size()); bestall.resize(profiles.size());
        for(size_t q = 0; q < profiles.size(); ++q) {
            if(lengths_q[q] <= 0) continue;
            const std::vector<int> pick(selected[q].begin(), selected[q].end());
            if(!index->device.Scan(profiles[q].data(), lengths_q[q], index->rows_per.data(), (int)tracks.size(), (int)options.scan.list,
                                   rankedall[q], bestall[q], &why, &pick))
                return fail(why);
        }
    } else {
        std::vector<const float*> views(profiles.size());
        for(size_t q = 0; q < profiles.size(); ++q) views[q] = profiles[q].data();
        if(!index->device.ScanMany(views, lengths_q, index->rows_per.data(), (int)tracks.size(), (int)options.scan.list,
                                   rankedall, bestall, &why))
            return fail(why);
    }
    kernelseconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    for(size_t q = 0; q < profiles.size(); ++q) {
        std::vector<unsigned int>& targets = list[q].second;
        for(const int t: rankedall[q]) {
            if(rfskey[t] < 0) continue;
            targets.push_back((unsigned int)rfskey[t]);
        }
    }
    HostLedger::Add("stage1-scan-kernel", kernelseconds);
    return true;
}
