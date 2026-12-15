/* Embed queries with the index's vector head or Progres, then rank representatives by their best segment score. */
#include "Prefilter.h"
#include "Letters.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "libmycu/culetters/culetters.cuh"
#include "libmycu/cuseg/cuseg.cuh"
#include "libutil/hostledger.h"

namespace {

// A .npy file mapped: its header parsed, its data in place (the 5M index's embeddings are 7.3 GB).
class MappedNpy {
public:
    ~MappedNpy() { if(map_ != MAP_FAILED && map_) munmap(map_, size_); if(fd_ >= 0) close(fd_); }
    bool Open(const std::string& path, std::string* reason) {
        fd_ = open(path.c_str(), O_RDONLY);
        struct stat st;
        if(fd_ < 0 || fstat(fd_, &st) != 0) { *reason = "cannot read " + path; return false; }
        size_ = (size_t)st.st_size;
        map_ = mmap(nullptr, size_, PROT_READ, MAP_SHARED, fd_, 0);
        if(map_ == MAP_FAILED) { *reason = "cannot map " + path; return false; }
        const char* p = static_cast<const char*>(map_);
        if(size_ < 10 || memcmp(p, "\x93NUMPY", 6) != 0) { *reason = path + " is not a .npy file"; return false; }
        size_t hlen = 0, at = 0;
        if(p[6] == 1) { uint16_t h; memcpy(&h, p + 8, 2); hlen = h; at = 10; }
        else { uint32_t h; memcpy(&h, p + 8, 4); hlen = h; at = 12; }
        size_t itemsize = 0;
        if(!NpyHeader(std::string(p + at, hlen), path, header_, itemsize, reason)) return false;
        data_ = p + at + hlen;
        if(at + hlen + header_.count() * itemsize > size_) { *reason = path + ": short file"; return false; }
        return true;
    }
    const Npy& Header() const { return header_; }
    const char* Data() const { return data_; }
private:
    int fd_ = -1;
    void* map_ = nullptr;
    size_t size_ = 0;
    Npy header_;
    const char* data_ = nullptr;
};

bool ReadFloats(const std::string& path, size_t count, std::vector<float>& out, std::string* reason)
{
    Npy a;
    if(!ReadNpy(path, a, reason)) return false;
    if(a.descr != "<f4" || a.count() != count) { *reason = path + ": not " + std::to_string(count) + " float32 values"; return false; }
    out.resize(count);
    memcpy(out.data(), a.data.data(), count * sizeof(float));
    return true;
}

// The weights segment_index.export_native writes: one .npy a tensor, named as torch's state dict names it.
bool ReadWeights(const std::string& dir, SegWeights& w, std::string* reason)
{
    auto lin = [&](const std::string& name, size_t out, size_t in, SegWeights::Linear& to) {
        return ReadFloats(dir + "/" + name + ".weight.npy", out * in, to.w, reason) &&
               ReadFloats(dir + "/" + name + ".bias.npy", out, to.b, reason);
    };
    if(!lin("node_enc", CUSEG_DIM, CUSEG_FEATURES, w.nodeenc)) return false;
    for(int k = 0; k < CUSEG_LAYERS; k++) {
        const std::string p = "layers." + std::to_string(k) + ".";
        SegWeights::Layer& l = w.layers[k];
        if(!lin(p + "edge_mlp.0", CUSEG_HIDDEN, 2 * CUSEG_DIM + 1, l.edge0) || !lin(p + "edge_mlp.3", CUSEG_MESSAGE, CUSEG_HIDDEN, l.edge3) ||
           !lin(p + "node_mlp.0", CUSEG_HIDDEN, CUSEG_DIM + CUSEG_MESSAGE, l.node0) || !lin(p + "node_mlp.3", CUSEG_DIM, CUSEG_HIDDEN, l.node3))
            return false;
    }
    return lin("node_dec.0", CUSEG_DIM, CUSEG_DIM, w.nodedec0) && lin("node_dec.3", CUSEG_DIM, CUSEG_DIM, w.nodedec3) &&
           lin("graph_dec.0", CUSEG_DIM, CUSEG_DIM, w.graphdec0) && lin("graph_dec.4", CUSEG_DIM, CUSEG_DIM, w.graphdec4) &&
           ReadFloats(dir + "/inv_freq.npy", CUSEG_POS / 2, w.invfreq, reason);
}

// A .npy of int64 or float32 values (the record of the queries' keys and embeddings).
bool WriteNpy(const std::string& path, const char* descr, const std::vector<size_t>& shape, const void* data, size_t bytes,
              std::string* reason)
{
    std::string dims;
    for(size_t s: shape) dims += std::to_string(s) + ", ";
    if(shape.size() > 1) dims.erase(dims.size() - 2);
    std::string header = std::string("{'descr': '") + descr + "', 'fortran_order': False, 'shape': (" + dims + "), }";
    header.append(64 - (10 + header.size() + 1) % 64, ' ');
    header += '\n';
    std::ofstream out(path, std::ios::binary);
    const uint16_t hlen = (uint16_t)header.size();
    out.write("\x93NUMPY\x01\x00", 8);
    out.write(reinterpret_cast<const char*>(&hlen), 2);
    out.write(header.data(), header.size());
    out.write(static_cast<const char*>(data), bytes);
    if(!out) { *reason = "cannot write " + path; return false; }
    return true;
}

}// namespace

bool SegmentIndexHasHead(const std::string& index)
{
    struct stat st;
    return stat((index + "/vector_head.bin").c_str(), &st) == 0;
}

bool RunSegmentSearch(const SegmentSearchOptions& options, CandidateList& list, std::string* reason)
{
    auto fail = [reason](const std::string& why) { if(reason) *reason = why; return false; };
    std::string why;
    list.clear();
    if(!options.view) return fail("the segment search has no queries");
    SegmentEngine engine;
    // the index's own vector head on its encoder's states, in place of Progres
    const bool pooled = SegmentIndexHasHead(options.index);
    // the queries' vectors given (the encoder's pass that lettered them), or embedded here
    const bool given = !options.queryvectors.empty();
    if(given && !pooled) return fail("given query vectors are the index's vector head's: " + options.index + " has none");
    LetterEncoder encoder;
    MappedNpy emb, owner, scale, bits, invf, pqcodes, pqbooks;
    Npy keys;
    size_t reps = 0, segments = 0;
    {
        HostLedger::Scope loading("seg-load");
        if(pooled && !given) {
            LetterWeights lw;
            VectorHeadWeights hw;
            if(!lw.Read(options.index + "/encoder.bin", &why) || !encoder.Load(lw, &why) ||
               !hw.Read(options.index + "/vector_head.bin", &why) || !encoder.LoadHead(hw, &why)) return fail(why);
            if(encoder.VectorSize() != CUSEG_DIM) return fail(options.index + "/vector_head.bin writes " + std::to_string(encoder.VectorSize()) + "-d vectors, the search reads " + std::to_string(CUSEG_DIM));
        } else if(!pooled) {
            SegWeights w;
            if(!ReadWeights(options.weights, w, &why) || !engine.LoadWeights(w, &why)) return fail(why);
        }
        if(!owner.Open(options.index + "/owner.npy", &why)) return fail(why);
        if(!ReadNpy(options.keys, keys, &why)) return fail(why);
        struct stat st;
        const bool pq = stat((options.index + "/pq-codes.npy").c_str(), &st) == 0;
        bool int8 = false;
        int M = 0;
        if(pq) {
            if(stat((options.index + "/pq-rotation.npy").c_str(), &st) == 0)
                return fail("native ADC currently accepts unrotated PQ only");
            if(!pqcodes.Open(options.index + "/pq-codes.npy", &why) ||
               !pqbooks.Open(options.index + "/pq-books.npy", &why)) return fail(why);
            const Npy& c = pqcodes.Header();
            const Npy& books = pqbooks.Header();
            if(c.descr != "|u1" || c.shape.size() != 2 || c.shape[1] < 1 || c.shape[1] > CUSEG_DIM ||
               CUSEG_DIM % c.shape[1]) return fail("PQ codes must be uint8 [segments][M], M dividing 128");
            M = (int)c.shape[1];
            if(books.descr != "<f4" || books.shape.size() != 3 || books.shape[0] != (size_t)M ||
               books.shape[1] != 256 || books.shape[2] != (size_t)(CUSEG_DIM / M))
                return fail("PQ books must be float32 [M][256][128/M]");
            segments = c.shape[0];
        } else {
            if(!emb.Open(options.index + "/emb.npy", &why)) return fail(why);
            const Npy& e = emb.Header();
            // float16, or int8 with each segment's scale (emb-scale.npy, float32)
            int8 = e.descr == "|i1";
            if((e.descr != "<f2" && !int8) || e.shape.size() != 2 || e.shape[1] != (size_t)CUSEG_DIM) return fail(options.index + "/emb.npy is not float16 or int8 [segments][128]");
            if(int8 && !scale.Open(options.index + "/emb-scale.npy", &why)) return fail(why);
            if(int8 && (scale.Header().descr != "<f4" || scale.Header().count() != e.shape[0])) return fail(options.index + "/emb-scale.npy is not float32, one per segment");
            segments = e.shape[0];
        }
        if(owner.Header().descr != "<i4" || owner.Header().count() != segments) return fail(options.index + "/owner.npy is not int32, one per segment");
        if(keys.descr != "<i8") return fail(options.keys + " is not int64");
        reps = keys.count();
        // each representative's segments, contiguous in the index
        const int32_t* own = reinterpret_cast<const int32_t*>(owner.Data());
        std::vector<long long> repoff(reps + 1, 0);
        for(size_t s = 0; s < segments; s++) {
            if(own[s] < 0 || (size_t)own[s] >= reps || (s && own[s] < own[s - 1])) return fail(options.index + "/owner.npy is not grouped by representative within the key map");
            repoff[own[s] + 1]++;
        }
        for(size_t r = 0; r < reps; r++) repoff[r + 1] += repoff[r];
        // binary codes beside the int8 vectors (bits.npy, bits-invf.npy and bits-pool, the rerank's pool a multiple of
        // the top): the codes on the device, the vectors reranking on the host
        if(pq) {
            if(!engine.LoadPQ(reinterpret_cast<const uint8_t*>(pqcodes.Data()), reinterpret_cast<const float*>(pqbooks.Data()),
                              M, segments, repoff, &why)) return fail(why);
        } else if(int8 && stat((options.index + "/bits.npy").c_str(), &st) == 0) {
            int pool = 0;
            std::ifstream(options.index + "/bits-pool") >> pool;
            if(!bits.Open(options.index + "/bits.npy", &why) || !invf.Open(options.index + "/bits-invf.npy", &why)) return fail(why);
            if(bits.Header().descr != "<u4" || bits.Header().count() != segments * (CUSEG_DIM / 32) ||
               invf.Header().descr != "<f4" || invf.Header().count() != segments || pool < 1)
                return fail(options.index + "/bits.npy is not uint32 [segments][4] with bits-invf.npy float32 and a pool in bits-pool");
            if(!engine.LoadBinary(reinterpret_cast<const uint32_t*>(bits.Data()), reinterpret_cast<const float*>(invf.Data()),
                                  reinterpret_cast<const int8_t*>(emb.Data()), reinterpret_cast<const float*>(scale.Data()),
                                  segments, repoff, pool, &why)) return fail(why);
        } else if(int8? !engine.LoadIndex(reinterpret_cast<const int8_t*>(emb.Data()), reinterpret_cast<const float*>(scale.Data()), segments, repoff, &why):
                 !engine.LoadIndex(reinterpret_cast<const uint16_t*>(emb.Data()), segments, repoff, &why)) return fail(why);
    }
    // the queries' CA, those of at least 4 residues (segment_index.read's)
    std::vector<float> ca;
    std::vector<long long> offsets(1, 0);
    std::vector<unsigned int> qkeys;
    {
        HostLedger::Scope reading("seg-read");
        const QueryView& view = *options.view;
        // the given vectors' queries: the same entries, with no CA read
        if(given) {
            for(const QueryEntry& entry: view.Entries()) {
                const size_t L = entry.sslength < 2? 0: entry.sslength - 2;
                if(L >= 4 && entry.calength) qkeys.push_back((unsigned int)entry.key);
            }
        } else {
            const int fd = open((view.Database() + "_ca").c_str(), O_RDONLY);
            if(fd < 0) return fail("cannot read " + view.Database() + "_ca");
            std::vector<char> rec;
            std::vector<double> x, y, z;
            for(const QueryEntry& entry: view.Entries()) {
                const size_t L = entry.sslength < 2? 0: entry.sslength - 2;
                if(L < 4 || !entry.calength) continue;
                rec.resize(entry.calength);
                if(pread(fd, rec.data(), rec.size(), entry.caoffset) != (ssize_t)rec.size() || !DecodeCA(rec, L, x, y, z)) {
                    close(fd);
                    return fail("cannot decode the CA record of query " + std::to_string(entry.key));
                }
                for(size_t i = 0; i < L; i++) { ca.push_back((float)x[i]); ca.push_back((float)y[i]); ca.push_back((float)z[i]); }
                offsets.push_back((long long)(ca.size() / 3));
                qkeys.push_back((unsigned int)entry.key);
            }
            close(fd);
        }
    }
    std::vector<float> embeddings;
    {
        HostLedger::Scope embedding("seg-embed");
        if(given) {
            // each query's row of the given vectors, by key
            Npy vk, vv;
            if(!ReadNpy(options.queryvectors + "/keys.npy", vk, &why) || !ReadNpy(options.queryvectors + "/vectors.npy", vv, &why))
                return fail(why);
            if(vk.descr != "<i8" || vv.descr != "<f4" || vv.shape.size() != 2 || vv.shape[0] != vk.count() ||
               vv.shape[1] != (size_t)CUSEG_DIM)
                return fail(options.queryvectors + ": keys.npy int64 and vectors.npy float32 [queries][" + std::to_string(CUSEG_DIM) + "]");
            const int64_t* K = reinterpret_cast<const int64_t*>(vk.data.data());
            const float* E = reinterpret_cast<const float*>(vv.data.data());
            std::unordered_map<unsigned int, size_t> row;
            for(size_t i = 0; i < vk.count(); i++) row.emplace((unsigned int)K[i], i);
            embeddings.resize(qkeys.size() * CUSEG_DIM);
            for(size_t q = 0; q < qkeys.size(); q++) {
                auto at = row.find(qkeys[q]);
                if(at == row.end()) return fail(options.queryvectors + " has no vector for query " + std::to_string(qkeys[q]));
                std::copy_n(E + at->second * CUSEG_DIM, CUSEG_DIM, embeddings.begin() + q * CUSEG_DIM);
            }
        } else if(pooled) {
            // each query one set, its whole chain
            const long long nq = (long long)qkeys.size();
            std::vector<long long> sowner(nq), sstart(nq, 0), send(nq);
            for(long long q = 0; q < nq; q++) { sowner[q] = q; send[q] = offsets[q + 1] - offsets[q]; }
            if(nq && !encoder.Vectors(ca.data(), offsets, sowner.data(), sstart.data(), send.data(), nq, embeddings, &why, 1 << 16))
                return fail(why);
        } else if(!engine.Embed(ca.data(), offsets, embeddings, &why)) return fail(why);
    }
    if(!options.record.empty()) {
        std::vector<long long> k(qkeys.begin(), qkeys.end());
        if(!WriteNpy(options.record + "-keys.npy", "<i8", {k.size()}, k.data(), k.size() * sizeof(long long), &why) ||
           !WriteNpy(options.record + "-emb.npy", "<f4", {qkeys.size(), (size_t)CUSEG_DIM}, embeddings.data(),
                     embeddings.size() * sizeof(float), &why)) return fail(why);
    }
    std::vector<std::vector<int>> rows;
    {
        HostLedger::Scope searching("seg-search");
        if(!engine.Search(embeddings, (int)qkeys.size(), (int)options.top, rows, &why)) return fail(why);
    }
    const int64_t* rfskey = reinterpret_cast<const int64_t*>(keys.data.data());
    for(size_t q = 0; q < qkeys.size(); q++) {
        list.emplace_back(qkeys[q], std::vector<unsigned int>());
        for(int r: rows[q]) list.back().second.push_back((unsigned int)rfskey[r]);
    }
    fprintf(stderr, "SEGMENT_SEARCH %zu queries x %zu representatives (%zu segments), top %zu, native%s\n",
            qkeys.size(), reps, segments, options.top, pooled? ", vector head": "");
    fflush(stderr);
    return true;
}
