/* The segment search on the device, in this process */
#ifndef __cuseg_cuh__
#define __cuseg_cuh__

#include <cstdint>
#include <string>
#include <vector>

// Progres's model: 68 node features, 128-d nodes, six layers (edge MLP 257 -> 256 -> 64, node MLP 192 -> 256 -> 128
// with the residual), node and graph decoders 128 -> 128 -> 128.
constexpr int CUSEG_FEATURES = 68, CUSEG_DIM = 128, CUSEG_HIDDEN = 256, CUSEG_MESSAGE = 64, CUSEG_LAYERS = 6;
constexpr int CUSEG_POS = 64;  // the sinusoidal residue-index encoding: 32 sines then 32 cosines

// The weights as torch's Linear keeps them: weight [out][in] row-major, bias [out]; inv_freq the encoding's 32
// frequencies as torch computed them (segment_index.export_native writes all of it).
struct SegWeights {
    struct Linear { std::vector<float> w, b; };
    Linear nodeenc;
    struct Layer { Linear edge0, edge3, node0, node3; } layers[CUSEG_LAYERS];
    Linear nodedec0, nodedec3, graphdec0, graphdec4;
    std::vector<float> invfreq;
};

class SegmentEngine {
public:
    SegmentEngine();
    ~SegmentEngine();
    SegmentEngine(const SegmentEngine&) = delete;
    SegmentEngine& operator=(const SegmentEngine&) = delete;
    // The weights onto the device; false with reason.
    bool LoadWeights(const SegWeights& weights, std::string* reason);
    // The segment index onto the device: emb [segments][128] float16 bits, segments grouped by representative, the
    // representatives' ranges repoff [reps + 1]; uploaded through pinned buffers part by part.
    bool LoadIndex(const uint16_t* emb, size_t segments, const std::vector<long long>& repoff, std::string* reason);
    // The same with int8 embeddings, each segment's vector scale[s] * emb[s][:]: scored as such, held as int8.
    bool LoadIndex(const int8_t* emb, const float* scale, size_t segments, const std::vector<long long>& repoff,
                   std::string* reason);
    // Product codes [segments][M], 256 centroids per subspace; books [M][256][128/M]. Centroids are rounded to half, as
    // the decoded-PQ reference stores them. Scores use query-specific inner-product lookup tables.
    bool LoadPQ(const uint8_t* codes, const float* books, int M, size_t segments,
                const std::vector<long long>& repoff, std::string* reason);
    // The binary codes in place of the vectors
    bool LoadBinary(const uint32_t* bits, const float* invf, const int8_t* emb, const float* scale, size_t segments,
                    const std::vector<long long>& repoff, int pool, std::string* reason);
    // Unit-length embeddings [queries][128] of the queries' Cα (xyz per residue, query q at offsets[q] ..
    // offsets[q+1]), each embedded as a structure of its own.
    bool Embed(const float* ca, const std::vector<long long>& offsets, std::vector<float>& out, std::string* reason);
    // Per query its top representatives by best-segment cosine, the query's embedding rounded to float16 and each
    // cosine rounded to float16 as torch's half matmul gives it; ordered by score, then representative.
    bool Search(const std::vector<float>& embeddings, int queries, int top, std::vector<std::vector<int>>& rows,
                std::string* reason);
private:
    struct Impl;
    Impl* impl_;
};

#endif// __cuseg_cuh__
