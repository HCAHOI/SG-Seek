/* The learned letters on the device: the encoder of * scripts/learned_letters.py, one letter per factor and
 * residue from * its CA trace. * */
#ifndef __culetters_cuh__
#define __culetters_cuh__

#include <functional>
#include <string>
#include <vector>

// learned_letters.py's constants: features per residue and neighbour, neighbours read, minimum separation.
constexpr int CULET_LOCAL = 27, CULET_NB = 41, CULET_K = 16, CULET_MINSEP = 3;

// The encoder's weights as learned_letters.export_native writes them (torch Linear layout: weight [out][in]): the
// neighbour layer, then one head per factor.
struct LetterWeights {
    struct Linear { int out = 0, in = 0; std::vector<float> w, b; };
    int hidden = 0;
    std::vector<int> sizes;          // letters per factor
    // nearest neighbours the model reads (NLL1 files: CULET_K)
    int neighbours = CULET_K;
    Linear local0, local2, nb0, nb2, nb4, att, mix0, mix2;
    // the second spatial layer (spatial2): messages from the first layer's neighbour embeddings and the neighbours'
    // states (nb2.0, nb2.2), their attention (att2) and the residual mix (mix2.0, mix2.2)
    bool spatial2 = false;
    Linear s2nb0, s2nb2, s2att, s2mix0, s2mix2;
    std::vector<Linear> head;
    // per factor its letter vectors [size][letterdim] (none at letterdim 0), the scan term's log scale and bias
    int letterdim = 0;
    std::vector<std::vector<float>> letters;
    float scanscale = 0.0f, scanbias = 0.0f;
    // Reads an export_native file; false with reason.
    bool Read(const std::string& path, std::string* reason);
};

// The vector head (scripts/segment_vectors.py's PoolHead) as learned_letters.export_vector_head writes it (NVH1)
struct VectorHeadWeights {
    int hidden = 0, width = 0, heads = 0, out = 0;
    LetterWeights::Linear pre0, pre2, att, proj;
    // Reads an export_vector_head file; false with reason.
    bool Read(const std::string& path, std::string* reason);
};

class LetterEncoder {
public:
    LetterEncoder();
    ~LetterEncoder();
    LetterEncoder(const LetterEncoder&) = delete;
    LetterEncoder& operator=(const LetterEncoder&) = delete;
    // The weights onto the device; false with reason.
    bool Load(const LetterWeights& weights, std::string* reason);
    // Every factor's letters of every structure (CA xyz, structure s at offsets[s] .. offsets[s + 1]), tracks[f] factor
    // f's; false with reason.
    bool Letters(const float* ca, const std::vector<long long>& offsets, std::vector<std::vector<unsigned char>>& tracks,
                 std::string* reason, long long residues = 1 << 14);
    // The vector head onto the device (its input width the encoder's); false with reason.
    bool LoadHead(const VectorHeadWeights& head, std::string* reason);
    // One unit vector [sets][VectorSize()] a set: set k the residues start[k] .. end[k] - 1 of structure owner[k],
    // pooled by the vector head from the trunk's states of the whole structure; false with reason.
    bool Vectors(const float* ca, const std::vector<long long>& offsets, const long long* owner, const long long* start,
                 const long long* end, long long sets, std::vector<float>& out, std::string* reason,
                 long long residues = 1 << 14);
    // Letters' tracks (when tracks is not null) and Vectors' vectors (when out is not null) from one pass of the trunk.
    bool Encode(const float* ca, const std::vector<long long>& offsets, std::vector<std::vector<unsigned char>>* tracks,
                const long long* owner, const long long* start, const long long* end, long long sets,
                std::vector<float>* out, std::string* reason, long long residues = 1 << 14);
    int Tracks() const { return (int)sizes_.size(); }
    int Size(int track) const { return sizes_[track]; }
    int VectorSize() const;
private:

    bool Trunk(const float* ca, const std::vector<long long>& offsets, long long residues, std::string* reason,
               const std::function<bool(size_t, size_t, const float*, long long)>& consume);
    struct Impl;
    Impl* impl_;
    std::vector<int> sizes_;
};

#endif// __culetters_cuh__
