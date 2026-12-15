/* The coarse alignment in this process */
#ifndef __CoarseAlign_h__
#define __CoarseAlign_h__

#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "prefilter/Prefilter.h"

// A pair's local alignment as Foldseek's structurealign reports it: window (0-based, inclusive), runs (q0, t0, len),
// and the TM-score (by alignment length) and mean LDDT that make its structure bits.
struct CoarseLocal {
    bool traced = false;
    int qs = -1, qe = -1, ts = -1, te = -1;
    std::vector<int> runs;
    double tm = 0.0, lddt = 0.0;
};

// The coarse alignment's letters given directly (sgseek_coarse_tracks) in place of the database's 3Di
struct CoarseLetters {
    std::unordered_map<unsigned int, std::pair<long long, int>> entries;
    std::vector<const unsigned char*> letters;
    long long total = 0;  // residues a track
};
struct CoarseTracks {
    std::vector<int> sizes;
    std::vector<std::vector<short>> matrices;      // sizes[f]^2 entries, [target letter][query letter]
    std::vector<int> bias;
    double aafactor = 0.0;
    int gapopen = 0, gapextend = 0;
    CoarseLetters targets, queries;  // the queries' own when the two databases differ (apart), else the targets'
    bool apart = false;
    const CoarseLetters& Queries() const { return apart? queries: targets; }
    int Rows() const;  // the letters of the amino acids and every track (the rows the scoring stages)
};

// The coarse alignment's options: the prefilter's (the queries' view, Foldseek's databases and line), and its own.
struct CoarseReserve { size_t upload = 0, starts = 0; };
struct CoarseOptions: PrefilterOptions {
    // For every delivered pair, its gapped alignment's backtrace and the superposition of the aligned CA pairs
    // (Kabsch), delivered as twelve floats per key (rotation row-major, translation
    bool starts = false;
    // The device memory computed for the call beside the search's arena (CoarseDeviceReserve)
    CoarseReserve reserve;
    // The targets' database the alignment reads in place of the plan's (the local alignments': <rfs>_seq); empty: the
    // plan's target
    std::string sequences;
    // With starts: each pair's complete local alignment, delivered after onquery in onquery's key order; null: none.
    std::function<void(unsigned int, const std::vector<unsigned long long>&, const std::vector<CoarseLocal>&)> local;
    // the letters given directly (the tracks path); null: the database's 3Di (_ss) and Foldseek's matrices
    std::shared_ptr<const CoarseTracks> tracks;
    // with local: counts of pairs traced again and the most runs of a pair (null: not counted)
    unsigned long long* tracedagain = nullptr;
    int* mostruns = nullptr;
};

// a coarse alignment group closes when its pairs reach this: one device launch (RunCoarseAlign)
constexpr size_t kCoarseGroupPairs = 65536;
// the 3Di and amino-acid alphabets' size, the profiles' rows (Foldseek's matrices; the coarse alignment checks it)
constexpr int kCoarseAlphabet = 21;

// The device memory a coarse alignment of a list needs beside the search's arena, from the list and the entries'
// lengths
CoarseReserve CoarseDeviceReserve(const CoarseOptions& options, const CandidateList& list, bool starts,
                                  std::string* reason,
                                  const std::unordered_map<unsigned long long, FoldseekDBEntry>* table = nullptr);

// The coarse alignment on the device in place of Foldseek's alignment step
int RunCoarseAlign(
    const CoarseOptions& options, size_t topn,
    const std::function<void(unsigned int querykey, const std::vector<unsigned long long>& keys,
                             const std::vector<float>& starts, const std::vector<int>& scores)>& onquery,
    std::string* reason, const CandidateList& list);

// The matrices the coarse alignment builds from the options' line
bool CoarseTracksValid(const CoarseTracks& tracks, std::string* reason);

bool CoarseMatrices(const CoarseOptions& options, double aafactor, short* mat3di, short* mataa, unsigned char* code3di,
                    double* backaa, int* gaps, std::string* reason);

#endif// __CoarseAlign_h__
