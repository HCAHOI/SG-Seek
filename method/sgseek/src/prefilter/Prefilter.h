/* The prefilter in this process: each query's list of representatives, * from our letter scan, with no structure
 * alignment. * */
#ifndef __Prefilter_h__
#define __Prefilter_h__

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "foldseek/FoldseekPlan.h"
#include "libgenp/gdats/FoldseekDBIndex.h"

// A candidate list: each query's key and its targets' keys in order, the queries in the order the list is read.
using CandidateList = std::vector<std::pair<unsigned int, std::vector<unsigned int>>>;

struct CoarseLetters;

struct PrefilterOptions: FoldseekOptions {
    // The call's queries: a view of the query database, read in its order.
    std::shared_ptr<const QueryView> view;
    // The letter scan
    struct { std::string tokens, keys, tracks = "3di:1,contact5d:1", queryletters; size_t list = 2000;
             const CandidateList* candidates = nullptr; const CoarseLetters* letters = nullptr; } scan;
};

// The letter scan: the token database resident on the device, each query of the view tokenized and scanned in the
// view's order, its first `scan.list` targets into list.
bool RunLetterScan(const PrefilterOptions& options, CandidateList& list, std::string* reason);

// The segment search (--segment-index)
struct SegmentSearchOptions {
    std::shared_ptr<const QueryView> view;
    std::string index, keys, weights, record;
    // the queries' vectors by the index's vector head, given (keys.npy int64, vectors.npy float32 [queries][128]: the
    // encoder's pass that lettered them, coarse_letters.query_tracks) in place of embedding them here
    std::string queryvectors;
    size_t top = 500;
};

// Each query of the view of at least 4 residues embedded whole by Progres's EGNN on the device and its `top`
// representatives by best-segment cosine into list, in the view's order (segment_index.search_list's list).
bool RunSegmentSearch(const SegmentSearchOptions& options, CandidateList& list, std::string* reason);

// Whether a segment index carries its own vector head: <index>/vector_head.bin, with the trunk's encoder at
// <index>/encoder.bin (segment_index.build with a model that has the head).
bool SegmentIndexHasHead(const std::string& index);

// The sequence bypass's prefilter (algorithms.sgseek.sequence_bypass)
long long RunAaPrefilter(const std::string& query, const std::string& target, size_t maxseqs, const std::string& out,
                         std::string* reason);

// The sequence bypass's prefilter by our scan: each query's top maxseqs target entries above cut (counts[q] filled), on
// a least-priority stream, scans waiting at the scan gate.
long long RunAaScan(const std::string& tokens, const unsigned char* letters, const long long* offsets, long long nq,
                    long long maxseqs, int cut, long long* counts, int* entries, float* scores, double* seconds,
                    std::string* reason);

// RunAaScan in parts: load once (AaScanOpen), scan batches (AaScanRun), close. One thread per handle at a time.
struct AaScanIndex;
AaScanIndex* AaScanOpen(const std::string& tokens, double* seconds, std::string* reason);
long long AaScanRun(AaScanIndex* index, const unsigned char* letters, const long long* offsets, long long nq,
                    long long maxseqs, int cut, long long* counts, int* entries, float* scores, double* seconds,
                    std::string* reason);
void AaScanClose(AaScanIndex* index);

// Codes and masks n target entries into codes at the same offsets; the number of residues masked.
long long AaTokens(const unsigned char* letters, const long long* offsets, long long n, unsigned char* codes);

// The tests' reference for AaScore (AaReference.cpp): MMseqs2's tables, bias, mask and gapped statistics.
bool AaReferenceTables(unsigned char* code, short* blosum, double* background, double* ratio);
bool AaReferenceBias(const unsigned char* codes, int n, float* bias);
bool AaReferenceMask(const char* letters, int n, unsigned char* codes);
bool AaReferenceStats(const double* scores, const double* qlens, long long n, long long dbresidues, double* evalue,
                      double* bits);

#endif// __Prefilter_h__
