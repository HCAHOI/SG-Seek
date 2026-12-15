/* The amino-acid alignment of a list's pairs in this process */
#ifndef __SeqAlign_h__
#define __SeqAlign_h__

#include <string>

// A row's status, bits
constexpr int kSeqNoAlignment = 1, kSeqBlockAligner = 2, kSeqNoCA = 4;

// A pair's row (engine.SEQ_ROW)
struct SeqAlignRow {
    long long q, t;
    double evalue, qtm, ttm;
    int score, bits, qstart, qend, tstart, tend, alnlen, nmatch, nseg, qlen, tlen, status;
};
static_assert(sizeof(SeqAlignRow) == 88, "engine.SEQ_ROW is 88 bytes");

// The pairs (CSR as sgseek_align takes them
long long RunSeqAlign(const std::string& query, const std::string& target, const long long* qkeys,
                      const long long* offsets, long long nq, const long long* tkeys, int segcap, float tmcover,
                      long long dbresidues, long long budget, SeqAlignRow* rows, int* segs, double* seconds,
                      std::string* reason);

// Holds the two databases open across RunSeqAlign calls; SeqAlignRelease closes them. Not thread-safe: callers
// serialise.
bool SeqAlignHold(const std::string& query, const std::string& target, std::string* reason);
void SeqAlignRelease();

#endif// __SeqAlign_h__
