/* Compute coarse scores and traceback on the GPU, then fit query coordinates onto targets. */
#ifndef __cucoarse_cuh__
#define __cucoarse_cuh__

#include <algorithm>
#include <functional>
#include <string>

// One range of delivered pairs.
constexpr int kCoarsePart = 8192;

// A pair's device memory in the starts (CoarseOnDevice's ranges)
inline long long CoarsePairBytes(long long ql, long long tl)
{
    return 12 * (ql + tl) + 12 * (4 * std::max(ql, tl) + 11) + 1024;
}
inline long long CoarseDirBytes(long long ql, long long tl) { return (4 * std::max(ql, tl) + 9) * ql; }

struct CoarseBatch {
    int npairs = 0;
    const long long* pair = nullptr;      // [npairs]
    const float* qxyz = nullptr; long long qxyzn = 0;
    const long long* qxyzoff = nullptr;   // [npairs]
    const float* txyz = nullptr; long long txyzn = 0;
    const long long* txyzoff = nullptr;   // [npairs]
    int segcap = 64;
    float* tfm = nullptr;                 // [npairs * 12]
    char* status = nullptr;               // [npairs]
    int* n = nullptr;                     // [npairs]
    float* rmsd = nullptr; float* tmq = nullptr; float* tmt = nullptr;   // [npairs]
    int* nseg = nullptr;                  // [npairs]
    int* seg = nullptr;                   // [npairs * segcap * 3]
    // the device memory the call may use (0: unbounded): the pairs go in ranges that fit it, or fit what the device has
    // free if that is less (CoarseOnDevice)
    size_t budget = 0;
    // The sequence alignment's outputs (SeqAlignOnDevice
    int* window = nullptr;                // [npairs * 5]
    int* alnlen = nullptr;                // [npairs]
    bool tmsearch = false;
    // with tmsearch, the pairs searched: those whose aligned pairs reach this fraction of the longer chain (min(qTM,
    // tTM) is at most that fraction); the others' TM-scores -1
    float tmcover = 0.0f;
    // with tmsearch: tmq normalised by the alignment window's length instead of the query's; tmt not searched (0)
    bool tmalign = false;
};

// The starts of a range, inside ScoreOnDevice's onqueries callback (its device arrays and stream).
bool CoarseOnDevice(CoarseBatch& batch,
    const std::function<bool(int, int, int, int, int, int)>& coverage, std::string* reason);

// A list's pairs for the amino-acid alignment alone (SeqAlignOnDevice), plain arrays the host fills.
struct SeqAlignBatch {
    int nqueries = 0;
    const int* qlen = nullptr;                 // [nqueries]
    const long long* qprofoff = nullptr;       // [nqueries]
    long long profentries = 0;
    const short* prof = nullptr;
    const float* qxyz = nullptr; long long qxyzn = 0;
    const long long* qxyzoff = nullptr;        // [nqueries]
    int npairs = 0;
    const int* pair_query = nullptr;           // [npairs]
    const long long* tseqoff = nullptr;        // [npairs]
    const int* tlen = nullptr;                 // [npairs]
    long long tseqbytes = 0;
    const unsigned char* tseq = nullptr;
    const float* txyz = nullptr; long long txyzn = 0;
    const long long* txyzoff = nullptr;        // [npairs]
    int gap_open = 0, gap_extend = 0, maxqlen = 0;
    int segcap = 64;
    float tmcover = 0.0f;  // the TM-scores of the pairs whose aligned pairs reach this fraction of the longer chain
    long long budget = 0;  // the most the alignment's ranges take of the device beside the batch (0: what it has free)
    // out, a pair's
    char* status = nullptr; int* window = nullptr; int* alnlen = nullptr; int* n = nullptr;
    float* tmq = nullptr; float* tmt = nullptr; int* nseg = nullptr; int* seg = nullptr;
};

// The pairs' local alignment with its backtrace as MMseqs2's `align` computes it in alignment mode 3 (the end cell, the
// start from the reversed pass, banded_sw's traceback
bool SeqAlignOnDevice(SeqAlignBatch& batch, std::string* reason);

// What the current device has free now (and its default pool holds unused): a sequence alignment call's room.
long long SeqAlignDeviceRoom();

// The bytes the current device's default pool reserves now, and the pool trimmed back to (at least) that many
long long SeqAlignPoolReserved();
void SeqAlignPoolTrim(long long keep);

#endif// __cucoarse_cuh__
