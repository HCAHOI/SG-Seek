/* The coarse alignment's scoring on the device: Foldseek's 3Di+AA local * alignment score (its structurealign in
 * score-only mode) for every * (query, candidate) pair, forward query and reversed query. * */
#ifndef __cuscore_cuh__
#define __cuscore_cuh__

#include <string>
#include <functional>

// The profiles' alphabet (rows a query's profile has).
constexpr int CUSCORE_ALPHABET = 21;
// The most target tracks a cell's score sums (the amino acids and up to three letter tracks: the tracks path).
constexpr int CUSCORE_MAX_TRACKS = 4;

// The device memory a scoring launch's warps carry their strips' boundary columns in, at most (the resident warps times
// two ints a row of the launch's longest query: 12 MB at 582 rows, 25 MB at 1,200).
constexpr long long CUSCORE_CARRY_BYTES = 32LL << 20;

// The bytes a scoring call uploads (ScoreOnDevice)
inline long long ScoreUploadBytes(long long nqueries, long long profentries, long long tseqbytes, long long npairs,
                                  int profiles = 4, int tracks = 2, long long matrices = 0)
{
    return nqueries * (4 + 8) + profentries * 2 * profiles + tseqbytes * tracks + npairs * (4 * 4 + 8 + 8 + 8) +
           matrices * 2;
}

// One batch of pairs, plain arrays the host fills.
struct ScoreBatch {
    int nqueries = 0;
    const int* qlen = nullptr;                 // [nqueries]
    const long long* qprofoff = nullptr;       // [nqueries] offset of the profile (alphabet × qlen entries)
    long long profentries = 0;                 // entries in each profile array
    const short* prof_aa = nullptr;
    const short* prof_3di = nullptr;
    const short* rprof_aa = nullptr;
    const short* rprof_3di = nullptr;
    long long npairs = 0;
    const int* pair_query = nullptr;           // [npairs]
    const long long* tseqoff = nullptr;        // [npairs]
    const int* tlen = nullptr;                 // [npairs]
    long long tseqbytes = 0;                   // bytes in each target sequence array
    const unsigned char* tseq_aa = nullptr;
    const unsigned char* tseq_3di = nullptr;
    int gap_open = 0, gap_extend = 0;
    int maxqlen = 0;
    int* score_fwd = nullptr;                  // [npairs] out
    int* score_rev = nullptr;                  // [npairs] out
    // The tracks path (single): ntracks tracks, the amino acids' first, track t of tsize[t] letters scored by its
    // matrix tmat[t] ([target letter][query letter]).
    bool single = false;
    int rows = CUSCORE_ALPHABET;
    int ntracks = 2;
    const unsigned char* tseq_x[CUSCORE_MAX_TRACKS - 2] = {};
    const short* tmat[CUSCORE_MAX_TRACKS] = {};
    int tsize[CUSCORE_MAX_TRACKS] = {};
};

// The tracks path's profile rows a query: the cell's bias, then the letters of each track.
inline int ScoreProfileRows(int ntracks) { return 1 + ntracks; }

// The shared memory the tracks path's matrices take staged on the device (2-byte entries), at most
// CUSCORE_TRACK_MATRIX_BYTES.
constexpr long long CUSCORE_TRACK_MATRIX_BYTES = 48 * 1024;
inline long long ScoreMatrixBytes(const int* tsize, int ntracks)
{
    long long n = 0;
    for(int t = 0; t < ntracks; t++) n += (long long)tsize[t] * tsize[t];
    return (2 * n + 15) & ~15LL;
}

// The longest query the kernel carries in shared memory.
constexpr int CUSCORE_MAX_QUERY_LENGTH = 6000;

// Scores every pair on the current device and frees what it allocated; false with reason on failure.
bool ScoreOnDevice(const ScoreBatch& batch, std::string* reason,
    const std::function<void(int first, int end)>& onqueries = nullptr);

// Page-locked host memory for a scoring call's arrays, grown on demand and kept for the next call (locking memory costs
// milliseconds a call); pageable where the device cannot lock it.
class ScoreHostMemory {
public:
    ScoreHostMemory() = default;
    ~ScoreHostMemory() { Release(); }
    ScoreHostMemory(const ScoreHostMemory&) = delete;
    ScoreHostMemory& operator=(const ScoreHostMemory&) = delete;
    // at least bytes (what it held before not kept), or null
    void* Get(size_t bytes);
private:
    void Release();
    void* data_ = nullptr;
    size_t bytes_ = 0;
    bool pinned_ = false;
};

#endif// __cuscore_cuh__
