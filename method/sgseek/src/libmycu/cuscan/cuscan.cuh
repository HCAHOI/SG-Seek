/* Scan resident structural-letter tokens with grouped ungapped DP and return the highest-scoring targets. */
#ifndef __cuscan_cuh__
#define __cuscan_cuh__

#include <string>
#include <vector>

// The token database: per track one byte per residue over every target (letter codes, X = the alphabet's size), targets
// addressed by offset and length into it.
struct ScanTargets {
    int tracks = 0;                        // 1 to 3
    long long total = 0;                   // residues per track
    const unsigned char* tokens[3] = {};   // [tracks][total]
    const long long* offsets = nullptr;    // [targets]
    const int* lengths = nullptr;          // [targets]
    int targets = 0;
    // one track instead as its letters 5 bits each, six to a 32-bit word, a target from a word of its own (word
    // ceil(length / 6) after the one before it; tokens and offsets unused)
    const unsigned* packed = nullptr;
    long long words = 0;
};

// A DeviceScan's stream: the legacy default stream, or a non-blocking least-priority stream that does not hold up work
// on other streams.
enum class ScanStream { Legacy, Background };

class DeviceScan {
public:
    explicit DeviceScan(ScanStream stream = ScanStream::Legacy);
    ~DeviceScan();
    DeviceScan(const DeviceScan&) = delete;
    DeviceScan& operator=(const DeviceScan&) = delete;
    // Uploads the token database and its length order, in shards when it exceeds the device's budget; false with reason
    // on failure.
    bool Load(const ScanTargets& targets, std::string* reason);
    // The query as a profile
    bool Scan(const float* profile, int m, const int* rows_per, int tracks, int topk,
              std::vector<int>& index, std::vector<float>& score, std::string* reason,
              const std::vector<int>* selected = nullptr);
    // Scan for each of several queries (profiles[q], lengths[q] positions
    bool ScanMany(const std::vector<const float*>& profiles, const std::vector<int>& lengths, const int* rows_per,
                  int tracks, int topk, std::vector<std::vector<int>>& index, std::vector<std::vector<float>>& score,
                  std::string* reason);
    // The shards Load made (1: every target resident; more: the caller's tokens outlive the scan).
    int Shards() const;
    // The longest query whose profile the kernel holds in shared memory (tiles of 512 positions); a longer query's
    // profile is read from global memory.
    static int MaxQueryLength(const int* rows_per, int tracks);
private:
    struct Impl;
    Impl* impl_;
};

#endif// __cuscan_cuh__
