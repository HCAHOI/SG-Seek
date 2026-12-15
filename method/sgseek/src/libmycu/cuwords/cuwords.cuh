/* The clustering's word index on the device: two-hit diagonal word * hits with adaptive word lengths, as
 * scripts/scan_mates.py's * GPUAdaptiveWordIndex (the reference) computes them, its lists equal. * */
#ifndef __cuwords_cuh__
#define __cuwords_cuh__

#include <cstddef>
#include <string>
#include <vector>

// Structures' letters (residue-major, step letters a residue, one or two bytes a letter, kept by the caller while the
// index lives; or track-major, each track's letters a row trackstride letters apart) indexed as windows: at each
// residue the word of its kmax letters, its first two valid.
class DeviceWords {
public:
    // letters: letterbytes 1 (uint8) or 2 (int16); structure i's letters start at step * (lens[0] + ..
    // trackstride > 0: track f's letter of residue r at letters[f * trackstride + r] (0: residue-major)
    DeviceWords(const void* letters, int letterbytes, const long long* lens, long long n, const int* sizes, int step,
                int kmax, int head, int band, long long trackstride = 0);
    ~DeviceWords();
    DeviceWords(const DeviceWords&) = delete;
    DeviceWords& operator=(const DeviceWords&) = delete;
    // false with the reason when the arguments were refused
    bool Ok(std::string* reason) const;
    // one segment of the structures' windows (in their order), merged with the segments before it
    bool Add(const long long* ids, long long nids, std::string* reason);

    struct Ranked {
        long long windows = 0;     // the queries' windows
        long long skipped = 0;     // windows that read no word
        long long postings = 0;    // postings read
        std::vector<long long> read;   // windows that read a word of k letters, k = 2..kmax
        std::vector<long long> offsets, targets, scores;   // the lists: query i's targets[offsets[i], offsets[i + 1])
        std::vector<long long> counts; // cap >= 0: each word length's counts over the windows, row k - 2, at most cap
    };
    // The queries' lists (cap < 0) or their windows' counts (cap >= 0).
    bool Rank(const long long* queries, long long nq, const long long* fresh, long long nfresh, long long top,
              const unsigned char* allowed, long long m, const long long* totals, long long ntotals, long long cap,
              long long part, Ranked& out, std::string* reason);

    size_t Resident() const;     // device bytes the segments hold
    size_t WindowBytes() const;  // a window's bytes in a segment
    long long Windows() const;   // windows held
    int Segments() const;
    // The device bytes an add of chunk residues or a rank part of part postings works in, at most (the segments a merge
    // makes are not counted: a merge is skipped when the device lacks them)
    static size_t Room(long long chunk, long long part);
    // The device's free memory and what its default memory pool holds unused
    static size_t DeviceFree();

private:
    struct Impl;
    Impl* impl_;
};

#endif// __cuwords_cuh__
