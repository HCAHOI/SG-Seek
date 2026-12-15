/* The letter scan's token helpers (LetterScan.cpp); its .npy header * reader is shared with the walk's graph
 * loader (polish/GraphWalk.cpp). * */
#ifndef __Letters_h__
#define __Letters_h__

#include <string>
#include <vector>

// A .npy file as the index build writes it (gpu_scan.pack_arrays, index_caches.make): dtype, shape, raw bytes.
struct Npy {
    std::string descr;
    std::vector<size_t> shape;
    std::vector<char> data;
    size_t count() const { size_t n = 1; for(size_t s: shape) n *= s; return n; }
};

bool ReadNpy(const std::string& path, Npy& out, std::string* reason);

// The dtype and shape an .npy header names (the dtypes the index build writes) into out, and the item size
// (polish/GraphWalk.cpp maps the graph's files with it).
bool NpyHeader(const std::string& header, const std::string& path, Npy& out, size_t& itemsize, std::string* reason);

// A track and its weight as --letter-scan-tracks names them ("3di:1,contact5d:1"), size the alphabet's letters without
// X.
struct Track { std::string alphabet; double weight; int size; std::vector<int> matrix; };
// A learned track's factor (learned_a 0, learned_b 1, ...), or -1.
inline int LearnedFactor(const std::string& a)
{
    return a.size() == 9 && a.compare(0, 8, "learned_") == 0 && a[8] >= 'a' && a[8] <= 'z'? a[8] - 'a': -1;
}
inline bool LearnedAlphabet(const std::string& a) { return LearnedFactor(a) >= 0; }
bool ParseTracks(const std::string& text, std::vector<Track>& tracks, std::string* reason);

// contact5's hand matrix in half-bits x 2 (codes 0..14).
int Contact5Twice(int a, int b);

// contact5d codes (0..14, X = 15) from CA coordinates, as alphabet_eval.tokens_contact5d.
std::vector<unsigned char> Contact5dTokens(const std::vector<double>& x, const std::vector<double>& y, const std::vector<double>& z);

// A Foldseek _ca record of L residues decoded to double coordinates.
bool DecodeCA(const std::vector<char>& rec, size_t L, std::vector<double>& x, std::vector<double>& y, std::vector<double>& z);

#endif// __Letters_h__
