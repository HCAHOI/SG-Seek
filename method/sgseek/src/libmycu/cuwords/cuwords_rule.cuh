/* The word index's rule, element by element (see cuwords.cuh): a * window's codes, a word's range in a sorted
 * segment, the word length * chosen, a hit's key. */
#ifndef __cuwords_rule_cuh__
#define __cuwords_rule_cuh__

#include <climits>

#if defined(__CUDACC__)
#   define WORDS_HD __host__ __device__ __forceinline__
#else
#   define WORDS_HD inline
#endif

namespace cuwords {

constexpr int kMaxLetters = 64;            // the longest word
constexpr long long kNoKey = LLONG_MAX;    // a posting not kept (the query itself, a target not allowed)
constexpr long long kDiagonals = 100000;   // a hit key's diagonal field, the reference's
constexpr long long kDiagonalBias = 50000;

// A word's letters: letter j has size[j] letters (a factor's, sizes cycled by residue), its X size[j] and past the end
// size[j] + 1, so base size[j] + 2.
struct Shape {
    int step = 1, kmax = 2, head = 2, band = 4;
    long long n = 0;
    int size[kMaxLetters] = {};
    long long span[kMaxLetters + 1] = {};
    long long tailspan[kMaxLetters + 1] = {};
};

// Python's // and % (torch's floor division and remainder)
WORDS_HD long long FloorDiv(long long a, long long b)
{
    const long long q = a / b;
    return (a % b != 0 && ((a < 0) != (b < 0)))? q - 1: q;
}
WORDS_HD long long FloorMod(long long a, long long b)
{
    const long long r = a % b;
    return (r != 0 && ((r < 0) != (b < 0)))? r + b: r;
}

// The first index in [lo, hi) whose value is at least v (hi if none)
WORDS_HD long long LowerBound(const long long* a, long long lo, long long hi, long long v)
{
    while(lo < hi) {
        const long long mid = lo + (hi - lo) / 2;
        if(a[mid] < v) lo = mid + 1; else hi = mid;
    }
    return lo;
}
WORDS_HD long long LowerBound(const int* a, long long lo, long long hi, long long v)
{
    while(lo < hi) {
        const long long mid = lo + (hi - lo) / 2;
        if((long long)a[mid] < v) lo = mid + 1; else hi = mid;
    }
    return lo;
}
// The first index in [lo, hi) whose value is above v
WORDS_HD long long UpperBound(const long long* a, long long lo, long long hi, long long v)
{
    while(lo < hi) {
        const long long mid = lo + (hi - lo) / 2;
        if(a[mid] <= v) lo = mid + 1; else hi = mid;
    }
    return lo;
}

// The window at letter `at` of a structure whose letters end at `end`: its code and tail; true when its first two
// letters are valid (the windows kept)
template<typename T>
WORDS_HD bool Window(const Shape& s, const T* tok, long long at, long long end, long long& code, int& tail)
{
    unsigned long long c = 0, t = 0;
    bool ok = true;
    for(int j = 0; j < s.kmax; j++) {
        const long long letter = at + j < end? (long long)tok[at + j]: (long long)s.size[j] + 1;
        if(j < 2) ok = ok && letter < s.size[j];
        if(j < s.head) c = c * (unsigned long long)(s.size[j] + 2) + (unsigned long long)letter;
        else t = t * (unsigned long long)(s.size[j] + 2) + (unsigned long long)letter;
    }
    code = (long long)c;
    tail = (int)(long long)t;
    return ok;
}

// Whether the k-letter word's last letter (k - 1) is valid
WORDS_HD bool LetterValid(const Shape& s, long long code, long long tail, int k)
{
    const long long prefix = k <= s.head? FloorDiv(code, s.span[k]): FloorDiv(tail, s.tailspan[k]);
    return FloorMod(prefix, (long long)s.size[k - 1] + 2) < s.size[k - 1];
}

// The longest word of the window whose letters are all valid (its first two are)
WORDS_HD int ValidLetters(const Shape& s, long long code, long long tail)
{
    int k = 2;
    while(k < s.kmax && LetterValid(s, code, tail, k + 1)) k++;
    return k;
}

// [lo, hi), the elements of a segment sorted by (code, tail) that share the window's first k - 1 letters, narrowed to
// those sharing its first k (a prefix range: what a search over the whole segment gives)
WORDS_HD void Narrow(const Shape& s, const long long* code, const int* tail, long long qcode, long long qtail, int k,
                     long long& lo, long long& hi)
{
    if(k <= s.head) {
        const long long scale = s.span[k];
        const long long prefix = FloorDiv(qcode, scale);
        const long long nlo = LowerBound(code, lo, hi, prefix * scale);
        hi = LowerBound(code, nlo, hi, (prefix + 1) * scale);
        lo = nlo;
    } else {
        const long long scale = s.tailspan[k];
        const long long prefix = FloorDiv(qtail, scale);
        const long long nlo = LowerBound(tail, lo, hi, prefix * scale);
        hi = LowerBound(tail, nlo, hi, (prefix + 1) * scale);
        lo = nlo;
    }
}

// The segment's elements sharing the window's first k letters, from the whole segment of count elements
WORDS_HD void Range(const Shape& s, const long long* code, const int* tail, long long count, long long qcode,
                    long long qtail, int k, long long& lo, long long& hi)
{
    lo = 0; hi = count;
    if(k > s.head) Narrow(s, code, tail, qcode, qtail, s.head, lo, hi);
    Narrow(s, code, tail, qcode, qtail, k, lo, hi);
}

// The element count of a sorted (code, tail) segment below (c, t), or at most (c, t) with upper
WORDS_HD long long RankOf(const long long* code, const int* tail, long long count, long long c, long long t, bool upper)
{
    const long long lo = LowerBound(code, 0, count, c);
    const long long hi = UpperBound(code, lo, count, c);
    if(!tail) return upper? hi: lo;
    return LowerBound(tail, lo, hi, upper? t + 1: t);
}

// A hit's key: (query row in its part, target, its band of diagonals) as the reference packs it, int64 wrapping
WORDS_HD long long HitKey(long long row, long long n, long long target, long long tpos, long long qpos, int band)
{
    const long long diag = FloorDiv(tpos - qpos, band);
    return (long long)(((unsigned long long)row * (unsigned long long)n + (unsigned long long)target) *
                       (unsigned long long)kDiagonals + (unsigned long long)(diag + kDiagonalBias));
}

}// namespace cuwords

#endif// __cuwords_rule_cuh__
