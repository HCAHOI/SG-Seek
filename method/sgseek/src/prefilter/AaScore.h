/* Amino-acid scoring without MMseqs2 code: codes, BLOSUM62, local bias, * tantan masking and E-values, each
 * equal to MMseqs2's. * */
#ifndef __AaScore_h__
#define __AaScore_h__

#include <cstddef>

namespace aascore {

// A C D E F G H I K L M N P Q R S T V W Y, X (20) last
constexpr int kAlphabet = 21;
constexpr int kX = 20;

// a residue's letter (any byte) to its code
extern const unsigned char kCode[256];
// BLOSUM62 in half bits; the background frequencies; the likelihood ratios p(a,b) / (p(a) p(b))
extern const short kBlosum62[kAlphabet][kAlphabet];
extern const double kBackground[kAlphabet];
extern const double kRatio[kAlphabet][kAlphabet];

// letters -> codes (kCode)
void Codes(const unsigned char* letters, size_t n, unsigned char* codes);

// Local compositional bias per position, as MMseqs2's calcLocalAaBiasCorrection (same float operation order).
void LocalBias(const unsigned char* codes, int n, float* bias);

// The bias rounded to the profile's integer, half away from zero.
inline short RoundBias(float b) { return static_cast<short>((b < 0.0) ? (b - 0.5) : (b + 0.5)); }

// Masks a target as makepaddedseqdb --mask 1 does under Foldseek's defaults: tantan repeats, runs longer than `runs`,
// lowercase letters (given the letters) become X. The number masked.
int Mask(unsigned char* codes, int n, const unsigned char* letters = nullptr, double minprob = 0.9, int runs = 6);

// Bit score and E-value of a raw BLOSUM62 score (half bits, gaps 11/1), with the finite-size correction.
double BitScore(double score);
double Evalue(double score, double qlen, double dbresidues);

}// namespace aascore

#endif// __AaScore_h__
