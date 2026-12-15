/* Amino-acid scoring of our own (see AaScore.h). * */
#include "AaScore.h"

#include <algorithm>
#include <cmath>

#include "tantan.h"

namespace aascore {

#include "AaTables.inc"

void Codes(const unsigned char* letters, size_t n, unsigned char* codes)
{
    for(size_t i = 0; i < n; i++) codes[i] = kCode[letters[i]];
}

void LocalBias(const unsigned char* codes, int n, float* bias)
{
    const int window = 40;
    for(int i = 0; i < n; i++) {
        const int lo = std::max(0, i - window / 2), hi = std::min(n, i + window / 2), length = hi - lo;
        const short* row = kBlosum62[codes[i]];
        int sum = 0;
        for(int j = lo; j < hi; j++) sum += row[codes[j]];
        sum -= row[codes[i]];
        float delta = (float)sum;
        delta /= -1.0 * static_cast<float>(length);
        for(int a = 0; a < kAlphabet; a++) delta += kBackground[a] * static_cast<float>(row[a]);
        bias[i] = 1.0f * delta;
    }
}

namespace {

// Masker::maskRepeats with its unsigned arithmetic kept: a leading run of A is never masked
int MaskRuns(unsigned char* codes, unsigned int n, int runs)
{
    unsigned int count = 0;
    int start = -1;
    char previous = '\0';
    int masked = 0;
    for(unsigned int pos = 0; pos < n; ++pos) {
        const char current = codes[pos];
        if(current == previous) count++;
        else {
            if(count > (unsigned int)runs)
                for(unsigned int i = start; i < pos; ++i) { codes[i] = kX; masked++; }
            count = 1; start = pos; previous = current;
        }
    }
    if(count > (unsigned int)runs)
        for(unsigned int i = start; i < n; ++i) { codes[i] = kX; masked++; }
    return masked;
}

}// namespace

int Mask(unsigned char* codes, int n, const unsigned char* letters, double minprob, int runs)
{
    static const double* rows[kAlphabet] = {
        kRatio[0], kRatio[1], kRatio[2], kRatio[3], kRatio[4], kRatio[5], kRatio[6], kRatio[7], kRatio[8], kRatio[9],
        kRatio[10], kRatio[11], kRatio[12], kRatio[13], kRatio[14], kRatio[15], kRatio[16], kRatio[17], kRatio[18],
        kRatio[19], kRatio[20]};
    static const struct Table { unsigned char x[256]; Table() { std::fill_n(x, 256, (unsigned char)kX); } } table;
    int masked = tantan::maskSequences(codes, codes + n, 50, rows, 0.005, 0.05, 0.9, 0, 0, minprob, table.x);
    if(runs > 0) masked += MaskRuns(codes, (unsigned int)n, runs);
    if(letters)
        for(int i = 0; i < n; i++)
            if(letters[i] >= 'a' && letters[i] <= 'z') { codes[i] = kX; masked++; }
    return masked;
}

namespace {

// Gumbel parameters of BLOSUM62 at gaps 11/1, from MMseqs2's EvalueComputation.h
constexpr double kLambda = 0.27359865037097330642, kK = 0.044620920658722244834;
constexpr double kA1 = 1.5938724404943873658, kB1 = -19.959867650284412122;
constexpr double kA2 = 1.5938724404943873658, kB2 = -19.959867650284412122;
constexpr double kAlpha1 = 30.455610143099914211, kBeta1 = -622.28684628915891608;
constexpr double kAlpha2 = 30.455610143099914211, kBeta2 = -622.28684628915891608;
constexpr double kSigma = 29.602444874818868215, kTau = -601.81087985041381216;
constexpr double kPi = 3.1415926535897932384626433832795;

double NormalProbability(double x) { return 0.5 * erfc(-sqrt(0.5) * x); }

// The finite-size corrected search area of score y, database m residues, query n residues.
double Area(double y, double m, double n)
{
    const double cutoff = 2.0;  // nats
    const double c = 1 / sqrt(2.0 * kPi);
    const double vithr = std::max(cutoff * kAlpha2 / kLambda, 0.0), vjthr = std::max(cutoff * kAlpha1 / kLambda, 0.0);
    const double cthr = std::max(cutoff * kSigma / kLambda, 0.0);

    double tmp = kA2 * y + kB2;
    const double mli = m - tmp;
    const double vi = std::max(vithr, kAlpha2 * y + kBeta2);
    const double sqrtvi = sqrt(vi);
    const double mF = sqrtvi == 0.0 ? 1e100 : mli / sqrtvi;
    const double PmF = NormalProbability(mF);
    const double EmF = -c * exp(-0.5 * mF * mF);
    const double mliPmF = mli * PmF;
    const double sqrtviEmF = sqrtvi * EmF;
    const double p1 = mliPmF - sqrtviEmF;

    tmp = kA1 * y + kB1;
    const double nlj = n - tmp;
    const double vj = std::max(vjthr, kAlpha1 * y + kBeta1);
    const double sqrtvj = sqrt(vj);
    const double nF = sqrtvj == 0.0 ? 1e100 : nlj / sqrtvj;
    const double PnF = NormalProbability(nF);
    const double EnF = -c * exp(-0.5 * nF * nF);
    const double nljPnF = nlj * PnF;
    const double sqrtvjEnF = sqrtvj * EnF;
    const double p2 = nljPnF - sqrtvjEnF;

    const double cy = std::max(cthr, kSigma * y + kTau);
    const double PmFPnF = PmF * PnF;
    const double cyPmFPnF = cy * PmFPnF;
    const double p1p2 = p1 * p2;
    return p1p2 + cyPmFPnF;
}

}// namespace

double BitScore(double score)
{
    static const double logK = log(kK);
    return (kLambda * score - logK) / log(2.0);
}

double Evalue(double score, double qlen, double dbresidues)
{
    const double perarea = kK * exp(-kLambda * score);
    const double area = Area(score, dbresidues, qlen);
    return perarea * area;
}

}// namespace aascore
