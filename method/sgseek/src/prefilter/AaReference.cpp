/* MMseqs2's own scoring, bias, masking and E-values, as the reference * for AaScore in the tests. No search path
 * calls these. * */
#include "Prefilter.h"

#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>

#include "BaseMatrix.h"
#include "EvalueComputation.h"
#include "LocalParameters.h"
#include "Masker.h"
#include "Parameters.h"
#include "Sequence.h"
#include "SubstitutionMatrix.h"

namespace {

// BLOSUM62 from MMseqs2's built-in matrices, serialized as its parameter parsing does
std::string Blosum62()
{
    std::lock_guard<std::recursive_mutex> lock(FoldseekParamsMutex());
    LocalParameters& par = LocalParameters::getLocalInstance();
    for(const auto& matrix: par.substitutionMatrices)
        if(matrix.name == "blosum62.out") {
            std::string name = matrix.name, data((const char*)matrix.subMatData, matrix.subMatDataLen);
            char* serialized = BaseMatrix::serialize(name, data);
            std::string out(serialized);
            free(serialized);
            return out;
        }
    return "";
}

}// namespace

bool AaReferenceTables(unsigned char* code, short* blosum, double* background, double* ratio)
{
    const std::string serialized = Blosum62();
    if(serialized.empty()) return false;
    SubstitutionMatrix subMat(serialized.c_str(), 2.0f, 0.0f);
    if(subMat.alphabetSize != 21) return false;
    ProbabilityMatrix probs(subMat);
    for(int c = 0; c < 256; c++) code[c] = subMat.aa2num[c];
    for(int a = 0; a < 21; a++) {
        background[a] = subMat.pBack[a];
        for(int b = 0; b < 21; b++) {
            blosum[a * 21 + b] = subMat.subMatrix[a][b];
            ratio[a * 21 + b] = probs.probMatrixPointers[a][b];
        }
    }
    return true;
}

bool AaReferenceBias(const unsigned char* codes, int n, float* bias)
{
    const std::string serialized = Blosum62();
    if(serialized.empty()) return false;
    SubstitutionMatrix subMat(serialized.c_str(), 2.0f, 0.0f);
    SubstitutionMatrix::calcLocalAaBiasCorrection(&subMat, codes, n, bias, 1.0f);
    return true;
}

bool AaReferenceMask(const char* letters, int n, unsigned char* codes)
{
    const std::string serialized = Blosum62();
    if(serialized.empty()) return false;
    SubstitutionMatrix subMat(serialized.c_str(), 2.0f, 0.0f);
    Masker masker(subMat);
    Sequence seq(n + 1, Parameters::DBTYPE_AMINO_ACIDS, &subMat, 0, false, false);
    seq.mapSequence(0, 0, letters, n);
    std::vector<unsigned char> original(seq.numSequence, seq.numSequence + seq.L);
    masker.maskSequence(seq, true, 0.9, true, 6);  // Foldseek's --mask-lower-case 1, --mask-n-repeat 6
    // masked letters +32 as makepaddedseqdb writes them; anything past 19 reads as X
    for(int i = 0; i < seq.L; i++) {
        const int letter = (seq.numSequence[i] == masker.maskLetterNum)? original[i] + 32: original[i];
        codes[i] = letter < 20? (unsigned char)letter: 20;
    }
    return true;
}

bool AaReferenceStats(const double* scores, const double* qlens, long long n, long long dbresidues, double* evalue,
                      double* bits)
{
    const std::string serialized = Blosum62();
    if(serialized.empty()) return false;
    SubstitutionMatrix subMat(serialized.c_str(), 2.0f, 0.0f);
    EvalueComputation evaluer((size_t)dbresidues, &subMat, 11, 1);
    for(long long i = 0; i < n; i++) {
        evalue[i] = evaluer.computeEvalue(scores[i], qlens[i]);
        bits[i] = evaluer.computeBitScore(scores[i]);
    }
    return true;
}
