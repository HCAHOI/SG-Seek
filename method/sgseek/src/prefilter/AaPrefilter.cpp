/* The sequence bypass's in-process prefilter */
#include "Prefilter.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

#include "DBReader.h"
#include "LocalParameters.h"
#include "DBWriter.h"
#include "FastSort.h"
#include "Parameters.h"
#include "QueryMatcher.h"
#include "Sequence.h"
#include "SubstitutionMatrix.h"
#include "marv.h"

long long RunAaPrefilter(const std::string& query, const std::string& target, size_t maxseqs, const std::string& out,
                         std::string* reason)
{
    // the command's defaults: --max-seq-len, --min-ungapped-score, --comp-bias-corr 1 and its scale, the matrix
    // ungappedprefilter builds for amino acids (bit factor 2, score bias 0)
    const size_t maxSeqLen = 65535;
    const int minDiagScore = 30;
    const float biasScale = 1.0f;
    const int mode = DBReader<unsigned int>::USE_INDEX | DBReader<unsigned int>::USE_DATA;
    DBReader<unsigned int> tdbr(target.c_str(), (target + ".index").c_str(), 1, mode);
    tdbr.open(DBReader<unsigned int>::NOSORT);
    if(!(DBReader<unsigned int>::getExtendedDbtype(tdbr.getDbtype()) & Parameters::DBTYPE_EXTENDED_GPU)) {
        if(reason) *reason = target + " is not a padded GPU database (makepaddedseqdb)";
        return -1;
    }
    tdbr.readMmapedDataInMemory();
    DBReader<unsigned int> qdbr(query.c_str(), (query + ".index").c_str(), 1, mode);
    qdbr.open(DBReader<unsigned int>::NOSORT);
    const int querySeqType = qdbr.getDbtype();
    if(Parameters::isEqualDbtype(querySeqType, Parameters::DBTYPE_AMINO_ACIDS) == false) {
        if(reason) *reason = query + " is not an amino-acid database";
        return -1;
    }
    // BLOSUM62 from the matrices MMseqs2 carries, serialized as its parameter parse hands them to the command
    std::string blosum;
    {   std::lock_guard<std::recursive_mutex> lock(FoldseekParamsMutex());
        LocalParameters& par = LocalParameters::getLocalInstance();
        for(const auto& matrix: par.substitutionMatrices)
            if(matrix.name == "blosum62.out") {
                std::string name = matrix.name, data((const char*)matrix.subMatData, matrix.subMatDataLen);
                char* serialized = BaseMatrix::serialize(name, data);
                blosum.assign(serialized);
                free(serialized);
            }
    }
    if(blosum.empty()) { if(reason) *reason = "MMseqs2 carries no blosum62.out"; return -1; }
    SubstitutionMatrix subMat(blosum.c_str(), 2.0f, 0.0f);
    Sequence qSeq(maxSeqLen, querySeqType, &subMat, 0, false, true);

    std::vector<size_t> offsets;
    std::vector<int32_t> lengths;
    offsets.reserve(tdbr.getSize() + 1);
    lengths.reserve(tdbr.getSize());
    for(size_t id = 0; id < tdbr.getSize(); id++) {
        offsets.emplace_back(tdbr.getIndex()[id].offset);
        lengths.emplace_back(tdbr.getIndex()[id].length - 2);
    }
    offsets.emplace_back(offsets.back() + lengths.back());
    // the padded database is in ascending length: its last entry is its longest, as the command takes it
    Marv marv(tdbr.getSize(), subMat.alphabetSize, lengths.back(), maxseqs, Marv::AlignmentType::GAPLESS);
    marv.setDb(marv.loadDb(tdbr.getDataForFile(0), offsets.data(), lengths.data(), tdbr.getDataSizeForFile(0)));

    DBWriter writer(out.c_str(), (out + ".index").c_str(), 1, 0, Parameters::DBTYPE_PREFILTER_RES);
    writer.open();
    std::vector<Marv::Result> results(maxseqs, Marv::Result(0, 0, 0, 0));
    std::vector<hit_t> hits;
    std::vector<int8_t> profile(subMat.alphabetSize * maxSeqLen);
    std::vector<float> bias(maxSeqLen + 1, 0.0f);
    std::string buffer;
    char line[1024 + 32768];
    for(size_t id = 0; id < qdbr.getSize(); id++) {
        const unsigned int queryKey = qdbr.getDbKey(id);
        qSeq.mapSequence(id, queryKey, qdbr.getData(id, 0), qdbr.getSeqLen(id));
        const size_t L = (size_t)qSeq.L;
        if(L >= maxSeqLen) { if(reason) *reason = "a query longer than --max-seq-len"; return -1; }
        SubstitutionMatrix::calcLocalAaBiasCorrection(&subMat, qSeq.numSequence, qSeq.L, bias.data(), biasScale);
        for(size_t j = 0; j < (size_t)subMat.alphabetSize; ++j)
            for(size_t i = 0; i < L; ++i) {
                const short b = static_cast<short>((bias[i] < 0.0) ? (bias[i] - 0.5) : (bias[i] + 0.5));
                profile[j * L + i] = subMat.subMatrix[j][qSeq.numSequence[i]] + b;
            }
        const Marv::Stats stats = marv.scan(reinterpret_cast<const char*>(qSeq.numSequence), L, profile.data(),
                                            results.data());
        for(size_t i = 0; i < stats.results; i++) {
            if(results[i].score <= minDiagScore) continue;  // no identity rule: the queries are not the targets
            hit_t hit;
            hit.seqId = tdbr.getDbKey(results[i].id);
            hit.prefScore = results[i].score;
            hit.diagonal = 0;
            hits.emplace_back(hit);
        }
        SORT_PARALLEL(hits.begin(), hits.end(), hit_t::compareHitsByScoreAndId);
        for(size_t i = 0; i < std::min(maxseqs, hits.size()); ++i)
            buffer.append(line, QueryMatcher::prefilterHitToBuffer(line, hits[i]));
        writer.writeData(buffer.c_str(), buffer.length(), queryKey, 0);
        buffer.clear();
        hits.clear();
    }
    writer.close();
    return (long long)qdbr.getSize();
}
