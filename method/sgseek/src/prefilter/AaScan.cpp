/* The sequence bypass's prefilter by our scan: the targets' amino acids * resident on the device, each query's
 * best ungapped scores by cuscan. * */
#include "Prefilter.h"
#include "AaScore.h"
#include "Letters.h"
#include "ScanGate.h"
#include "libutil/profile_scope.h"

#include <chrono>
#include <sys/stat.h>
#include <cstdint>
#include <memory>
#include <vector>

#include "libmycu/cuscan/cuscan.cuh"

// the token directory resident on the device
struct AaScanIndex {
    DeviceScan device{ScanStream::Background};
    Npy tokens;  // the letters, read again shard by shard when the device holds them in several
};

AaScanIndex* AaScanOpen(const std::string& tokens, double* seconds, std::string* reason)
{
    const auto began = std::chrono::steady_clock::now();
    auto fail = [reason](const std::string& why) -> AaScanIndex* { if(reason) *reason = why; return nullptr; };
    Npy tok, len;
    std::string why;
    // the letters packed six to a word (aa_pack.npy, sequence_bypass.pack_letters), or a byte each (aa_tok.npy)
    struct stat st;
    const bool packed = stat((tokens + "/aa_pack.npy").c_str(), &st) == 0;
    if(!ReadNpy(tokens + (packed? "/aa_pack.npy": "/aa_tok.npy"), tok, &why) || !ReadNpy(tokens + "/aa_len.npy", len, &why))
        return fail(why);
    if(tok.descr != (packed? "<u4": "|u1") || len.descr != "<i8")
        return fail("aa_pack.npy is uint32 (aa_tok.npy bytes) and aa_len.npy int64");
    const int64_t* L = reinterpret_cast<const int64_t*>(len.data.data());
    std::vector<int> lengths(len.count());
    std::vector<long long> starts(len.count());
    long long total = 0;
    for(size_t i = 0; i < len.count(); i++) {
        if(L[i] <= 0) return fail("a target entry without residues");
        lengths[i] = (int)L[i]; starts[i] = total; total += L[i];
    }
    if(!packed && (size_t)total != tok.count()) return fail("aa_len.npy does not sum to aa_tok.npy");
    ScanTargets targets;
    targets.tracks = 1; targets.total = total; targets.targets = (int)lengths.size();
    if(packed) { targets.packed = reinterpret_cast<const unsigned*>(tok.data.data()); targets.words = (long long)tok.count(); }
    else targets.tokens[0] = reinterpret_cast<const unsigned char*>(tok.data.data());
    targets.offsets = starts.data(); targets.lengths = lengths.data();
    std::unique_ptr<AaScanIndex> index(new AaScanIndex);
    if(!index->device.Load(targets, &why)) return fail(why);
    if(index->device.Shards() > 1) index->tokens = std::move(tok);
    if(seconds) *seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
    return index.release();
}

void AaScanClose(AaScanIndex* index) { delete index; }

long long AaScanRun(AaScanIndex* index, const unsigned char* letters, const long long* offsets, long long nq,
                    long long maxseqs, int cut, long long* counts, int* entries, float* scores, double* seconds,
                    std::string* reason)
{
    using clock = std::chrono::steady_clock;
    auto fail = [reason](const std::string& why) { if(reason) *reason = why; return -1LL; };
    if(!index) return fail("no scan index");
    if(nq < 0 || maxseqs < 1 || (nq && (!letters || !offsets || offsets[0] != 0))) return fail("an invalid query list");
    double spent[3] = {0, 0, 0};
    std::string why;
    spent[2] = AwaitScanGate();
    ProfileScope profile("p2-sequence-scan");
    const int rows[1] = {aascore::kAlphabet};
    std::vector<unsigned char> codes;
    std::vector<float> bias;
    std::vector<std::vector<float>> profiles(nq);
    std::vector<int> lengths(nq, 0);
    const auto t0 = clock::now();
    for(long long q = 0; q < nq; q++) {
        const long long n = offsets[q + 1] - offsets[q];
        counts[q] = 0;
        if(n < 0) return fail("an invalid query list");
        if(n == 0) continue;
        lengths[q] = (int)n;
        codes.resize(n); bias.resize(n);
        std::vector<float>& profile = profiles[q];
        profile.resize((size_t)aascore::kAlphabet * n);
        aascore::Codes(letters + offsets[q], (size_t)n, codes.data());
        aascore::LocalBias(codes.data(), (int)n, bias.data());
        // profile: BLOSUM62 score plus the rounded bias, as int8 (as Marv's prefilter takes it)
        for(int a = 0; a < aascore::kAlphabet; a++)
            for(long long i = 0; i < n; i++)
                profile[(size_t)a * n + i] = (float)(int8_t)(aascore::kBlosum62[a][codes[i]] + aascore::RoundBias(bias[i]));
    }
    const auto t1 = clock::now();
    std::vector<const float*> views(nq);
    for(long long q = 0; q < nq; q++) views[q] = profiles[q].data();
    std::vector<std::vector<int>> ranked;
    std::vector<std::vector<float>> best;
    if(!index->device.ScanMany(views, lengths, rows, 1, (int)maxseqs, ranked, best, &why)) return fail(why);
    const auto t2 = clock::now();
    for(long long q = 0; q < nq; q++) {
        long long kept = 0;
        for(size_t r = 0; r < ranked[q].size(); r++) {
            if(best[q][r] <= (float)cut) break;  // in descending order
            entries[q * maxseqs + kept] = ranked[q][r];
            scores[q * maxseqs + kept] = best[q][r];
            kept++;
        }
        counts[q] = kept;
    }
    spent[0] = std::chrono::duration<double>(t1 - t0).count();
    spent[1] = std::chrono::duration<double>(t2 - t1).count();
    if(seconds) for(int k = 0; k < 3; k++) seconds[k] = spent[k];
    return nq;
}

long long RunAaScan(const std::string& tokens, const unsigned char* letters, const long long* offsets, long long nq,
                    long long maxseqs, int cut, long long* counts, int* entries, float* scores, double* seconds,
                    std::string* reason)
{
    if(nq < 0 || maxseqs < 1 || (nq && (!letters || !offsets || offsets[0] != 0))) {
        if(reason) *reason = "an invalid query list";
        return -1;
    }
    double load = 0, spent[3] = {0, 0, 0};
    std::unique_ptr<AaScanIndex> index(AaScanOpen(tokens, &load, reason));
    if(!index) return -1;
    const long long n = AaScanRun(index.get(), letters, offsets, nq, maxseqs, cut, counts, entries, scores, spent, reason);
    if(n < 0) return -1;
    if(seconds) { seconds[0] = load; seconds[1] = spent[0]; seconds[2] = spent[1]; seconds[3] = spent[2]; }
    return n;
}

long long AaTokens(const unsigned char* letters, const long long* offsets, long long n, unsigned char* codes)
{
    long long masked = 0;
#pragma omp parallel for schedule(dynamic, 256) reduction(+:masked)
    for(long long i = 0; i < n; i++) {
        const long long at = offsets[i], length = offsets[i + 1] - offsets[i];
        aascore::Codes(letters + at, (size_t)length, codes + at);
        masked += aascore::Mask(codes + at, (int)length, letters + at);
    }
    return masked;
}
