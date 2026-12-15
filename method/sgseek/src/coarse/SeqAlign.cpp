/* The amino-acid alignment of a list's pairs (see SeqAlign.h): inputs * prepared on the host with AaScore,
 * aligned on the device, E-values * on the host. * */
#include "SeqAlign.h"
#include "foldseek/FoldseekPlan.h"

#include <algorithm>
#include <chrono>
#include <limits>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "Coordinate16.h"
#include "DBReader.h"
#include "FileUtil.h"
#include "Parameters.h"

#include "prefilter/AaScore.h"
#include "libutil/profile_scope.h"

#include "libmycu/cuscore/cucoarse.cuh"
#include "libmycu/cuscore/cuscore.cuh"

#ifdef OPENMP
#include <omp.h>
#endif

namespace {

// align's parameters as the sequence bypass runs it (sequence_correspondence.prepare): BLOSUM62 at bit factor 2, score
// bias 0, gaps 11/1, compositional bias at scale 1; --max-seq-len's default
constexpr int kGapOpen = 11, kGapExtend = 1;
// the pairs a device call takes at most (the host's arrays; what they upload is bounded by the device's room)
constexpr long long kChunkPairs = 1LL << 20;

// A Foldseek database's part (its amino acids, or its CA with "_ca") opened for lookups by key.
std::unique_ptr<DBReader<unsigned int>> Open(const std::string& db, int threads)
{
    std::unique_ptr<DBReader<unsigned int>> reader(new DBReader<unsigned int>(db.c_str(), (db + ".index").c_str(),
        threads, DBReader<unsigned int>::USE_INDEX | DBReader<unsigned int>::USE_DATA));
    reader->open(DBReader<unsigned int>::NOSORT);
    return reader;
}

// SeqAlignHold's open readers: database names, thread slots, amino-acid and CA readers of each
using Reader = std::unique_ptr<DBReader<unsigned int>>;
struct Held {
    std::string query, target;
    int threads = 0;
    Reader qaa, qca, taa, tca;
} held;

int Threads()
{
    int threads = 1;
#ifdef OPENMP
    threads = std::max(1, omp_get_max_threads());
#endif
    return threads;
}

}// namespace

bool SeqAlignHold(const std::string& query, const std::string& target, std::string* reason)
{
    SeqAlignRelease();
    for(const std::string& db: {query, target})
        for(const std::string& part: {db, db + "_ca"})
            if(!FileUtil::fileExists(part.c_str()) || !FileUtil::fileExists((part + ".index").c_str()) ||
               !FileUtil::fileExists((part + ".dbtype").c_str())) {
                if(reason) *reason = part + " is not a database";
                return false;
            }
    held.threads = Threads();
    held.qaa = Open(query, held.threads); held.qca = Open(query + "_ca", held.threads);
    held.taa = Open(target, held.threads); held.tca = Open(target + "_ca", held.threads);
    held.query = query; held.target = target;
    return true;
}

void SeqAlignRelease()
{
    held.qaa.reset(); held.qca.reset(); held.taa.reset(); held.tca.reset();
    held.query.clear(); held.target.clear(); held.threads = 0;
}

long long RunSeqAlign(const std::string& query, const std::string& target, const long long* qkeys,
                      const long long* offsets, long long nq, const long long* tkeys, int segcap, float tmcover,
                      long long dbresidues, long long budget, SeqAlignRow* rows, int* segs, double* seconds,
                      std::string* reason)
{
    ProfileScope profile("p2-sequence-align");
    double spent[3] = {0, 0, 0};
    auto clock = std::chrono::steady_clock::now();
    auto lap = [&clock, &spent](int phase) {
        const auto now = std::chrono::steady_clock::now();
        spent[phase] += std::chrono::duration<double>(now - clock).count();
        clock = now;
    };
    auto fail = [reason](const std::string& why) { if(reason) *reason = why; return -1LL; };
    if(nq < 0 || segcap < 0 || (nq && (!qkeys || !offsets || offsets[0] != 0))) return fail("an invalid list");
    for(long long i = 0; i < nq; i++) if(offsets[i + 1] < offsets[i]) return fail("an invalid list");
    const long long npairs = nq? offsets[nq]: 0;
    if(npairs && (!tkeys || !rows)) return fail("an invalid list");
    if(segcap && !segs && npairs) return fail("no room for the runs");
    for(const std::string& db: {query, target})
        for(const std::string& part: {db, db + "_ca"})
            if(!FileUtil::fileExists(part.c_str()) || !FileUtil::fileExists((part + ".index").c_str()) ||
               !FileUtil::fileExists((part + ".dbtype").c_str()))
                return fail(part + " is not a database");
    // the default pool's freed blocks go back to the device when the call returns (1.3 GB at SCOP140 605k)
    struct PoolTrim { long long keep; ~PoolTrim() { SeqAlignPoolTrim(keep); } } trim{SeqAlignPoolReserved()};
    const int threads = Threads();
    // the held readers if they match these databases, else this call's own
    const bool holding = held.qaa && held.query == query && held.target == target && held.threads == threads;
    Reader ownqaa, ownqca, owntaa, owntca;
    if(!holding) {
        ownqaa = Open(query, threads); ownqca = Open(query + "_ca", threads);
        owntaa = Open(target, threads); owntca = Open(target + "_ca", threads);
    }
    DBReader<unsigned int>* qaa = holding? held.qaa.get(): ownqaa.get();
    DBReader<unsigned int>* qca = holding? held.qca.get(): ownqca.get();
    DBReader<unsigned int>* taa = holding? held.taa.get(): owntaa.get();
    DBReader<unsigned int>* tca = holding? held.tca.get(): owntca.get();
    if(!Parameters::isEqualDbtype(qaa->getDbtype(), Parameters::DBTYPE_AMINO_ACIDS))
        return fail(query + " is not an amino-acid database");
    if(!Parameters::isEqualDbtype(taa->getDbtype(), Parameters::DBTYPE_AMINO_ACIDS))
        return fail(target + " is not an amino-acid database");
    // BLOSUM62 in half bits, score bias 0
    if(aascore::kAlphabet != CUSCORE_ALPHABET) return fail("BLOSUM62's alphabet is not the kernels'");
    static_assert(kGapOpen == 11 && kGapExtend == 1, "AaScore's statistics are BLOSUM62's at gaps 11/1");
    // E-values use this database size in residues (the target's own if not given)
    const double residues = dbresidues > 0? (double)dbresidues: (double)taa->getAminoAcidDBSize();

    std::vector<int> pairquery;  // a pair's query (its list entry)
    pairquery.reserve(npairs);
    for(long long i = 0; i < nq; i++) pairquery.insert(pairquery.end(), offsets[i + 1] - offsets[i], (int)i);
    // the rows of a pair without an alignment (status 1)
    const double never = std::numeric_limits<double>::infinity();

    for(long long p0 = 0, p1 = 0; p0 < npairs; p0 = p1) {
        // the chunk
        const long long room = (budget > 0? std::min(SeqAlignDeviceRoom(), budget): SeqAlignDeviceRoom()) / 4;
        std::unordered_map<unsigned int, int> slot;
        std::vector<unsigned int> tkey, tid, tcid;
        std::vector<int> tlenof, pairslot;
        long long upload = 0;
        int lastquery = -1;
        for(p1 = p0; p1 < npairs && p1 - p0 < kChunkPairs; p1++) {
            long long more = 16;
            const int i = pairquery[p1];
            if(i != lastquery) {
                const long long key = qkeys[i];
                const unsigned int id = key < 0 || key > UINT_MAX? UINT_MAX: qaa->getId((unsigned int)key);
                if(id == UINT_MAX) return fail("query " + std::to_string(key) + " is not in " + query);
                more += 4LL * CUSCORE_ALPHABET * (long long)qaa->getSeqLen(id) + 12;
            }
            const long long key = tkeys[p1];
            if(key < 0 || key > UINT_MAX) return fail("target " + std::to_string(key) + " is not a key");
            auto it = slot.find((unsigned int)key);
            unsigned int id = UINT_MAX, cid = UINT_MAX;
            if(it == slot.end()) {
                id = taa->getId((unsigned int)key); cid = tca->getId((unsigned int)key);
                if(id == UINT_MAX || cid == UINT_MAX)
                    return fail("target " + std::to_string(key) + " is not in " + target + " or its _ca");
                more += (long long)taa->getSeqLen(id);
            }
            if(p1 > p0 && upload + more > room) break;
            upload += more;
            lastquery = i;
            if(it == slot.end()) {
                it = slot.emplace((unsigned int)key, (int)tkey.size()).first;
                tkey.push_back((unsigned int)key); tid.push_back(id); tcid.push_back(cid);
                tlenof.push_back((int)taa->getSeqLen(id));
            }
            pairslot.push_back(it->second);
        }
        const int n = (int)(p1 - p0);
        // the chunk's queries (its list entries, first to last)
        const int qa = pairquery[p0], qb = pairquery[p1 - 1] + 1, nqc = qb - qa;
        std::vector<unsigned int> qid(nqc), qcid(nqc);
        std::vector<int> qlen(nqc);
        std::vector<long long> qprofoff(nqc), qxyzoff(nqc);
        long long profentries = 0, qxyzn = 0;
        int maxqlen = 0, longest = 0;
        for(int i = 0; i < nqc; i++) {
            const long long key = qkeys[qa + i];
            qid[i] = key < 0 || key > UINT_MAX? UINT_MAX: qaa->getId((unsigned int)key);
            qcid[i] = qid[i] == UINT_MAX? UINT_MAX: qca->getId((unsigned int)key);
            if(qid[i] == UINT_MAX || qcid[i] == UINT_MAX)
                return fail("query " + std::to_string(key) + " is not in " + query + " or its _ca");
            qlen[i] = (int)qaa->getSeqLen(qid[i]);
            maxqlen = std::max(maxqlen, qlen[i]);
            qprofoff[i] = profentries; profentries += (long long)CUSCORE_ALPHABET * qlen[i];
            qxyzoff[i] = qxyzn; qxyzn += 3LL * qlen[i];
        }
        const int nt = (int)tkey.size();
        std::vector<long long> tseqof(nt), txyzof(nt);
        long long tseqbytes = 0, txyzn = 0;
        for(int u = 0; u < nt; u++) {
            tseqof[u] = tseqbytes; tseqbytes += tlenof[u];
            txyzof[u] = txyzn; txyzn += 3LL * tlenof[u];
            longest = std::max(longest, tlenof[u]);
        }
        longest = std::max(longest, maxqlen);
        std::vector<short> prof(profentries);
        std::vector<float> qxyz(std::max(qxyzn, 1LL), 0.0f), txyz(std::max(txyzn, 1LL), 0.0f);
        std::vector<unsigned char> tseq(std::max(tseqbytes, 1LL));
        // a query's bias as ssw_init takes it (the byte pass's offset: the matrix's lowest entry and the lowest rounded
        // compositional bias, both at most 0); a chain without CA (its record empty)
        std::vector<int> qbias(nqc);
        std::vector<char> qnoca(nqc, 0), tnoca(nt, 0);
        int matmin = 0;
        for(int a = 0; a < aascore::kAlphabet; a++)
            for(int c = 0; c < aascore::kAlphabet; c++) matmin = std::min(matmin, (int)(signed char)aascore::kBlosum62[a][c]);
#pragma omp parallel num_threads(threads)
        {
            int thread_idx = 0;
#ifdef OPENMP
            thread_idx = omp_get_thread_num();
#endif
            std::vector<unsigned char> codes(longest + 1);
            Coordinate16 coords;
            std::vector<float> bias(longest + 1);
            // a query's profile as ssw_init builds it: mat[a][q_i] plus the compositional bias rounded to int8
#pragma omp for schedule(dynamic, 1)
            for(int i = 0; i < nqc; i++) {
                const int L = qlen[i];
                aascore::Codes(reinterpret_cast<const unsigned char*>(qaa->getData(qid[i], thread_idx)), (size_t)L, codes.data());
                aascore::LocalBias(codes.data(), L, bias.data());
                short* P = prof.data() + qprofoff[i];
                int biasmin = 0;
                for(int r = 0; r < L; r++) {
                    const signed char b = (signed char)aascore::RoundBias(bias[r]);
                    biasmin = std::min(biasmin, (int)b);
                    for(int a = 0; a < CUSCORE_ALPHABET; a++)
                        P[(size_t)a * L + r] = (short)((signed char)aascore::kBlosum62[a][codes[r]] + b);
                }
                qbias[i] = -matmin - biasmin;
                if(qca->getEntryLen(qcid[i]) < 4) { qnoca[i] = 1; continue; }
                const float* xyz = coords.read(qca->getData(qcid[i], thread_idx), L, qca->getEntryLen(qcid[i]));
                std::copy(xyz, xyz + 3 * (size_t)L, qxyz.data() + qxyzoff[i]);
            }
#pragma omp for schedule(dynamic, 64)
            for(int u = 0; u < nt; u++) {
                const int L = tlenof[u];
                aascore::Codes(reinterpret_cast<const unsigned char*>(taa->getData(tid[u], thread_idx)), (size_t)L,
                               tseq.data() + tseqof[u]);
                if(tca->getEntryLen(tcid[u]) < 4) { tnoca[u] = 1; continue; }
                const float* xyz = coords.read(tca->getData(tcid[u], thread_idx), L, tca->getEntryLen(tcid[u]));
                std::copy(xyz, xyz + 3 * (size_t)L, txyz.data() + txyzof[u]);
            }
        }
        // the pairs' arrays: query, target sequence and CA, length
        std::vector<int> pq(n), tl(n);
        std::vector<long long> to(n), txo(n);
        for(int x = 0; x < n; x++) {
            pq[x] = pairquery[p0 + x] - qa;
            const int u = pairslot[x];
            tl[x] = tlenof[u]; to[x] = tseqof[u]; txo[x] = txyzof[u];
        }
        std::vector<char> status(n, 1);
        std::vector<int> window((size_t)n * 5, -1), alnlen(n, 0), nmat(n, 0), nseg(n, 0);
        std::vector<float> tmq(n, 0.0f), tmt(n, 0.0f);
        int noseg[3];
        SeqAlignBatch sb;
        sb.nqueries = nqc; sb.qlen = qlen.data(); sb.qprofoff = qprofoff.data(); sb.profentries = profentries;
        sb.prof = prof.data(); sb.qxyz = qxyz.data(); sb.qxyzn = qxyzn; sb.qxyzoff = qxyzoff.data();
        sb.npairs = n; sb.pair_query = pq.data(); sb.tseqoff = to.data(); sb.tlen = tl.data();
        sb.tseqbytes = tseqbytes; sb.tseq = tseq.data(); sb.txyz = txyz.data(); sb.txyzn = txyzn; sb.txyzoff = txo.data();
        sb.gap_open = kGapOpen; sb.gap_extend = kGapExtend; sb.maxqlen = maxqlen; sb.segcap = segcap;
        sb.tmcover = tmcover;
        sb.budget = budget > 0? budget - budget / 4: 0;
        sb.status = status.data(); sb.window = window.data(); sb.alnlen = alnlen.data(); sb.n = nmat.data();
        // each traced pair's runs straight into the caller's room (an untraced pair's left as they are: no runs)
        sb.tmq = tmq.data(); sb.tmt = tmt.data(); sb.nseg = nseg.data(); sb.seg = segcap? segs + (size_t)p0 * segcap * 3: noseg;
        std::string why;
        lap(0);
        if(!SeqAlignOnDevice(sb, &why)) return fail("the alignment on the device: " + why);
        lap(1);
        // the rows: align's bit score (rounded as Matcher::getSWResult rounds it) and E-value from the score
#pragma omp parallel for num_threads(threads) schedule(static)
        for(int x = 0; x < n; x++) {
            SeqAlignRow& r = rows[p0 + x];
            const int* w = window.data() + (size_t)x * 5;
            const bool aligned = status[x] == 0, noca = qnoca[pq[x]] || tnoca[pairslot[x]];
            r.q = qkeys[pairquery[p0 + x]]; r.t = tkeys[p0 + x];
            r.qlen = qlen[pq[x]]; r.tlen = tl[x];
            if(!aligned) {
                r.status = kSeqNoAlignment;
                r.score = r.bits = 0; r.evalue = never;
                r.qstart = r.qend = r.tstart = r.tend = -1;
                r.alnlen = r.nmatch = r.nseg = 0; r.qtm = r.ttm = 0.0;
                continue;
            }
            r.status = (w[0] + qbias[pq[x]] >= 255? kSeqBlockAligner: 0) | (noca? kSeqNoCA: 0);
            r.score = w[0];
            r.bits = (int)(aascore::BitScore(r.score) + 0.5);
            r.evalue = aascore::Evalue(r.score, r.qlen, residues);
            r.qstart = w[1]; r.qend = w[2]; r.tstart = w[3]; r.tend = w[4];
            r.alnlen = alnlen[x]; r.nmatch = nmat[x]; r.nseg = nseg[x];
            r.qtm = noca? -1.0: tmq[x]; r.ttm = noca? -1.0: tmt[x];
        }
        lap(2);
    }
    lap(0);
    if(seconds) std::copy(spent, spent + 3, seconds);
    return npairs;
}
