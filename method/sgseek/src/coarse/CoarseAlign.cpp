/* The coarse alignment on the device */
#include "CoarseAlign.h"
#include "foldseek/FoldseekPlan.h"

#include <unordered_set>
#include "libgenp/gdats/FoldseekDBIndex.h"
#include "libutil/CLOptions.h"

#include <algorithm>
#include <atomic>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <deque>
#include <exception>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "Command.h"
#include "DBReader.h"
#include "FileUtil.h"
#include "IndexReader.h"
#include "LocalParameters.h"
#include "Sequence.h"
#include "StructureUtil.h"
#include "SubstitutionMatrix.h"
#include "Util.h"
#include "Coordinate16.h"
#include "StructureSmithWaterman.h"
#include "LDDT.h"

#include "libmycu/cuscore/cuscore.cuh"
#include "libmycu/cuscore/cucoarse.cuh"
#include "libutil/hostledger.h"

#ifdef OPENMP
#include <omp.h>
#endif

namespace {

// The two profiles of a query as StructureSmithWaterman::ssw_init builds its word profiles
void BuildProfiles(
    const unsigned char* qaa, const unsigned char* q3di, int L, int alphabet,
    const SubstitutionMatrix& subMatAA, const SubstitutionMatrix& subMat3Di,
    bool biasCorrection, float biasScale,
    short* profAA, short* prof3Di)
{
    std::vector<signed char> biasAA(L, 0), bias3Di(L, 0);
    if(biasCorrection) {
        std::vector<float> tmp(L);
        SubstitutionMatrix::calcLocalAaBiasCorrection(&subMatAA, qaa, L, tmp.data(), 1.0f);
        for(int i = 0; i < L; i++) biasAA[i] = (signed char)((tmp[i] < 0.0f)? tmp[i] - 0.5f: tmp[i] + 0.5f);
        SubstitutionMatrix::calcLocalAaBiasCorrection(&subMatAA, q3di, L, tmp.data(), biasScale);
        for(int i = 0; i < L; i++) bias3Di[i] = (signed char)((tmp[i] < 0.0f)? tmp[i] - 0.5f: tmp[i] + 0.5f);
    }
    for(int a = 0; a < alphabet; a++)
        for(int i = 0; i < L; i++) {
            profAA[(size_t)a * L + i] = (short)((signed char)subMatAA.subMatrix[a][qaa[i]] + biasAA[i]);
            prof3Di[(size_t)a * L + i] = (short)((signed char)subMat3Di.subMatrix[a][q3di[i]] + bias3Di[i]);
        }
}

// The tracks path's profile of a query (CoarseTracks), ScoreProfileRows × L entries
void BuildTrackProfile(const unsigned char* qaa, const std::vector<const unsigned char*>& letters, int L,
    const SubstitutionMatrix& subMatAA, const CoarseTracks& tracks, bool biasCorrection, float biasScale, short* prof)
{
    std::vector<float> tmp(L);
    std::vector<signed char> bias(L, 0);
    std::vector<int> total(L, 0);
    auto biasof = [&](const unsigned char* seq, float scale) {
        SubstitutionMatrix::calcLocalAaBiasCorrection(&subMatAA, seq, L, tmp.data(), scale);
        for(int i = 0; i < L; i++) bias[i] = (signed char)((tmp[i] < 0.0f)? tmp[i] - 0.5f: tmp[i] + 0.5f);
    };
    if(biasCorrection) {
        biasof(qaa, 1.0f);
        for(int i = 0; i < L; i++) total[i] += bias[i];
        for(size_t f = 0; f < tracks.sizes.size(); f++)
            if(tracks.bias[f] == 1) {
                biasof(letters[f], biasScale);
                for(int i = 0; i < L; i++) total[i] += bias[i];
            }
    }
    for(int i = 0; i < L; i++) { prof[i] = (short)total[i]; prof[(size_t)L + i] = (short)qaa[i]; }
    for(size_t f = 0; f < tracks.sizes.size(); f++)
        for(int i = 0; i < L; i++) prof[(2 + f) * L + i] = (short)letters[f][i];
}

// The tracks path's matrices in the device's order (ScoreBatch::tmat): the amino acids' (subMatAA's entries as
// BuildProfiles reads them, [target][query]), then each track's.
std::vector<short> AminoAcidMatrix(const SubstitutionMatrix& subMatAA)
{
    std::vector<short> m((size_t)kCoarseAlphabet * kCoarseAlphabet);
    for(int a = 0; a < kCoarseAlphabet; a++)
        for(int b = 0; b < kCoarseAlphabet; b++) m[(size_t)a * kCoarseAlphabet + b] = (signed char)subMatAA.subMatrix[a][b];
    return m;
}

// The tracks path's matrices' entries, the amino acids' and each track's (none off the tracks path).
long long TrackMatrixEntries(const CoarseTracks* tracks)
{
    long long n = tracks? (long long)kCoarseAlphabet * kCoarseAlphabet: 0;
    if(tracks) for(int k: tracks->sizes) n += (long long)k * k;
    return n;
}

struct Candidate {
    unsigned long long key;
    int len;
    int score;
    long long pair;  // its index among the batch's pairs (its target sequence, for a start)
};

// Matcher::compareHits without the fields a score-only alignment does not have; its E-value, which falls as the score
// rises within one query, left out.
bool Better(const Candidate& a, const Candidate& b)
{
    if(a.score != b.score) return a.score > b.score;
    if(a.len != b.len) return a.len < b.len;
    return a.key < b.key;
}

// The start alignment's own geometry, for the offline log
struct CoarseStat { int n = 0; double rmsd = 0, tmq = 0, tmt = 0; std::string segs; };

// Appends the segment of len consecutive aligned pairs (q0 + i, t0 + i); nothing when len is 0.
void AppendSegment(std::string& segs, int q0, int t0, int len)
{
    if(!len) return;
    if(!segs.empty()) segs += ';';
    segs += std::to_string(q0) + ':' + std::to_string(t0) + ':' + std::to_string(len);
}

// A capture of the coarse alignment's device calls for a replay (tests/native/coarse_replay.cu, which runs them through
// two builds' cucoarse.cu)
class CoarseDump {
public:
    CoarseDump() {
        const char* prefix = getenv("SGSEEK_COARSE_DUMP");
        if(prefix && *prefix) prefix_ = prefix;
        const char* most = getenv("SGSEEK_COARSE_DUMP_PAIRS");
        most_ = most && *most? atoll(most): 100000;
    }
    bool On() const { return !prefix_.empty() && pairs_ < most_; }
    void Write(const ScoreBatch& b, const CoarseBatch& sb, float covThr, int covMode) {
        std::lock_guard<std::mutex> lock(mutex_);
        if(!On()) return;
        const std::string path = prefix_ + "." + std::to_string(calls_++) + ".bin";
        FILE* f = fopen(path.c_str(), "wb");
        if(!f) throw std::runtime_error("SGSEEK_COARSE_DUMP: cannot write " + path);
        auto put = [f](const char* name, const void* data, size_t bytes) {
            const uint32_t n = (uint32_t)strlen(name);
            const uint64_t b64 = bytes;
            fwrite(&n, sizeof n, 1, f); fwrite(name, 1, n, f); fwrite(&b64, sizeof b64, 1, f);
            if(bytes) fwrite(data, 1, bytes, f);
        };
        const int scalars[5] = {b.nqueries, b.gap_open, b.gap_extend, b.maxqlen, sb.segcap};
        put("scalars", scalars, sizeof scalars);
        put("qlen", b.qlen, b.nqueries * sizeof(int));
        put("qprofoff", b.qprofoff, b.nqueries * sizeof(long long));
        put("prof_aa", b.prof_aa, b.profentries * sizeof(short));
        put("prof_3di", b.prof_3di, b.profentries * sizeof(short));
        put("pair_query", b.pair_query, b.npairs * sizeof(int));
        put("tseqoff", b.tseqoff, b.npairs * sizeof(long long));
        put("tlen", b.tlen, b.npairs * sizeof(int));
        put("tseq_aa", b.tseq_aa, b.tseqbytes);
        put("tseq_3di", b.tseq_3di, b.tseqbytes);
        put("pair", sb.pair, sb.npairs * sizeof(long long));
        put("qxyz", sb.qxyz, sb.qxyzn * sizeof(float));
        put("qxyzoff", sb.qxyzoff, sb.npairs * sizeof(long long));
        put("txyz", sb.txyz, sb.txyzn * sizeof(float));
        put("txyzoff", sb.txyzoff, sb.npairs * sizeof(long long));
        const uint64_t budget = sb.budget;
        put("budget", &budget, sizeof budget);
        put("covthr", &covThr, sizeof covThr);
        put("covmode", &covMode, sizeof covMode);
        fclose(f);
        pairs_ += sb.npairs;
    }
private:
    std::string prefix_;
    long long most_ = 0, pairs_ = 0, calls_ = 0;
    std::mutex mutex_;
};
CoarseDump& Dump() { static CoarseDump* dump = new CoarseDump; return *dump; }

// The alignment step's own parameters, parsed into par as structurealign parses them. The list is in memory: the
// prefilter database the step's argument list names does not exist and is not checked.
void ParseAlignParameters(LocalParameters& par, const CoarseOptions& options)
{
    FoldseekClearSetFlags(*PLAN.alignCommand);
    std::vector<std::string> arguments = {PLAN.query, PLAN.target + PLAN.indexext, options.tmpdir + "/pref",
                                          options.tmpdir + "/strualn"};
    for(const std::string& token: FoldseekTokens(PLAN.alignPar)) arguments.push_back(token);
    std::vector<const char*> argv;
    for(const std::string& argument: arguments) argv.push_back(argument.c_str());
    Command command = *PLAN.alignCommand;
    command.databases[2].validator = nullptr;
    par.parseParameters((int)argv.size(), argv.data(), command, true, 0, 0);
}

// One part of the view's database (its sequences, 3Di letters or CA) read for the view's entries alone
class ViewReader {
public:
    enum Part { SEQUENCES, LETTERS, CA };
    ViewReader(const QueryView& view, Part part, int threads) {
        index_.reserve(view.Entries().size());
        unsigned int longest = 0;
        for(const QueryEntry& entry: view.Entries()) {
            const size_t offset = part == LETTERS? entry.ssoffset: part == CA? entry.caoffset: entry.seqoffset;
            const size_t length = part == LETTERS? entry.sslength: part == CA? entry.calength: entry.seqlength;
            index_.push_back({(unsigned int)entry.key, offset, (unsigned int)length});
            longest = std::max(longest, (unsigned int)length);
        }
        std::sort(index_.begin(), index_.end(),
            [](const DBReader<unsigned int>::Index& a, const DBReader<unsigned int>::Index& b) { return a.id < b.id; });
        reader_.reset(new DBReader<unsigned int>(index_.data(), index_.size(), 0, index_.empty()? 0: index_.back().id,
                                                 0, longest, threads));
        const std::string data = view.Database() + (part == LETTERS? "_ss": part == CA? "_ca": "");
        reader_->setDataFile(data.c_str());
        reader_->open(DBReader<unsigned int>::NOSORT);
    }
    ~ViewReader() { reader_->close(); }
    ViewReader(const ViewReader&) = delete;
    ViewReader& operator=(const ViewReader&) = delete;
    DBReader<unsigned int>* operator->() const { return reader_.get(); }
private:
    std::vector<DBReader<unsigned int>::Index> index_;
    std::unique_ptr<DBReader<unsigned int>> reader_;
};

// The matrices as structurealign builds them: 3Di, and BLOSUM62 (weight 0 under 3Di alone).
std::unique_ptr<SubstitutionMatrix> Matrix3Di(LocalParameters& par)
{
    return std::unique_ptr<SubstitutionMatrix>(
        new SubstitutionMatrix(par.scoringMatrixFile.values.aminoacid().c_str(), 2.1, par.scoreBias));
}
// factor: score units a bit (negative: the line's, 1.4 under 3Di+AA and 0 under 3Di alone)
std::unique_ptr<SubstitutionMatrix> MatrixAA(LocalParameters& par, float factor = -1.0f)
{
    std::string blosum;
    for(size_t i = 0; i < par.substitutionMatrices.size(); i++) {
        if(par.substitutionMatrices[i].name == "blosum62.out") {
            std::string matrixData((const char*)par.substitutionMatrices[i].subMatData, par.substitutionMatrices[i].subMatDataLen);
            std::string matrixName = par.substitutionMatrices[i].name;
            char* serialized = BaseMatrix::serialize(matrixName, matrixData);
            blosum.assign(serialized);
            free(serialized);
            break;
        }
    }
    const float aaFactor = factor >= 0.0f? factor: (par.alignmentType == LocalParameters::ALIGNMENT_TYPE_3DI_AA)? 1.4f: 0.0f;
    return std::unique_ptr<SubstitutionMatrix>(new SubstitutionMatrix(blosum.c_str(), aaFactor, par.scoreBias));
}

// A group of a list, scored in one call (RunCoarseAlign): its queries with their candidates, and the arrays the device
// scores (ScoreBatch) in page-locked memory the next group reuses.
struct Group {
    std::vector<unsigned int> qkeys;
    std::vector<std::vector<unsigned int>> candidates;
    int status = 1;
    std::string why;
    ScoreBatch batch;
    ScoreHostMemory memory;
};

// The groups' memory kept across calls (a session's, the walk's rounds) and never freed: page-locked memory freed after
// the device's teardown at the process's exit would fail.
std::mutex groupsmutex;
std::vector<std::unique_ptr<Group>>& FreeGroups()
{
    static std::vector<std::unique_ptr<Group>>* groups = new std::vector<std::unique_ptr<Group>>;
    return *groups;
}

// The groups between the thread that prepares them and the one that scores them, in order: at most depth taken at once
// (being prepared, prepared or on the device).
class GroupQueue {
public:
    explicit GroupQueue(size_t depth): depth_(depth) {}
    ~GroupQueue() { for(std::unique_ptr<Group>& g: ready_) Return(std::move(g)); }
    // a group to prepare, once fewer than depth are taken; null once stopped
    std::unique_ptr<Group> Take() {
        {   std::unique_lock<std::mutex> lock(mutex_);
            changed_.wait(lock, [this]() { return stopped_ || taken_ < depth_; });
            if(stopped_) return nullptr;
            taken_++;
        }
        std::lock_guard<std::mutex> lock(groupsmutex);
        if(FreeGroups().empty()) return std::unique_ptr<Group>(new Group);
        std::unique_ptr<Group> g = std::move(FreeGroups().back());
        FreeGroups().pop_back();
        return g;
    }
    // a group prepared
    void Put(std::unique_ptr<Group> g) {
        std::lock_guard<std::mutex> lock(mutex_);
        ready_.push_back(std::move(g));
        changed_.notify_all();
    }
    // no more groups (error: why the preparer ended)
    void Close(std::exception_ptr error = nullptr) {
        std::lock_guard<std::mutex> lock(mutex_);
        closed_ = true; error_ = error;
        changed_.notify_all();
    }
    // the next prepared group; null once closed and none is left
    std::unique_ptr<Group> Next() {
        std::unique_lock<std::mutex> lock(mutex_);
        changed_.wait(lock, [this]() { return closed_ || !ready_.empty(); });
        if(ready_.empty()) return nullptr;
        std::unique_ptr<Group> g = std::move(ready_.front());
        ready_.pop_front();
        return g;
    }
    // a group done with: its memory kept for the next
    void Give(std::unique_ptr<Group> g) {
        Return(std::move(g));
        std::lock_guard<std::mutex> lock(mutex_);
        taken_--;
        changed_.notify_all();
    }
    // the preparer stops at its next group
    void Stop() {
        std::lock_guard<std::mutex> lock(mutex_);
        stopped_ = true;
        changed_.notify_all();
    }
    std::exception_ptr Error() { std::lock_guard<std::mutex> lock(mutex_); return error_; }
private:
    static void Return(std::unique_ptr<Group> g) {
        g->qkeys.clear(); g->candidates.clear(); g->status = 1; g->why.clear(); g->batch = ScoreBatch();
        std::lock_guard<std::mutex> lock(groupsmutex);
        FreeGroups().push_back(std::move(g));
    }
    const size_t depth_;
    std::mutex mutex_;
    std::condition_variable changed_;
    std::deque<std::unique_ptr<Group>> ready_;
    size_t taken_ = 0;
    bool closed_ = false, stopped_ = false;
    std::exception_ptr error_;
};

}// namespace

CoarseReserve CoarseDeviceReserve(const CoarseOptions& options, const CandidateList& list, bool starts,
                                  std::string* reason,
                                  const std::unordered_map<unsigned long long, FoldseekDBEntry>* table)
{
    CoarseReserve r;
    std::shared_ptr<const FoldseekDB> tdb = FoldseekDB::Open(options.targets);
    if(!options.view || !tdb->Ok()) { if(reason) *reason = "cannot open the databases' indexes for the reserve"; return r; }
    // residues: the sequence record less its newline and terminator; a query's from the view, a target's from the table
    // when it holds the key
    auto qlength = [&options](unsigned long long key) -> long long {
        const QueryEntry* entry = options.view->Find(key);
        return entry && entry->seqlength >= 2? (long long)entry->seqlength - 2: -1;
    };
    auto tlength = [table, &tdb](unsigned long long key) -> long long {
        if(table) {
            auto it = table->find(key);
            if(it != table->end()) return it->second.seqlength >= 2? (long long)it->second.seqlength - 2: -1;
        }
        size_t offset = 0, bytes = 0;
        return tdb->FindSeq(key, offset, bytes) && bytes >= 2? (long long)bytes - 2: -1;
    };
    // per entry, over the host's threads (a list can hold millions of pairs): its query's length, its pairs with a
    // target length, their residues, and with starts each pair's memory and the largest direction codes
    struct Listed { long long ql = -1, npairs = 0, tseq = 0, maxdir = 0; std::vector<long long> pair; };
    std::vector<Listed> listed(list.size());
#pragma omp parallel for schedule(dynamic, 16)
    for(long long e = 0; e < (long long)list.size(); e++) {
        Listed& l = listed[e];
        l.ql = qlength(list[e].first);
        if(l.ql < 0) continue;
        for(unsigned int key: list[e].second) {
            const long long tl = tlength(key);
            if(tl < 0) continue;
            l.npairs++;
            l.tseq += tl;
            if(starts) { l.pair.push_back(CoarsePairBytes(l.ql, tl)); l.maxdir = std::max(l.maxdir, CoarseDirBytes(l.ql, tl)); }
        }
    }
    long long nq = 0, prof = 0, tseq = 0, npairs = 0, maxdir = 0;
    std::vector<long long> pair;  // the group's pairs' start memory
    // the profile's rows, the profiles, the target tracks and the tracks' matrices a call uploads
    const CoarseTracks* tracks = options.tracks.get();
    const int profiles = tracks? 2: 4, ntracks = tracks? 1 + (int)tracks->sizes.size(): 2;
    const int rows = tracks? ScoreProfileRows(ntracks): kCoarseAlphabet;
    const long long matrices = TrackMatrixEntries(tracks);
    // the groups as RunCoarseAlign closes them: a sixteenth of kCoarseGroupPairs first, each next twice the last
    size_t groupcap = kCoarseGroupPairs / 16;
    auto close = [&]() {
        r.upload = std::max(r.upload, (size_t)ScoreUploadBytes(nq, prof, tseq, npairs, profiles, ntracks, matrices));
        if(starts && !pair.empty()) {
            const size_t n = std::min(pair.size(), (size_t)kCoarsePart);
            std::nth_element(pair.begin(), pair.begin() + (n - 1), pair.end(), std::greater<long long>());
            long long launch = maxdir;
            for(size_t i = 0; i < n; i++) launch += pair[i];
            r.starts = std::max(r.starts, (size_t)launch);
        }
        nq = prof = tseq = npairs = maxdir = 0;
        pair.clear();
    };
    for(const Listed& l: listed) {
        if(l.ql < 0) continue;  // the scoring skips a query its database lacks
        nq++;
        prof += (long long)rows * l.ql;
        npairs += l.npairs;
        tseq += l.tseq;
        if(starts) { pair.insert(pair.end(), l.pair.begin(), l.pair.end()); maxdir = std::max(maxdir, l.maxdir); }
        if((size_t)npairs >= groupcap) { close(); groupcap = std::min(kCoarseGroupPairs, groupcap * 2); }
    }
    close();
    return r;
}

int RunCoarseAlign(
    const CoarseOptions& options, size_t topn,
    const std::function<void(unsigned int querykey, const std::vector<unsigned long long>& keys,
                             const std::vector<float>& starts, const std::vector<int>& scores)>& onquery,
    std::string* reason, const CandidateList& list)
{
    auto fail = [reason](const std::string& why, int code) { if(reason) *reason = why; return code; };
    // MMseqs2's parameter singleton and the plan are the process's: a call parses them and reads what it needs under
    // this lock
    std::unique_lock<std::recursive_mutex> params(FoldseekParamsMutex());
    if(!PLAN.alignCommand) return fail("the Foldseek plan is not prepared", -1);
    if(!options.view) return fail("the coarse alignment has no queries", -1);
    if(!options.reserve.upload) return fail("the coarse alignment's device reserve is not computed", -1);
    HostLedger::Scope scoring("stage1-score-context");
    // the call's setup and body in laps (score-ctx-*): what the context's total holds beyond them is the teardown
    auto lapped = std::chrono::steady_clock::now();
    auto lap = [&lapped](const char* name) {
        const auto now = std::chrono::steady_clock::now();
        HostLedger::Add(name, std::chrono::duration<double>(now - lapped).count());
        lapped = now;
    };

    // the alignment step's own parameters, parsed as it would parse them
    LocalParameters& par = LocalParameters::getLocalInstance();
    ParseAlignParameters(par, options);
    lap("score-ctx-parse");
    if(par.alignmentType != LocalParameters::ALIGNMENT_TYPE_3DI_AA && par.alignmentType != LocalParameters::ALIGNMENT_TYPE_3DI)
        return fail("the coarse alignment on the device aligns with 3Di or 3Di+AA", 0);
    const int threads = par.threads > 0? par.threads: 1;
    const int maxSeqLen = par.maxSeqLen;
    const bool biasCorrection = par.compBiasCorrection;
    const float biasScale = par.compBiasCorrectionScale;
    // the tracks path: the letters, matrices and gaps given (CoarseTracks), the amino acids' matrix at its factor
    const CoarseTracks* tracks = options.tracks.get();
    const int gapOpen = tracks? tracks->gapopen: par.gapOpen.values.aminoacid();
    const int gapExtend = tracks? tracks->gapextend: par.gapExtend.values.aminoacid();
    const int ntracks = tracks? 1 + (int)tracks->sizes.size(): 2;
    // a query's profile rows (ScoreProfileRows on the tracks path) and the rows the scoring stages
    const int rows = tracks? ScoreProfileRows(ntracks): kCoarseAlphabet;
    const int stagedrows = tracks? tracks->Rows(): kCoarseAlphabet;
    const std::string pdb1 = par.db1, pdb2 = par.db2;
    const float covThr = par.covThr;
    const int covMode = par.covMode;

    MyMpTimer<> prep; prep.Start();
    auto mark = [&](const char* name) { prep.Stop(); HostLedger::Add(name, prep.GetElapsedTime()); prep.Start(); };

    // the matrices as structurealign builds them, kept for the next call with the start's aligners, which point to them
    // (a call at a time: the scorings run one after another)
    struct Kept {
        std::string matrices, ca;  // what each part was built for
        std::unique_ptr<SubstitutionMatrix> mat3Di, matAA;
        std::string aatracks;  // the tracks path's amino-acid matrix: its factor and bias, and its device entries
        std::unique_ptr<SubstitutionMatrix> matAAtracks;
        std::vector<short> aamat;
        std::unique_ptr<DBReader<unsigned int>> tCa;
        std::string targets;  // the target readers' database, threads and layout
        std::unique_ptr<IndexReader> tAA, t3Di;
    };
    static Kept kept;
    {   const std::string built = par.scoringMatrixFile.values.aminoacid() + '|' + std::to_string(par.scoreBias) + '|' +
                                  std::to_string(par.alignmentType);
        if(kept.matrices != built) {
            kept.mat3Di = Matrix3Di(par); kept.matAA = MatrixAA(par); kept.matrices = built;
        }
        const std::string aabuilt = tracks? std::to_string(tracks->aafactor) + '|' + std::to_string(par.scoreBias): "";
        if(tracks && kept.aatracks != aabuilt) {
            kept.matAAtracks = MatrixAA(par, (float)tracks->aafactor); kept.aatracks = aabuilt;
            kept.aamat = AminoAcidMatrix(*kept.matAAtracks);
        }
    }
    params.unlock();
    lap("score-ctx-matrices");
    SubstitutionMatrix& subMat3Di = *kept.mat3Di;
    SubstitutionMatrix& subMatAA = tracks? *kept.matAAtracks: *kept.matAA;
    if(subMatAA.alphabetSize != subMat3Di.alphabetSize) return fail("the two alphabets differ in size", -1);
    const int alphabet = subMat3Di.alphabetSize;
    if(alphabet != kCoarseAlphabet)
        return fail("the profiles' alphabet (" + std::to_string(alphabet) + ") is not the one the reserve counted", -1);

    // the databases as structurealign opens them; the list in memory carries no extended database type
    const bool alignmentIsExtended = false;
    // Foldseek's structurealign treats one database in both roles specially, always keeping a structure's pair with
    // itself (isIdentity)
    const std::string sequences = options.sequences.empty()? pdb2: options.sequences;
    const bool onedatabase = options.sequences.empty()? pdb1 == pdb2: options.view->Database() == sequences;
    // The target readers parse two indexes of the whole database (66.7M entries at AFDB50, seconds), opened by the
    // first scored group and kept open for the next call on the same database (--graph-walk's rounds
    std::unique_ptr<IndexReader>& tAADbr = kept.tAA;
    std::unique_ptr<IndexReader>& t3DiDbr = kept.t3Di;
    const std::string targetskey = sequences + '|' + std::to_string(threads) + '|' + std::to_string(alignmentIsExtended);
    // the tracks path reads no 3Di: its targets' letters are the tracks'
    auto openTargets = [&kept, &tAADbr, &t3DiDbr, db2 = sequences, threads, alignmentIsExtended, targetskey, tracks]() {
        HostLedger::Scope opening("score-prep-open-targets");
        if(tAADbr && (t3DiDbr || tracks) && kept.targets == targetskey) return;
        kept.targets.clear();
        tAADbr.reset(new IndexReader(db2, threads, alignmentIsExtended? IndexReader::SRC_SEQUENCES: IndexReader::SEQUENCES, 0));
        if(tracks) { kept.targets = targetskey; return; }
        std::string t3DiDbrName = StructureUtil::getIndexWithSuffix(db2, "_ss");
        bool is3DiIdx = Parameters::isEqualDbtype(FileUtil::parseDbType(t3DiDbrName.c_str()), Parameters::DBTYPE_INDEX_DB);
        t3DiDbr.reset(new IndexReader(is3DiIdx? t3DiDbrName: db2, threads,
                            alignmentIsExtended? IndexReader::SRC_SEQUENCES: IndexReader::SEQUENCES, 0,
                            DBReader<unsigned int>::USE_INDEX | DBReader<unsigned int>::USE_DATA,
                            alignmentIsExtended? "_seq_ss": "_ss"));
        kept.targets = targetskey;
    };
    // Opened by the first scored group.
    std::shared_future<void> targets = std::async(std::launch::deferred, [&openTargets]() { openTargets(); }).share();
    // the queries' sequences and 3Di letters, the view's entries alone (the tracks path: no 3Di; the lengths and ids
    // the sequences')
    ViewReader qAADbr(*options.view, ViewReader::SEQUENCES, threads);
    std::unique_ptr<ViewReader> q3DiReader(tracks? nullptr: new ViewReader(*options.view, ViewReader::LETTERS, threads));
    ViewReader& q3DiDbr = tracks? qAADbr: *q3DiReader;
    // Validate every query before any group can publish or trigger arena allocation.
    for(size_t id = 0; id < q3DiDbr->getSize(); ++id)
        if(q3DiDbr->getSeqLen(id) > CUSCORE_MAX_QUERY_LENGTH)
            return fail("a query is longer than the scoring kernel carries", 0);
    mark("score-prep-open");
    lap("score-ctx-open");
    // --coarse-refine: the CA readers; the targets' kept across calls (--graph-walk's rounds, a session's calls)
    std::unique_ptr<ViewReader> qCaDbr;
    std::unique_ptr<DBReader<unsigned int>>& tCaDbr = kept.tCa;
    if(options.starts) {
        if(Util::endsWith(".idx", sequences))
            return fail("--coarse-refine reads CA coordinates from a plain Foldseek database, not an index", -1);
        const std::string tca = sequences + (alignmentIsExtended? "_seq_ca": "_ca");
        if(!tCaDbr || kept.ca != tca + '|' + std::to_string(threads)) {
            tCaDbr.reset(new DBReader<unsigned int>(tca.c_str(), (tca + ".index").c_str(), threads, DBReader<unsigned int>::USE_INDEX | DBReader<unsigned int>::USE_DATA));
            tCaDbr->open(DBReader<unsigned int>::NOSORT);
            kept.ca = tca + '|' + std::to_string(threads);
        }
    }
    lap("score-ctx-pools");
    if(options.starts) qCaDbr.reset(new ViewReader(*options.view, ViewReader::CA, threads));

    // A group's arrays as the device scores them, in its page-locked memory (Group)
    auto prepare = [&](Group& g) -> int {
        auto failed = [&g](const std::string& why, int code) { g.why = why; return code; };
        {   HostLedger::Scope waiting("score-prep-wait-targets");
            targets.get();
        }
        HostLedger::Scope preparing("score-prep");
        MyMpTimer<> timer; timer.Start();
        auto mark = [&timer](const char* name) { timer.Stop(); HostLedger::Add(name, timer.GetElapsedTime()); timer.Start(); };
        const std::vector<unsigned int>& qkeys = g.qkeys;
        const std::vector<std::vector<unsigned int>>& candidates = g.candidates;
        const size_t nqueries = qkeys.size();
        // layout: queries' profiles and pairs' target sequences, offsets first; the entries of one query in the group
        // (a list cut into entries, as the local alignments' are) share its profiles, built for its first entry
        std::vector<int> qlen(nqueries);
        std::vector<long long> qprofoff(nqueries);
        std::vector<long long> firstpair(nqueries + 1, 0);  // each query's first pair
        std::vector<char> builds(nqueries, 1);  // the entry whose profiles are built: its query's first in the group
        std::unordered_map<unsigned int, size_t> firstentry;
        long long profentries = 0, tseqbytes = 0;
        int maxqlen = 0;
        std::vector<unsigned int> qids(nqueries);
        for(size_t id = 0; id < nqueries; id++) {
            qids[id] = q3DiDbr->getId(qkeys[id]);
            if(qids[id] == UINT_MAX) return failed("query " + std::to_string(qkeys[id]) + " is not in the call's view", -1);
            qlen[id] = (int)q3DiDbr->getSeqLen(qids[id]);
            maxqlen = std::max(maxqlen, qlen[id]);
            if(tracks) {
                auto it = tracks->Queries().entries.find(qkeys[id]);
                if(it == tracks->Queries().entries.end() || it->second.second != qlen[id])
                    return failed("query " + std::to_string(qkeys[id]) + (it == tracks->Queries().entries.end()? " has no letters":
                                  " has letters of another length") + " in the coarse tracks", -1);
            }
            auto first = firstentry.emplace(qkeys[id], id);
            if(first.second) {
                qprofoff[id] = profentries;
                profentries += (long long)rows * qlen[id];
            } else {
                qprofoff[id] = qprofoff[first.first->second];
                builds[id] = 0;
            }
            firstpair[id + 1] = firstpair[id] + (long long)candidates[id].size();
        }
        // the pairs' query, target id (the 3Di reader's) and length over the host's threads (a binary search of the
        // targets' index a pair), then the offsets
        const long long listed = firstpair[nqueries];
        std::vector<int> pairquery(listed), tlen(listed);
        std::vector<long long> tseqoff(listed);
        std::vector<unsigned int> tids(listed);
        bool self = false, absent = false, unlettered = false;
        DBReader<unsigned int>* tlenReader = (tracks? tAADbr: t3DiDbr)->sequenceReader;
    #pragma omp parallel for num_threads(threads) schedule(static) reduction(||: self, absent, unlettered)
        for(long long pp = 0; pp < listed; pp++) {
            const size_t id = (size_t)(std::upper_bound(firstpair.begin(), firstpair.end(), pp) - firstpair.begin()) - 1;
            const unsigned int tkey = candidates[id][(size_t)(pp - firstpair[id])];
            self = self || (onedatabase && tkey == qkeys[id]);
            pairquery[pp] = (int)id;
            tids[pp] = tlenReader->getId(tkey);
            // getSeqLen exits the process on an id the reader lacks: the key reported below, from this thread
            if(tids[pp] == UINT_MAX) { absent = true; tlen[pp] = 0; continue; }
            tlen[pp] = (int)tlenReader->getSeqLen(tids[pp]);
            if(tracks) {
                auto it = tracks->targets.entries.find(tkey);
                unlettered = unlettered || it == tracks->targets.entries.end() || it->second.second != tlen[pp];
            }
        }
        if(unlettered)
            for(long long pp = 0; pp < listed; pp++) {
                const unsigned int tkey = candidates[pairquery[pp]][(size_t)(pp - firstpair[pairquery[pp]])];
                auto it = tracks->targets.entries.find(tkey);
                if(tids[pp] != UINT_MAX && (it == tracks->targets.entries.end() || it->second.second != tlen[pp]))
                    return failed("target " + std::to_string(tkey) + (it == tracks->targets.entries.end()? " has no letters":
                                  " has letters of another length") + " in the coarse tracks", -1);
            }
        if(absent)
            for(long long pp = 0; pp < listed; pp++)
                if(tids[pp] == UINT_MAX)
                    return failed("target " + std::to_string(candidates[pairquery[pp]][(size_t)(pp - firstpair[pairquery[pp]])]) +
                                  " is not in the targets' database (" + sequences + ")", -1);
        if(self)
            for(size_t id = 0; id < nqueries; id++)
                for(unsigned int tkey: candidates[id])
                    if(tkey == qkeys[id])
                        return failed("a pair of structure " + std::to_string(tkey) + " with itself in one database", -1);
        for(long long pp = 0; pp < listed; pp++) { tseqoff[pp] = tseqbytes; tseqbytes += tlen[pp]; }
        if(maxqlen > CUSCORE_MAX_QUERY_LENGTH)
            return failed("a query is longer than the scoring kernel carries (" + std::to_string(maxqlen) + ")", 0);
        const long long npairs = (long long)pairquery.size();
        g.batch = ScoreBatch();
        g.batch.nqueries = (int)nqueries;
        if(npairs < 1) return 1;
        // the arena is sized around the computed reserve
        {   const long long upload = ScoreUploadBytes((long long)nqueries, profentries, tseqbytes, npairs, tracks? 2: 4,
                                                      ntracks, TrackMatrixEntries(tracks));
            if(upload > (long long)options.reserve.upload)
                return failed("a scoring call's upload (" + std::to_string(upload >> 20) + " MB) exceeds the "
                              "computed reserve (" + std::to_string(options.reserve.upload >> 20) + " MB)", -1);
        }
        mark("score-prep-candidates");
        // the arrays at 256-byte boundaries in one block; the reserve bounds every group's, so the call's groups fit
        // the first block their memory gets
        size_t at = 0;
        auto room = [&at](size_t bytes) { const size_t offset = at; at += (bytes + 255) & ~(size_t)255; return offset; };
        const size_t oqlen = room(nqueries * sizeof(int)), oqoff = room(nqueries * sizeof(long long)),
                     oprof = room((tracks? 2: 4) * (size_t)profentries * sizeof(short)), opq = room((size_t)npairs * sizeof(int)),
                     otoff = room((size_t)npairs * sizeof(long long)), otlen = room((size_t)npairs * sizeof(int)),
                     otseq = room((size_t)ntracks * (size_t)tseqbytes), oscores = room(2 * (size_t)npairs * sizeof(int));
        char* base = (char*)g.memory.Get(std::max(at, options.reserve.upload + 4096));
        if(!base) return failed("the group's host memory (" + std::to_string(at >> 20) + " MB) cannot be allocated", -1);
        int* gqlen = (int*)(base + oqlen);
        long long* gqprofoff = (long long*)(base + oqoff);
        int* gpairquery = (int*)(base + opq);
        long long* gtseqoff = (long long*)(base + otoff);
        int* gtlen = (int*)(base + otlen);
        std::copy(qlen.begin(), qlen.end(), gqlen);
        std::copy(qprofoff.begin(), qprofoff.end(), gqprofoff);
        std::copy(pairquery.begin(), pairquery.end(), gpairquery);
        std::copy(tseqoff.begin(), tseqoff.end(), gtseqoff);
        std::copy(tlen.begin(), tlen.end(), gtlen);
        // every entry of the profiles and every target byte is written below the tracks path: one profile (the forward
        // and the reversed query's), the target tracks' row codes after the amino acids'
        short* profAA = (short*)(base + oprof);
        short* prof3Di = tracks? profAA: profAA + profentries;
        short* rprofAA = tracks? profAA + profentries: prof3Di + profentries;
        short* rprof3Di = tracks? rprofAA: rprofAA + profentries;
        unsigned char* tseqAA = (unsigned char*)(base + otseq);
        unsigned char* tseq3Di = tseqAA + tseqbytes;

    #pragma omp parallel num_threads(threads)
        {
            int thread_idx = 0;
    #ifdef OPENMP
            thread_idx = omp_get_thread_num();
    #endif
            Sequence qSeqAA(maxSeqLen, qAADbr->getDbtype(), (const BaseMatrix*)&subMatAA, 0, false, biasCorrection);
            Sequence qSeq3Di(maxSeqLen, q3DiDbr->getDbtype(), (const BaseMatrix*)&subMat3Di, 0, false, biasCorrection);
            std::vector<std::vector<unsigned char>> reversed(tracks? tracks->sizes.size(): 0);
            std::vector<const unsigned char*> forward(reversed.size()), backward(reversed.size());
    #pragma omp for schedule(dynamic, 1)
            for(size_t id = 0; id < nqueries; id++) {
                if(!builds[id]) continue;
                if(tracks) {
                    const unsigned int qid = qAADbr->getId(qkeys[id]);
                    const unsigned int L = (unsigned int)qlen[id];
                    qSeqAA.mapSequence(id, qkeys[id], qAADbr->getData(qid, thread_idx), L);
                    const long long at = tracks->Queries().entries.find(qkeys[id])->second.first;
                    for(size_t f = 0; f < reversed.size(); f++) {
                        forward[f] = tracks->Queries().letters[f] + at;
                        reversed[f].assign(forward[f], forward[f] + L);
                        std::reverse(reversed[f].begin(), reversed[f].end());
                        backward[f] = reversed[f].data();
                    }
                    BuildTrackProfile(qSeqAA.numSequence, forward, (int)L, subMatAA, *tracks, biasCorrection, biasScale,
                                      profAA + qprofoff[id]);
                    qSeqAA.reverse();
                    BuildTrackProfile(qSeqAA.numSequence, backward, (int)L, subMatAA, *tracks, biasCorrection, biasScale,
                                      rprofAA + qprofoff[id]);
                    continue;
                }
                const unsigned int qid = qAADbr->getId(qkeys[id]);
                char* querySeqAA = qAADbr->getData(qid, thread_idx);
                char* querySeq3Di = q3DiDbr->getData(qids[id], thread_idx);
                const unsigned int L = (unsigned int)qlen[id];
                qSeq3Di.mapSequence(id, qkeys[id], querySeq3Di, L);
                qSeqAA.mapSequence(id, qkeys[id], querySeqAA, L);
                BuildProfiles(qSeqAA.numSequence, qSeq3Di.numSequence, (int)L, alphabet, subMatAA, subMat3Di,
                              biasCorrection, biasScale,
                              profAA + qprofoff[id], prof3Di + qprofoff[id]);
                qSeq3Di.reverse();
                qSeqAA.reverse();
                BuildProfiles(qSeqAA.numSequence, qSeq3Di.numSequence, (int)L, alphabet, subMatAA, subMat3Di,
                              biasCorrection, biasScale,
                              rprofAA + qprofoff[id], rprof3Di + qprofoff[id]);
            }
        }
        mark("score-prep-profiles");
        // target sequences, numeric: the pairs are in candidate order, so the p-th pair's key is the next one of its
        // query's list; the pairs over the host's threads, a pair's 3Di id the one found above
        {
    #pragma omp parallel num_threads(threads)
            {
                int thread_idx = 0;
    #ifdef OPENMP
                thread_idx = omp_get_thread_num();
    #endif
                Sequence tSeqAA(maxSeqLen, Parameters::DBTYPE_AMINO_ACIDS, (const BaseMatrix*)&subMatAA, 0, false, biasCorrection);
                Sequence tSeq3Di(maxSeqLen, Parameters::DBTYPE_AMINO_ACIDS, (const BaseMatrix*)&subMat3Di, 0, false, biasCorrection);
    #pragma omp for schedule(dynamic, 256)
                for(long long pp = 0; pp < listed; pp++) {
                    const size_t id = (size_t)pairquery[pp];
                    const unsigned int tkey = candidates[id][(size_t)(pp - firstpair[id])];
                    const unsigned int tid = tids[pp];
                    if(tracks) {
                        // the amino acids as by default; each track's letters
                        const int L = tlen[pp];
                        tSeqAA.mapSequence(tid, tkey, tAADbr->sequenceReader->getData(tid, thread_idx), (unsigned int)L);
                        memcpy(tseqAA + tseqoff[pp], tSeqAA.numSequence, (size_t)L);
                        const long long at = tracks->targets.entries.find(tkey)->second.first;
                        for(size_t f = 0; f < tracks->sizes.size(); f++)
                            memcpy(tseqAA + (f + 1) * (size_t)tseqbytes + tseqoff[pp], tracks->targets.letters[f] + at,
                                   (size_t)L);
                        continue;
                    }
                    const unsigned int taid = tAADbr->sequenceReader->getId(tkey);
                    char* targetSeq3Di = t3DiDbr->sequenceReader->getData(tid, thread_idx);
                    char* targetSeqAA = tAADbr->sequenceReader->getData(taid, thread_idx);
                    const int L = tlen[pp];
                    tSeq3Di.mapSequence(tid, tkey, targetSeq3Di, (unsigned int)L);
                    tSeqAA.mapSequence(taid, tkey, targetSeqAA, (unsigned int)L);
                    memcpy(tseq3Di + tseqoff[pp], tSeq3Di.numSequence, (size_t)L);
                    memcpy(tseqAA + tseqoff[pp], tSeqAA.numSequence, (size_t)L);
                }
            }
        }
        mark("score-prep-targets");
        ScoreBatch& batch = g.batch;
        batch.qlen = gqlen; batch.qprofoff = gqprofoff;
        batch.profentries = profentries;
        batch.prof_aa = profAA; batch.prof_3di = prof3Di;
        batch.rprof_aa = rprofAA; batch.rprof_3di = rprof3Di;
        batch.npairs = npairs; batch.pair_query = gpairquery; batch.tseqoff = gtseqoff; batch.tlen = gtlen;
        batch.tseqbytes = tseqbytes; batch.tseq_aa = tseqAA; batch.tseq_3di = tseq3Di;
        batch.gap_open = gapOpen; batch.gap_extend = gapExtend;
        batch.maxqlen = maxqlen;
        batch.single = tracks != nullptr; batch.rows = stagedrows; batch.ntracks = ntracks;
        for(int k = 2; k < ntracks; k++) batch.tseq_x[k - 2] = tseqAA + (size_t)k * tseqbytes;
        if(tracks) {
            batch.tmat[0] = kept.aamat.data(); batch.tsize[0] = kCoarseAlphabet;
            for(int f = 1; f < ntracks; f++) { batch.tmat[f] = tracks->matrices[f - 1].data(); batch.tsize[f] = tracks->sizes[f - 1]; }
        }
        batch.score_fwd = (int*)(base + oscores); batch.score_rev = batch.score_fwd + npairs;
        return 1;
    };


    // The queries [first, end) of a scored group, its pairs from p on (p advanced past theirs)
    auto rankrange = [&](const Group& g, int first, int end, long long& p) {
        const std::vector<unsigned int>& qkeys = g.qkeys;
        const std::vector<std::vector<unsigned int>>& candidates = g.candidates;
        const int* qlen = g.batch.qlen;
        const int* tlen = g.batch.tlen;
        const int* fwd = g.batch.score_fwd;
        const int* rev = g.batch.score_rev;
        HostLedger::Scope ranking("score-prep-rank");
        const int n = end - first;
        std::vector<std::vector<Candidate>> kept(n);
        std::vector<size_t> keep(n);
        for(int id = first; id < end; id++) {
            std::vector<Candidate>& kq = kept[id - first];
            for(size_t c = 0; c < candidates[id].size(); c++, p++) {
                kq.push_back({candidates[id][c], tlen[p], fwd[p] - rev[p], p});
            }
            std::sort(kq.begin(), kq.end(), Better);
            keep[id - first] = (topn && kq.size() > topn)? topn: kq.size();
        }
        // the starts
        std::vector<std::vector<float>> starts(n);
        std::vector<std::vector<CoarseStat>> stats(n);  // zero: no superposition
        std::vector<std::vector<char>> status(n);    // per pair: 0 started, 1 no backtrace, 2 no CA, 3 degenerate
        std::vector<char> qnoca(n, 0);
        std::vector<std::vector<CoarseLocal>> local(options.local? n: 0);
        for(int i = 0; i < (int)local.size(); i++) local[i].resize(keep[i]);
        if(options.starts) {
            HostLedger::Scope coarseopts("score-prep-seeds");
            for(int i = 0; i < n; i++) {
                const int id = first + i;
                const size_t K = keep[i];
                if(!K) continue;
                starts[i].assign(K * 12, 0.0f);
                for(size_t k = 0; k < K; k++) starts[i][k * 12] = starts[i][k * 12 + 4] = starts[i][k * 12 + 8] = 1.0f;
                stats[i].resize(K);
                status[i].assign(K, 2);
                if((*qCaDbr)->getId(qkeys[id]) == UINT_MAX) qnoca[i] = 1;
            }
            // On the device (cucoarse): the aligner's three passes and the fit for every delivered pair at once, the
            // profiles and targets already there. The CA records are decoded on the host threads.
            {
                HostLedger::Scope gpu("seed-gpu");
                struct Ref { int i; size_t k; };
                std::vector<Ref> refs;
                std::vector<long long> qoff(n, -1);
                long long qn = 0;
                for(int i = 0; i < n; i++)
                    if(keep[i] && !qnoca[i]) { qoff[i] = qn; qn += 3LL * qlen[first + i]; for(size_t k = 0; k < keep[i]; k++) refs.push_back({i, k}); }
                const int np = (int)refs.size();
                // a target's CA once however many pairs name it
                std::vector<long long> pairv(np), qxo(np), txo(np, -1);
                std::unordered_map<long long, long long> toffof;
                std::vector<std::pair<long long, int>> tdecode;  // (CA record id, length) at its offset's order
                long long tn = 0;
                for(int x = 0; x < np; x++) {
                    const Ref& r = refs[x];
                    pairv[x] = kept[r.i][r.k].pair;
                    qxo[x] = qoff[r.i];
                    const long long tcid = (long long)tCaDbr->getId((unsigned int)kept[r.i][r.k].key);
                    if(tcid == (long long)UINT_MAX) continue;
                    auto it = toffof.find(tcid);
                    if(it == toffof.end()) {
                        it = toffof.emplace(tcid, tn).first;
                        tdecode.push_back({tcid, tlen[pairv[x]]});
                        tn += 3LL * tlen[pairv[x]];
                    }
                    txo[x] = it->second;
                }
                std::vector<long long> tdoff(tdecode.size());
                { long long o = 0; for(size_t u = 0; u < tdecode.size(); u++) { tdoff[u] = o; o += 3LL * tdecode[u].second; } }
                std::unique_ptr<float[]> qxyzbuf(new float[std::max<long long>(qn, 1)]), txyzbuf(new float[std::max<long long>(tn, 1)]);
                float* qxyzall = qxyzbuf.get();
                float* txyzall = txyzbuf.get();
                const auto caclock = std::chrono::steady_clock::now();
        #pragma omp parallel num_threads(threads)
                {
                    int thread_idx = 0;
        #ifdef OPENMP
                    thread_idx = omp_get_thread_num();
        #endif
                    Coordinate16 qc, tc;
        #pragma omp for schedule(dynamic, 64)
                    for(int i = 0; i < n; i++) {
                        if(qoff[i] < 0) continue;
                        const unsigned int L = (unsigned int)qlen[first + i];
                        const size_t qcid = (*qCaDbr)->getId(qkeys[first + i]);
                        const float* xyz = qc.read((*qCaDbr)->getData(qcid, thread_idx), L, (*qCaDbr)->getEntryLen(qcid));
                        std::copy(xyz, xyz + 3 * (size_t)L, qxyzall + qoff[i]);
                    }
        #pragma omp for schedule(dynamic, 256)
                    for(long long u = 0; u < (long long)tdecode.size(); u++) {
                        const size_t tcid = (size_t)tdecode[u].first;
                        const int Lt = tdecode[u].second;
                        const float* xyz = tc.read(tCaDbr->getData(tcid, thread_idx), Lt, tCaDbr->getEntryLen(tcid));
                        std::copy(xyz, xyz + 3 * (size_t)Lt, txyzall + tdoff[u]);
                    }
                }
                // the pairs with a target CA go to the device; the others keep status 2 and the identity
                std::vector<int> sel;
                for(int x = 0; x < np; x++) if(txo[x] >= 0) sel.push_back(x);
                const int ns = (int)sel.size();
                CoarseBatch sb;
                std::vector<long long> sp(ns), sq(ns), st(ns);
                for(int y = 0; y < ns; y++) { sp[y] = pairv[sel[y]]; sq[y] = qxo[sel[y]]; st[y] = txo[sel[y]]; }
                std::vector<float> tfm((size_t)ns * 12, 0.0f), rm(ns), tq(ns), tt(ns);
                for(int y = 0; y < ns; y++) tfm[y * 12] = tfm[y * 12 + 4] = tfm[y * 12 + 8] = 1.0f;
                std::vector<char> sst(ns, 1);
                std::vector<int> sn(ns, 0), snseg(ns, 0), sseg((size_t)ns * sb.segcap * 3);
                sb.npairs = ns; sb.pair = sp.data();
                sb.qxyz = qxyzall; sb.qxyzn = qn; sb.qxyzoff = sq.data();
                sb.txyz = txyzall; sb.txyzn = tn; sb.txyzoff = st.data();
                sb.tfm = tfm.data(); sb.status = sst.data(); sb.n = sn.data();
                sb.rmsd = rm.data(); sb.tmq = tq.data(); sb.tmt = tt.data(); sb.nseg = snseg.data(); sb.seg = sseg.data();
                // the starts' working size: the computed reserve
                sb.budget = options.reserve.starts;
                // local: every traced pair's window and runs, and its TM-score normalised by the alignment's length
                std::vector<int> swin(options.local? (size_t)ns * 5: 0, -1);
                if(options.local) { sb.window = swin.data(); sb.tmsearch = true; sb.tmcover = 0.0f; sb.tmalign = true; }
                auto coverage = [covThr, covMode](int qs, int qe, int L, int ts, int te, int Lt) {
                    return Util::hasCoverage(covThr, covMode, StructureSmithWaterman::computeCov(qs, qe, L),
                                             StructureSmithWaterman::computeCov(ts, te, Lt));
                };
                HostLedger::Add("seed-gpu-ca", std::chrono::duration<double>(std::chrono::steady_clock::now() - caclock).count());
                std::string why;
                if(!tracks && Dump().On()) Dump().Write(g.batch, sb, covThr, covMode);
                const auto devclock = std::chrono::steady_clock::now();
                const bool coarsedone = CoarseOnDevice(sb, coverage, &why);
                HostLedger::Add("seed-gpu-device", std::chrono::duration<double>(std::chrono::steady_clock::now() - devclock).count());
                if(!coarsedone) {
                    fprintf(stderr, "ERROR: device coarse fits: %s\n", why.c_str());
                    throw std::runtime_error("device coarse fits failed: " + why);
                }
        #pragma omp parallel for num_threads(threads) schedule(dynamic, 1024)
                for(int y = 0; y < ns; y++) {
                    const Ref& r = refs[sel[y]];
                    status[r.i][r.k] = sst[y];
                    if(sst[y] != 0) continue;
                    std::copy(tfm.begin() + (size_t)y * 12, tfm.begin() + (size_t)(y + 1) * 12, starts[r.i].begin() + r.k * 12);
                    CoarseStat& stt = stats[r.i][r.k];
                    stt.n = sn[y]; stt.rmsd = rm[y]; stt.tmq = tq[y]; stt.tmt = tt[y];
                    stt.segs.clear();
                    for(int g = 0; g < std::min(snseg[y], sb.segcap); g++) {
                        const int* sg = sseg.data() + ((size_t)y * sb.segcap + g) * 3;
                        AppendSegment(stt.segs, sg[0], sg[1], sg[2]);
                    }
                    if(snseg[y] > sb.segcap) stt.segs += ";...";
                }
                if(options.local) {
                    HostLedger::Scope localising("local-alignments");
                    // pairs with more than segcap runs are traced again with room for the most runs; the retrace must
                    // reproduce the first trace
                    std::vector<int> over, slot(ns, -1), oseg;
                    int most = 0;
                    for(int y = 0; y < ns; y++)
                        if(sst[y] == 0 && snseg[y] > sb.segcap) { slot[y] = (int)over.size(); over.push_back(y); most = std::max(most, snseg[y]); }
                    if(!over.empty()) {
                        HostLedger::Scope again("local-runs-again");
                        const int no = (int)over.size();
                        CoarseBatch ob;
                        std::vector<long long> op(no), oq(no), ot(no);
                        for(int o = 0; o < no; o++) { op[o] = sp[over[o]]; oq[o] = sq[over[o]]; ot[o] = st[over[o]]; }
                        std::vector<float> otfm((size_t)no * 12, 0.0f), orm(no), otq(no), ott(no);
                        std::vector<char> ost(no, 1);
                        std::vector<int> on(no, 0), onseg(no, 0), owin((size_t)no * 5, -1);
                        oseg.assign((size_t)no * most * 3, 0);
                        ob.npairs = no; ob.pair = op.data();
                        ob.qxyz = qxyzall; ob.qxyzn = qn; ob.qxyzoff = oq.data();
                        ob.txyz = txyzall; ob.txyzn = tn; ob.txyzoff = ot.data();
                        ob.segcap = most;
                        ob.tfm = otfm.data(); ob.status = ost.data(); ob.n = on.data();
                        ob.rmsd = orm.data(); ob.tmq = otq.data(); ob.tmt = ott.data(); ob.nseg = onseg.data(); ob.seg = oseg.data();
                        ob.window = owin.data();
                        ob.budget = options.reserve.starts;
                        if(!CoarseOnDevice(ob, coverage, &why)) throw std::runtime_error("the local alignments' runs traced again: " + why);
                        for(int o = 0; o < no; o++) {
                            const int y = over[o];
                            if(ost[o] != 0 || on[o] != sn[y] || onseg[o] != snseg[y] ||
                               !std::equal(owin.begin() + 5 * o, owin.begin() + 5 * (o + 1), swin.begin() + 5 * (size_t)y))
                                throw std::runtime_error("the local alignments: a pair traced again for its runs differs from its "
                                                         "first trace");
                        }
                        if(options.tracedagain) *options.tracedagain += (unsigned long long)no;
                    }
                    if(options.mostruns) for(int y = 0; y < ns; y++) *options.mostruns = std::max(*options.mostruns, snseg[y]);
                    // a pair's run lengths must sum to its aligned pairs
                    bool cut = false;
                    for(int y = 0; y < ns; y++) {
                        if(sst[y] != 0) continue;
                        const Ref& r = refs[sel[y]];
                        CoarseLocal& a = local[r.i][r.k];
                        const int* w = swin.data() + (size_t)y * 5;
                        const int cap = slot[y] >= 0? most: sb.segcap;
                        const int* runs = slot[y] >= 0? oseg.data() + (size_t)slot[y] * most * 3: sseg.data() + (size_t)y * sb.segcap * 3;
                        a.traced = true;
                        a.qs = w[1]; a.qe = w[2]; a.ts = w[3]; a.te = w[4];
                        a.runs.assign(runs, runs + 3 * (size_t)std::min(snseg[y], cap));
                        a.tm = tq[y];
                        long long pairs = 0;
                        for(size_t g = 0; g < a.runs.size(); g += 3) pairs += a.runs[g + 2];
                        cut = cut || snseg[y] > cap || pairs != sn[y];
                    }
                    if(cut) throw std::runtime_error("the local alignments: a pair's runs do not hold its aligned pairs");
                    // mean LDDT of each traced pair on host threads, tasks of at most 64 pairs of one query; a thread
                    // reinitialises its calculator only when the query changes
                    HostLedger::Scope lddtscope("local-lddt");
                    std::vector<std::vector<int>> ysof(n);
                    int maxq = 1, maxt = 1;
                    for(int y = 0; y < ns; y++)
                        if(sst[y] == 0) {
                            ysof[refs[sel[y]].i].push_back(y);
                            maxq = std::max(maxq, qlen[first + refs[sel[y]].i]);
                            maxt = std::max(maxt, tlen[sp[y]]);
                        }
                    struct Task { int i; size_t begin, end; };
                    std::vector<Task> tasks;
                    for(int i = 0; i < n; i++)
                        for(size_t b = 0; b < ysof[i].size(); b += 64) tasks.push_back({i, b, std::min(ysof[i].size(), b + 64)});
                    static std::atomic<unsigned long long> calls{0};
                    const unsigned long long call = ++calls;
        #pragma omp parallel num_threads(threads)
                    {
                        static thread_local std::unique_ptr<LDDTCalculator> lddt;
                        static thread_local int lddtq = 0, lddtt = 0, lddti = -1;
                        static thread_local unsigned long long lddtcall = 0;
                        std::string backtrace;
        #pragma omp for schedule(dynamic, 1)
                        for(size_t k = 0; k < tasks.size(); k++) {
                            const int i = tasks[k].i;
                            if(!lddt || lddtq < maxq + 1 || lddtt < maxt + 1) {
                                lddtq = std::max(lddtq, maxq + 1); lddtt = std::max(lddtt, maxt + 1);
                                lddt.reset(new LDDTCalculator(lddtq, lddtt));
                                lddti = -1;
                            }
                            if(lddtcall != call || lddti != i) {
                                const int L = qlen[first + i];
                                float* qx = qxyzall + qoff[i];
                                lddt->initQuery(L, qx, qx + L, qx + 2 * L);
                                lddtcall = call; lddti = i;
                            }
                            for(size_t u = tasks[k].begin; u < tasks[k].end; u++) {
                                const int y = ysof[i][u];
                                const Ref& r = refs[sel[y]];
                                CoarseLocal& a = local[r.i][r.k];
                                if(a.runs.empty()) { a.lddt = 0.0; continue; }
                                backtrace.clear();
                                for(size_t g = 0; g < a.runs.size(); g += 3) {
                                    if(g) {
                                        backtrace.append(a.runs[g] - a.runs[g - 3] - a.runs[g - 1], 'I');
                                        backtrace.append(a.runs[g + 1] - a.runs[g - 2] - a.runs[g - 1], 'D');
                                    }
                                    backtrace.append(a.runs[g + 2], 'M');
                                }
                                const int Lt = tlen[sp[y]];
                                float* tx = txyzall + st[y];
                                a.lddt = lddt->computeLDDTScore(Lt, a.runs[0], a.runs[1], backtrace, tx, tx + Lt, tx + 2 * Lt).avgLddtScore;
                            }
                        }
                    }
                }
            }
        }
        for(int i = 0; i < n; i++) {
            const int id = first + i;
            const size_t K = keep[i];
            std::vector<unsigned long long> keys;
            std::vector<int> scores;
            keys.reserve(K); scores.reserve(K);
            for(size_t k = 0; k < K; k++) { keys.push_back(kept[i][k].key); scores.push_back(kept[i][k].score); }
            if(options.starts && K && !options.local) {
                if(qnoca[i]) fprintf(stderr, "SEEDS query %u: no CA record; identity seeds\n", qkeys[id]);
                size_t counts[4] = {0, 0, 0, 0};
                if(!qnoca[i]) for(char st: status[i]) counts[(int)st]++;
                fprintf(stderr, "SEEDS query %u: %zu of %zu seeded (%zu no backtrace, %zu no CA record, %zu degenerate) on %s\n",
                        qkeys[id], counts[0], K, counts[1], counts[2], counts[3], tracks? "tracks,aa": "3di,aa");
            }
            onquery(qkeys[id], keys, options.starts && K? starts[i]: std::vector<float>(), scores);
            if(options.local) options.local(qkeys[id], keys, local[i]);
        }
    };

    // The groups in the list's order: a host thread prepares each (prepare) while this one scores the groups before it
    // and ranks and delivers them, at most `depth` groups out at once.
    GroupQueue queue(2);
    size_t totalpairs = 0;
    for(const auto& entry: list) totalpairs += entry.second.size();
    std::thread preparer([&]() {
        try {
            std::vector<unsigned int> qkeys;
            std::vector<std::vector<unsigned int>> candidates;
            size_t grouppairs = 0, groupcap = kCoarseGroupPairs / 16;
            auto flush = [&]() {
                if(qkeys.empty()) return true;
                std::unique_ptr<Group> g = queue.Take();
                if(!g) return false;  // the scoring stopped
                g->qkeys.swap(qkeys); g->candidates.swap(candidates);
                qkeys.clear(); candidates.clear(); grouppairs = 0;
                const bool ok = (g->status = prepare(*g)) == 1;
                queue.Put(std::move(g));
                return ok;
            };
            bool going = true;
            for(auto entry = list.begin(); going && entry != list.end(); ++entry) {
                qkeys.push_back(entry->first);
                candidates.push_back(entry->second);
                grouppairs += entry->second.size();
                if(grouppairs < groupcap) continue;
                groupcap = std::min(kCoarseGroupPairs, groupcap * 2);
                going = flush();
            }
            if(going) flush();
            queue.Close();
        } catch(...) { queue.Close(std::current_exception()); }
    });
    int status = 1;
    std::string why;
    {   // however this scope is left: the preparer stopped and joined
        struct Leave {
            GroupQueue& queue; std::thread& preparer;
            ~Leave() { queue.Stop(); preparer.join(); }
        } leave{queue, preparer};
        while(status == 1) {
            std::unique_ptr<Group> g = queue.Next();
            if(!g) break;
            HostLedger::Scope group("stage1-score");
            if(g->status != 1) { status = g->status; why = g->why; queue.Give(std::move(g)); break; }
            if(g->batch.npairs < 1) {
                for(unsigned int key: g->qkeys) onquery(key, {}, {}, {});
                queue.Give(std::move(g));
                continue;
            }
            MyMpTimer<> timer; timer.Start();
            bool ok;
            {   HostLedger::Scope kernel("stage1-score-device");
                long long p = 0;
                ok = ScoreOnDevice(g->batch, &why, [&](int first, int end) { rankrange(*g, first, end, p); });
            }
            queue.Give(std::move(g));
            timer.Stop(); HostLedger::Add("score-prep-device", timer.GetElapsedTime());
            if(!ok) status = -1;
        }
    }
    if(std::exception_ptr error = queue.Error()) std::rethrow_exception(error);
    if(status != 1 && reason) *reason = why;
    if(totalpairs == 0) return fail("the list names no pair", -1);
    lap("score-ctx-body");
    return status;
}

int CoarseTracks::Rows() const
{
    int r = kCoarseAlphabet;
    for(int k: sizes) r += k;
    return r;
}

bool CoarseTracksValid(const CoarseTracks& t, std::string* reason)
{
    auto fail = [reason](const std::string& why) { if(reason) *reason = why; return false; };
    const size_t F = t.sizes.size();
    if(F < 1 || (int)F > CUSCORE_MAX_TRACKS - 1)
        return fail("1 to " + std::to_string(CUSCORE_MAX_TRACKS - 1) + " tracks, not " + std::to_string(F));
    if(t.matrices.size() != F || t.bias.size() != F || t.targets.letters.size() != F || t.Queries().letters.size() != F)
        return fail("a track's parts are missing");
    if(t.Rows() > 256) return fail("the profile's rows (" + std::to_string(t.Rows()) + ") exceed 256");
    if(2 * TrackMatrixEntries(&t) > CUSCORE_TRACK_MATRIX_BYTES)
        return fail("the matrices' entries (" + std::to_string(TrackMatrixEntries(&t)) + ", the amino acids' with them) "
                    "exceed the device's " + std::to_string(CUSCORE_TRACK_MATRIX_BYTES / 2));
    if(!(t.aafactor > 0)) return fail("the amino acids' factor is not positive");
    if(t.gapextend < 1 || t.gapopen < t.gapextend) return fail("gap open must be at least gap extend, both positive");
    for(size_t f = 0; f < F; f++) {
        const int K = t.sizes[f];
        if(K < 1 || K > 255) return fail("track " + std::to_string(f) + " has " + std::to_string(K) + " letters");
        if(t.matrices[f].size() != (size_t)K * K) return fail("track " + std::to_string(f) + "'s matrix is not its size squared");
        if(t.bias[f] != 0 && t.bias[f] != 1) return fail("track " + std::to_string(f) + "'s bias is neither 0 nor 1");
        // Foldseek's bias reads the letters as amino-acid codes
        const int top = t.bias[f] == 1? std::min(K, kCoarseAlphabet): K;
        for(const CoarseLetters* set: {&t.targets, &t.queries}) {
            if(set == &t.queries && !t.apart) continue;
            const unsigned char* at = set->letters[f];
            unsigned char most = 0;
            for(long long r = 0; r < set->total; r++) most = std::max(most, at[r]);
            if(set->total > 0 && most >= top)
                return fail("track " + std::to_string(f) + " has letter " + std::to_string(most) + " of " +
                            std::to_string(top) + (top < K? " (Foldseek's bias)": ""));
        }
    }
    return true;
}

bool CoarseMatrices(const CoarseOptions& options, double aafactor, short* mat3di, short* mataa, unsigned char* code3di,
                    double* backaa, int* gaps, std::string* reason)
{
    std::unique_lock<std::recursive_mutex> params(FoldseekParamsMutex());
    if(!PLAN.alignCommand) { if(reason) *reason = "the Foldseek plan is not prepared"; return false; }
    LocalParameters& par = LocalParameters::getLocalInstance();
    ParseAlignParameters(par, options);
    std::unique_ptr<SubstitutionMatrix> m3 = Matrix3Di(par);
    std::unique_ptr<SubstitutionMatrix> ma = MatrixAA(par, aafactor > 0? (float)aafactor: -1.0f);
    if(m3->alphabetSize != kCoarseAlphabet || ma->alphabetSize != kCoarseAlphabet) {
        if(reason) *reason = "the matrices' alphabets are not " + std::to_string(kCoarseAlphabet) + " letters";
        return false;
    }
    for(int a = 0; a < kCoarseAlphabet; a++)
        for(int b = 0; b < kCoarseAlphabet; b++) {
            mat3di[a * kCoarseAlphabet + b] = m3->subMatrix[a][b];
            mataa[a * kCoarseAlphabet + b] = ma->subMatrix[a][b];
        }
    for(int c = 0; c < 256; c++) code3di[c] = m3->aa2num[c];
    for(int a = 0; a < kCoarseAlphabet; a++) backaa[a] = ma->pBack[a];
    // gaps: open, extend, the composition bias (on or off) and its scale in thousandths, the score bias in thousandths
    gaps[0] = par.gapOpen.values.aminoacid(); gaps[1] = par.gapExtend.values.aminoacid();
    gaps[2] = par.compBiasCorrection; gaps[3] = (int)std::lround(1000.0 * par.compBiasCorrectionScale);
    gaps[4] = (int)std::lround(1000.0 * par.scoreBias);
    return true;
}
