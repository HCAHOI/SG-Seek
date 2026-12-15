#include "libutil/mybase.h"
#include "FoldseekDBIndex.h"

#include <fcntl.h>
#include <algorithm>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdlib>
#include <cstring>
#include <mutex>

namespace {

std::mutex dbsmutex;
std::unordered_map<std::string, std::shared_ptr<const FoldseekDB>> dbs;

// Call visit(key, rest, eol) for every line "key<TAB>rest" of the mapped file.
template<typename Visitor>
void ForEachLine(const char* p, const char* const end, Visitor visit)
{
    while(p < end) {
        const char* line = p;
        while(p < end && *p != '\n') ++p;
        const char* eol = p;
        if(p < end) ++p;
        char* after = nullptr;
        const unsigned long long key = strtoull(line, &after, 10);
        if(after == line || after >= eol || *after != '\t') continue;
        visit(key, after + 1, eol);
    }
}

// "offset<TAB>length" from rest; false if malformed.
bool ParseRecord(const char* rest, const char* eol, size_t& offset, size_t& length)
{
    char* after = nullptr;
    offset = strtoull(rest, &after, 10);
    if(after == rest || after >= eol || *after != '\t') return false;
    const char* second = after + 1;
    length = strtoull(second, &after, 10);
    return after != second;
}

// The rest of a key's line after the key's tab, or null.
const char* Rest(const char* line, const char* eol)
{
    const char* tab = line;
    while(tab < eol && *tab != '\t') ++tab;
    return tab < eol? tab + 1: nullptr;
}

}// namespace

std::shared_ptr<const FoldseekDB> FoldseekDB::Open(const std::string& prefix)
{
    {   std::lock_guard<std::mutex> lock(dbsmutex);
        auto it = dbs.find(prefix);
        if(it != dbs.end()) return it->second;
    }
    auto db = std::make_shared<FoldseekDB>();
    db->ok_ = Map(prefix + ".lookup", db->lookup_) && Map(prefix + ".index", db->index_) &&
              Map(prefix + "_ca.index", db->caindex_);
    if(db->ok_ && !Map(prefix + "_ss.index", db->ssindex_)) Unmap(db->ssindex_);
    std::lock_guard<std::mutex> lock(dbsmutex);
    return dbs[prefix] = db;
}

FoldseekDB::~FoldseekDB()
{
    Unmap(lookup_); Unmap(index_); Unmap(caindex_); Unmap(ssindex_);
}

bool FoldseekDB::Map(const std::string& path, Mapped& into)
{
    into.fd = open(path.c_str(), O_RDONLY);
    if(into.fd < 0) return false;
    struct stat st;
    if(fstat(into.fd, &st) < 0 || st.st_size <= 0) return false;
    into.size = (size_t)st.st_size;
    into.data = (const char*)mmap(nullptr, into.size, PROT_READ, MAP_PRIVATE, into.fd, 0);
    return into.data != MAP_FAILED;
}

void FoldseekDB::Unmap(Mapped& mapped)
{
    if(mapped.data && mapped.data != MAP_FAILED) munmap((void*)mapped.data, mapped.size);
    if(0 <= mapped.fd) close(mapped.fd);
    mapped.data = nullptr; mapped.size = 0; mapped.fd = -1;
}

// Binary search over the lines of a key-sorted file: probe a byte, back up to its line's start, read the key, narrow.
// About 20 probes for 600k lines, each one line's parse.
bool FoldseekDB::FindLine(const Mapped& file, unsigned long long key, const char*& line, const char*& eol)
{
    const char* const begin = file.data;
    const char* const end = file.data + file.size;
    size_t lo = 0, hi = file.size;// the answer's line starts in [lo, hi)
    while(lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        const char* p = begin + mid;
        while(p > begin && *(p - 1) != '\n') --p;// this line's start
        const char* e = p;
        while(e < end && *e != '\n') ++e;
        char* after = nullptr;
        const unsigned long long k = strtoull(p, &after, 10);
        if(after == p) {// an unreadable line: step past it
            lo = (size_t)(e - begin) + 1;
            continue;
        }
        if(k == key) { line = p; eol = e; return true; }
        if(k < key) lo = (size_t)(e - begin) + 1;
        else hi = (size_t)(p - begin);
    }
    return false;
}

bool FoldseekDB::Find(unsigned long long key, FoldseekDBEntry& entry) const
{
    const char *line, *eol, *rest;
    if(!ok_) return false;
    if(!FindLine(lookup_, key, line, eol) || !(rest = Rest(line, eol))) return false;
    const char* tab = rest;
    while(tab < eol && *tab != '\t') ++tab;
    entry.name.assign(rest, tab - rest);
    entry.key = key;
    if(!FindLine(caindex_, key, line, eol) || !(rest = Rest(line, eol)) ||
       !ParseRecord(rest, eol, entry.caoffset, entry.calength)) return false;
    if(!FindLine(index_, key, line, eol) || !(rest = Rest(line, eol)) ||
       !ParseRecord(rest, eol, entry.seqoffset, entry.seqlength)) return false;
    return true;
}

bool FoldseekDB::FindSeq(unsigned long long key, size_t& offset, size_t& length) const
{
    const char *line, *eol, *rest;
    return ok_ && FindLine(index_, key, line, eol) && (rest = Rest(line, eol)) && ParseRecord(rest, eol, offset, length);
}

bool FoldseekDB::FindSs(unsigned long long key, size_t& offset, size_t& length) const
{
    const char *line, *eol, *rest;
    return ok_ && ssindex_.data && FindLine(ssindex_, key, line, eol) && (rest = Rest(line, eol)) &&
        ParseRecord(rest, eol, offset, length);
}

std::shared_ptr<const std::unordered_map<unsigned long long, FoldseekDBEntry>> FoldseekDB::Table() const
{
    auto table = std::make_shared<std::unordered_map<unsigned long long, FoldseekDBEntry>>();
    std::vector<FoldseekDBEntry> entries;
    All(entries);
    table->reserve(entries.size());
    for(FoldseekDBEntry& entry: entries) {
        const unsigned long long key = entry.key;
        table->emplace(key, std::move(entry));
    }
    return table;
}

double FoldseekDB::MeanSeqLength() const
{
    if(!ok_) return 0.0;
    double total = 0.0; size_t count = 0;
    ForEachLine(index_.data, index_.data + index_.size, [&](unsigned long long, const char* rest, const char* eol) {
        size_t offset, length;
        // a sequence record is the residues, a newline and a terminating zero
        if(ParseRecord(rest, eol, offset, length) && length > 2) { total += (double)(length - 2); ++count; }
    });
    return count? total / (double)count: 0.0;
}

size_t FoldseekDB::MaxSeqLength() const
{
    if(!ok_) return 0;
    size_t longest = 0;
    ForEachLine(index_.data, index_.data + index_.size, [&](unsigned long long, const char* rest, const char* eol) {
        size_t offset, length;
        // a sequence record is the residues, a newline and a terminating zero
        if(ParseRecord(rest, eol, offset, length) && length > 2 && longest < length - 2) longest = length - 2;
    });
    return longest;
}

std::string FoldseekDB::NameOf(unsigned long long key) const
{
    const char *line, *eol, *rest;
    if(!ok_ || !FindLine(lookup_, key, line, eol) || !(rest = Rest(line, eol))) return std::string();
    const char* tab = rest;
    while(tab < eol && *tab != '\t') ++tab;
    return std::string(rest, tab - rest);
}

void FoldseekDB::All(std::vector<FoldseekDBEntry>& entries) const
{
    entries.clear();
    if(!ok_) return;
    std::unordered_map<unsigned long long, size_t> position;
    position.reserve(lookup_.size / 24);
    ForEachLine(lookup_.data, lookup_.data + lookup_.size, [&](unsigned long long key, const char* rest, const char* eol) {
        const char* tab = rest;
        while(tab < eol && *tab != '\t') ++tab;
        if(tab == rest) return;
        position.emplace(key, entries.size());
        entries.push_back(FoldseekDBEntry{std::string(rest, tab - rest), key});
    });
    ForEachLine(caindex_.data, caindex_.data + caindex_.size, [&](unsigned long long key, const char* rest, const char* eol) {
        auto it = position.find(key);
        if(it != position.end()) ParseRecord(rest, eol, entries[it->second].caoffset, entries[it->second].calength);
    });
    ForEachLine(index_.data, index_.data + index_.size, [&](unsigned long long key, const char* rest, const char* eol) {
        auto it = position.find(key);
        if(it != position.end()) ParseRecord(rest, eol, entries[it->second].seqoffset, entries[it->second].seqlength);
    });
}

bool ReadFoldseekDBIndex(
    const std::string& prefix,
    const std::unordered_set<std::string>* only,
    std::vector<FoldseekDBEntry>& entries)
{
    std::shared_ptr<const FoldseekDB> db = FoldseekDB::Open(prefix);
    if(!db->Ok()) return false;
    std::vector<FoldseekDBEntry> all;
    db->All(all);
    if(!only) { entries.swap(all); return true; }
    entries.clear();
    entries.reserve(only->size());
    for(FoldseekDBEntry& entry: all)
        if(only->count(entry.name)) entries.push_back(std::move(entry));
    return true;
}


QueryView::QueryView(const std::string& prefix, const std::vector<unsigned long long>& keys): prefix_(prefix)
{
    std::shared_ptr<const FoldseekDB> db = FoldseekDB::Open(prefix);
    if(!db->Ok()) { reason_ = "unreadable Foldseek database " + prefix; return; }
    hasss_ = db->HasSs();
    entries_.resize(keys.size());
    for(size_t i = 0; i < keys.size(); i++) {
        QueryEntry& entry = entries_[i];
        if(!db->Find(keys[i], entry) || (hasss_ && !db->FindSs(keys[i], entry.ssoffset, entry.sslength))) {
            reason_ = "query " + std::to_string(keys[i]) + " has no record in " + prefix;
            entries_.clear();
            return;
        }
        if(!hasss_) entry.sslength = entry.seqlength;
    }
    Position();
}

std::shared_ptr<const QueryView> QueryView::BySize(const std::string& prefix)
{
    std::shared_ptr<QueryView> view(new QueryView(prefix));
    std::shared_ptr<const FoldseekDB> db = FoldseekDB::Open(prefix);
    if(!db->Ok()) { view->reason_ = "unreadable Foldseek database " + prefix; return view; }
    std::vector<FoldseekDBEntry> entries;
    db->All(entries);
    view->hasss_ = db->HasSs();
    view->entries_.reserve(entries.size());
    for(FoldseekDBEntry& entry: entries) {
        QueryEntry query;
        static_cast<FoldseekDBEntry&>(query) = std::move(entry);
        if(!db->FindSeq(query.key, query.seqoffset, query.seqlength)) continue;
        if(view->hasss_) db->FindSs(query.key, query.ssoffset, query.sslength);
        else query.sslength = query.seqlength;
        view->entries_.push_back(std::move(query));
    }
    std::stable_sort(view->entries_.begin(), view->entries_.end(), [](const QueryEntry& a, const QueryEntry& b) {
            return a.seqlength != b.seqlength? a.seqlength < b.seqlength: a.name < b.name; });
    view->Position();
    return view;
}

void QueryView::Position()
{
    position_.reserve(entries_.size());
    for(size_t i = 0; i < entries_.size(); i++) position_.emplace(entries_[i].key, i);
}

const QueryEntry* QueryView::Find(unsigned long long key) const
{
    auto it = position_.find(key);
    return it == position_.end()? nullptr: &entries_[it->second];
}

size_t QueryView::MaxSeqLength() const
{
    size_t longest = 0;
    // a sequence record is the residues, a newline and a terminating zero
    for(const QueryEntry& entry: entries_)
        if(entry.seqlength > 2 && longest < entry.seqlength - 2) longest = entry.seqlength - 2;
    return longest;
}


std::shared_ptr<const FoldseekClusters> FoldseekClusters::Open(const std::string& prefix)
{
    auto clusters = std::make_shared<FoldseekClusters>();
    clusters->ok_ = FoldseekDB::Map(prefix + "_clu", clusters->data_) &&
                    FoldseekDB::Map(prefix + "_clu.index", clusters->index_);
    return clusters;
}

FoldseekClusters::~FoldseekClusters()
{
    FoldseekDB::Unmap(data_); FoldseekDB::Unmap(index_);
}

bool FoldseekClusters::Members(unsigned long long key, std::vector<unsigned int>& into) const
{
    const char *line, *eol, *rest;
    size_t offset, length;
    if(!ok_) return false;
    if(!FoldseekDB::FindLine(index_, key, line, eol) || !(rest = Rest(line, eol))) return false;
    if(!ParseRecord(rest, eol, offset, length) || offset + length > data_.size) return false;
    const char* p = data_.data + offset;
    const char* const end = p + length;
    while(p < end && *p != '\0') {
        char* after = nullptr;
        const unsigned long long member = strtoull(p, &after, 10);
        if(after == p) break;
        into.push_back((unsigned int)member);
        p = after;
        while(p < end && *p != '\n') ++p;
        if(p < end) ++p;
    }
    return true;
}


EntryList::EntryList(const std::vector<std::string>& databases, bool construct, bool sortbysize)
:   sortbysize_(sortbysize)
{
    // a database is named by its sequence-store prefix, beside it its index, lookup and coordinate store
    if(databases.size() != 1)
        throw MYRUNTIME_ERROR("EntryList: one Foldseek database, " + std::to_string(databases.size()) + " given.");
    prefix_ = databases.front();
    for(const char* file: {".index", ".lookup", "_ca", "_ca.index"})
        if(!file_exists((prefix_ + file).c_str()))
            throw MYRUNTIME_ERROR("EntryList: not a Foldseek database (no " + prefix_ + file + ").");
    if(construct) Construct();
}

EntryList::EntryList(std::shared_ptr<const QueryView> view, std::shared_ptr<const std::unordered_set<std::string>> names)
:   prefix_(view->Database()), sortbysize_(false), view_(view), names_(names)
{
    Construct();
}

void EntryList::Construct()
{
    std::vector<FoldseekDBEntry> entries;
    if(view_) {
        for(const QueryEntry& entry: view_->Entries())
            if(!names_ || names_->count(entry.name)) entries.push_back(entry);
    } else if(keyed_) {
        // by key, each an O(log n) search in the mapped index files
        std::shared_ptr<const FoldseekDB> db = FoldseekDB::Open(prefix_);
        if(!db->Ok()) throw MYRUNTIME_ERROR("EntryList: unreadable Foldseek database: " + prefix_);
        // the searches are independent reads of the mapped files: in parallel (a pairset's list was ~18 ms on one
        // thread while the launcher waited for it)
        const std::vector<std::pair<std::string, unsigned long long>> named(keyed_->begin(), keyed_->end());
        std::vector<FoldseekDBEntry> found(named.size());
        std::vector<char> ok(named.size(), 0);
        #pragma omp parallel for schedule(static)
        for(long long i = 0; i < (long long)named.size(); i++)
            ok[i] = db->Find(named[i].second, found[i]) && found[i].name == named[i].first;
        entries.reserve(named.size());
        for(size_t i = 0; i < named.size(); i++) if(ok[i]) entries.push_back(std::move(found[i]));
        // the lookup's (key) order, as the name path yields: the size sort below is unstable
        std::sort(entries.begin(), entries.end(),
            [](const FoldseekDBEntry& a, const FoldseekDBEntry& b) { return a.key < b.key; });
    } else if(!ReadFoldseekDBIndex(prefix_, names_.get(), entries))
        throw MYRUNTIME_ERROR("EntryList: unreadable Foldseek database: " + prefix_);
    entries_.clear();
    order_.clear();
    for(FoldseekDBEntry& entry: entries) {
        if(entry.calength < 10) continue;
        order_.push_back(entries_.size());
        entries_.push_back(std::move(entry));
    }
    if(entries_.empty() && !view_ && !keyed_ && !names_)
        warning(("No entries read from Foldseek database; Ignored: " + prefix_).c_str());
    if(sortbysize_)
        std::sort(order_.begin(), order_.end(),
            [this](size_t n1, size_t n2) { return entries_[n1].calength > entries_[n2].calength; });
}
