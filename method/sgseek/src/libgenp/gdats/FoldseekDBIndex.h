/* A Foldseek database's entry table: name, coordinate record and * sequence record, from its .lookup, _ca.index
 * and .index files. * */
#ifndef __FoldseekDBIndex_h__
#define __FoldseekDBIndex_h__

#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

constexpr unsigned long long FOLDSEEK_NOKEY = ~0ULL;// an entry that is not a database entry

struct FoldseekDBEntry {
    std::string name;
    unsigned long long key = FOLDSEEK_NOKEY;
    size_t caoffset = 0, calength = 0;    // the record in <prefix>_ca
    size_t seqoffset = 0, seqlength = 0;  // the record in <prefix>
};

// The three files mapped, not parsed: each is lines "key<TAB>..." in ascending key order, so an entry is found by
// binary search over the lines, O(log n) probes and no table, whatever the database's size.
class FoldseekDB {
public:
    static std::shared_ptr<const FoldseekDB> Open(const std::string& prefix);
    ~FoldseekDB();

    bool Ok() const { return ok_; }
    // The entry of a key, or false when the database has no such key.
    bool Find(unsigned long long key, FoldseekDBEntry& entry) const;
    // The name of a key, or the empty string.
    std::string NameOf(unsigned long long key) const;
    // The sequence record of a key alone (one file searched), or false.
    bool FindSeq(unsigned long long key, size_t& offset, size_t& length) const;
    // Every entry, in the lookup's order: the exhaustive path's list.
    void All(std::vector<FoldseekDBEntry>& entries) const;
    // The mean residue count of the database's entries (its sequence index), 0 when unknown.
    double MeanSeqLength() const;
    // The largest residue count among the entries (its sequence index), 0 when unknown.
    size_t MaxSeqLength() const;
    // The 3Di record of a key (<prefix>_ss.index, when the database has one), or false.
    bool FindSs(unsigned long long key, size_t& offset, size_t& length) const;
    // Whether the database has 3Di records (<prefix>_ss.index); one written without them has none.
    bool HasSs() const { return ssindex_.data != nullptr; }
    // Every entry by key: one pass over each file, made once and kept for a session's calls on the database.
    std::shared_ptr<const std::unordered_map<unsigned long long, FoldseekDBEntry>> Table() const;

private:
    friend class FoldseekClusters;
    struct Mapped { const char* data = nullptr; size_t size = 0; int fd = -1; };
    static bool Map(const std::string& path, Mapped& into);
    static void Unmap(Mapped& mapped);
    // The line of a key: its start and end, or false.
    static bool FindLine(const Mapped& file, unsigned long long key, const char*& line, const char*& eol);
    Mapped lookup_, index_, caindex_, ssindex_;
    bool ok_ = false;
};

// A query of a call: its entry and its 3Di record in <prefix>_ss. A database without 3Di gives each query its sequence
// record's length there (the residues, a newline and a null, as a 3Di record's) and no offset.
struct QueryEntry: FoldseekDBEntry { size_t ssoffset = 0, sslength = 0; };

// The queries of a call: entries of one Foldseek database for some of its keys, in a given order.
class QueryView {
public:
    // The entries of keys, in that order; Ok() is false when a key lacks a record (Reason() names it).
    QueryView(const std::string& prefix, const std::vector<unsigned long long>& keys);
    // Every entry of the database that has a sequence record, by sequence record size, then name.
    static std::shared_ptr<const QueryView> BySize(const std::string& prefix);
    bool Ok() const { return reason_.empty(); }
    const std::string& Reason() const { return reason_; }
    const std::string& Database() const { return prefix_; }
    // Whether the database has 3Di records (FoldseekDB::HasSs)
    bool HasSs() const { return hasss_; }
    const std::vector<QueryEntry>& Entries() const { return entries_; }
    // The entry of a key, or null.
    const QueryEntry* Find(unsigned long long key) const;
    // The largest residue count among the entries.
    size_t MaxSeqLength() const;

private:
    explicit QueryView(const std::string& prefix): prefix_(prefix) {}
    void Position();
    std::string prefix_, reason_;
    bool hasss_ = true;
    std::vector<QueryEntry> entries_;
    std::unordered_map<unsigned long long, size_t> position_;
};

// The clusters of a database in Foldseek's cluster-search layout
class FoldseekClusters {
public:
    static std::shared_ptr<const FoldseekClusters> Open(const std::string& prefix);
    ~FoldseekClusters();
    bool Ok() const { return ok_; }
    // The members of a representative's cluster appended to `into`; false when the key has no cluster (then nothing is
    // appended).
    bool Members(unsigned long long key, std::vector<unsigned int>& into) const;

private:
    FoldseekDB::Mapped data_, index_;
    bool ok_ = false;
};

// Entries by name: the whole table when `only` is null, else the entries of those names.
bool ReadFoldseekDBIndex(
    const std::string& prefix,
    const std::unordered_set<std::string>* only,
    std::vector<FoldseekDBEntry>& entries);

// The entries of one Foldseek database, named by its sequence-store prefix, in the order a reader visits them (Order(),
// positions into Entries())
class EntryList {
public:
    EntryList(const std::vector<std::string>& databases, bool construct, bool sortbysize = false);
    // A call's queries: the view's entries in its order, only those named when names are given.
    EntryList(std::shared_ptr<const QueryView> view, std::shared_ptr<const std::unordered_set<std::string>> names);
    // Before Construct: only these names; or these names, each found by its key, O(log n), nothing the size of the
    // database read (a masked reference list, one per query pairset).
    void RestrictTo(std::shared_ptr<const std::unordered_set<std::string>> names) { names_ = names; keyed_.reset(); }
    void RestrictTo(std::shared_ptr<const std::unordered_map<std::string, unsigned long long>> keyed) { keyed_ = keyed; names_.reset(); }
    // The list afresh, in place: a reader holds it by reference.
    void Construct();
    const std::string& Database() const { return prefix_; }
    const std::vector<FoldseekDBEntry>& Entries() const { return entries_; }
    const std::vector<size_t>& Order() const { return order_; }

private:
    std::string prefix_;
    const bool sortbysize_;
    std::shared_ptr<const QueryView> view_;
    std::shared_ptr<const std::unordered_set<std::string>> names_;
    std::shared_ptr<const std::unordered_map<std::string, unsigned long long>> keyed_;
    std::vector<FoldseekDBEntry> entries_;
    std::vector<size_t> order_;
};

#endif// __FoldseekDBIndex_h__
