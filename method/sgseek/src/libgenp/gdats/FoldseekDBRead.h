// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2026 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#ifndef __FoldseekDBRead_h__
#define __FoldseekDBRead_h__

#include <string>
#include <vector>
#include <memory>
#include <unordered_map>

#include "libutil/mybase.h"
#include "FoldseekDBIndex.h"
#include "PMBatchStrData.h"
#include "libgenp/gproc/PairMask.h"

// _________________________________________________________________________ Class FoldseekDBRead Reads the structures
// of one Foldseek database into batch data
class FoldseekDBRead
{
public:
    FoldseekDBRead(const EntryList& list, int maxstrlen);
    ~FoldseekDBRead();

    void Open();// to the first entry this reader visits

    // A selection turns the list into the list of its selected positions
    void SetPairMaskReferences(std::shared_ptr<const PairMask::References> references) {
        pairmaskreferences_ = references;
        BuildSelection();
    }

    bool EndOfData() const {
        return Order().size() <= current_ || (NoMoreEntries() && eof_);
    }

    // Read entries until the data buffers are full (false) or none is left (EndOfData()).
    bool ReadData(PMBatchStrData&);

private:
    const std::vector<size_t>& Order() const { return list_.Order(); }
    const FoldseekDBEntry& Entry() const { return list_.Entries()[Order()[current_]]; }

    // The current entry: the position's, consumed once read.
    void SetEntry() { eof_ = Order().size() <= current_; }

    // Whether the current entry is the last one this reader visits.
    bool NoMoreEntries() const {
        return selecting_
            ? selectedpositions_.size() <= selectedcursor_
            : Order().size() <= current_ + 1;
    }

    // The position of the next entry to visit; past the end when there is none.
    size_t NextIndex() {
        if(!selecting_) return current_ + 1;
        return (selectedcursor_ < selectedpositions_.size())
            ? selectedpositions_[selectedcursor_++]
            : Order().size();
    }

    void BuildSelection();

    // One entry into bsd; false when bsd is full and the entry waits for the next portion.
    bool ReadEntry(PMBatchStrData& bsd);

private:
    const EntryList& list_;
    const int maxstrlen_;// maximum structure length (-1, unlimited)

    size_t current_;// current position in the list's order
    bool eof_ = true;// whether the current entry has been read

    std::shared_ptr<const PairMask::References> pairmaskreferences_;
    std::unordered_map<std::string,size_t> keytoposition_;// entry name -> position in the order
    std::vector<size_t> selectedpositions_;// positions this reader visits under the selection, ascending
    size_t selectedcursor_ = 0;// next of selectedpositions_ to visit
    bool selecting_ = false;// whether a selection restricts the positions visited

    int cafd_ = -1, seqfd_ = -1;// the coordinate store and the sequence store
    std::vector<char> seqbuf_, cabuf_;
    std::vector<FPTYPE> coords_;
};

#endif// __FoldseekDBRead_h__
