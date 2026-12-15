// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2026 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#include "libutil/mybase.h"

#include <fcntl.h>
#include <unistd.h>
#include <string.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include "libutil/mptimer.h"
#include "libutil/hostledger.h"
#include "FoldseekDBRead.h"

// Constructor: the database's two stores open for the reader's life
FoldseekDBRead::FoldseekDBRead(const EntryList& list, int maxstrlen)
:   list_(list), maxstrlen_(maxstrlen),
    current_(0)
{
    HostLedger::Scope opening("rdr-fsdb-open");
    cafd_ = open((list_.Database() + "_ca").c_str(), O_RDONLY);
    seqfd_ = open(list_.Database().c_str(), O_RDONLY);
    if(cafd_ < 0 || seqfd_ < 0)
        throw MYRUNTIME_ERROR("FoldseekDBRead: Failed to open Foldseek database: " + list_.Database());
}

FoldseekDBRead::~FoldseekDBRead()
{
    if(0 <= cafd_) close(cafd_);
    if(0 <= seqfd_) close(seqfd_);
}

// Open: to the first entry this reader visits
void FoldseekDBRead::Open()
{
    current_ = 0;
    if(selecting_) {
        selectedcursor_ = 0;
        current_ = NextIndex();
    }
    SetEntry();
}

// BuildSelection: the positions of the selected references in the order the reader visits them; every position of the
// list is keyed afresh, the list having been refilled for this selection
void FoldseekDBRead::BuildSelection()
{
    HostLedger::Scope selecting("rdr-select");
    selectedpositions_.clear();
    selectedcursor_ = 0;
    selecting_ = (bool)pairmaskreferences_;
    if(!selecting_) return;
    keytoposition_.clear();
    keytoposition_.reserve(Order().size());
    for(size_t pos = 0; pos < Order().size(); pos++)
        keytoposition_.emplace(list_.Entries()[Order()[pos]].name, pos);
    selectedpositions_.reserve(pairmaskreferences_->size());
    for(const std::string& key: *pairmaskreferences_) {
        auto it = keytoposition_.find(key);
        if(it == keytoposition_.end()) continue;
        selectedpositions_.push_back(it->second);
    }
    std::sort(selectedpositions_.begin(), selectedpositions_.end());
}

// ReadData: read structures until the data buffers are full (false) or no entry is left
bool FoldseekDBRead::ReadData(PMBatchStrData& bsd)
{
    bool readon = true;// continue reading
    while(!EndOfData() && readon) {
        if(eof_) {
            current_ = NextIndex();
            SetEntry();
        }
        // the mask is keyed by the entry's name
        if(pairmaskreferences_ && !pairmaskreferences_->count(Entry().name)) {
            eof_ = true;
            continue;
        }
        readon = ReadEntry(bsd);
    }
    return readon? EndOfData(): false;
}

// ReadEntry
bool FoldseekDBRead::ReadEntry(PMBatchStrData& bsd)
{
    static const std::string preamb = "FoldseekDBRead::ReadEntry: ";
    const FoldseekDBEntry& entry = Entry();
    const std::string& name = entry.name;
    // the entry is consumed whole whatever happens below
    eof_ = true;

    MyMpTimer<> timer;
    timer.Start();
    const size_t seqlen = entry.seqlength, calen = entry.calength;
    seqbuf_.resize(seqlen + 1);
    cabuf_.resize(calen + 1);
    if(pread(seqfd_, seqbuf_.data(), seqlen, entry.seqoffset) != (ssize_t)seqlen ||
       pread(cafd_, cabuf_.data(), calen, entry.caoffset) != (ssize_t)calen)
        throw MYRUNTIME_ERROR(preamb + "Read failed: " + name);

    size_t L = seqlen;
    while(L && (seqbuf_[L-1] == 0 || seqbuf_[L-1] == '\n')) L--;
    if(L < 1) {
        warning(("No residues in database entry; Ignored: " + name).c_str());
        return true;
    }

    // coordinates, stored as x[L] y[L] z[L]
    const FPTYPE* xyz;
    if(3 * L * sizeof(float) <= calen)
        xyz = reinterpret_cast<const FPTYPE*>(cabuf_.data());
    else {
        // Foldseek's Coordinate16: per axis an int32 start (thousandths) and L-1 int16 differences
        if(3 * (sizeof(int32_t) + (L - 1) * sizeof(int16_t)) > calen)
            throw MYRUNTIME_ERROR(preamb + "Coordinate record too short: " + name);
        coords_.resize(3 * L);
        const char* data = cabuf_.data();
        for(size_t axis = 0; axis < 3; axis++) {
            int32_t start, sum = 0; int16_t diff;
            memcpy(&start, data, sizeof(int32_t)); data += sizeof(int32_t);
            coords_[axis * L] = (FPTYPE)start / 1000.0f;
            for(size_t i = 1; i < L; i++) {
                memcpy(&diff, data, sizeof(int16_t)); data += sizeof(int16_t);
                sum += diff;
                coords_[axis * L + i] = (FPTYPE)(start + sum) / 1000.0f;
            }
        }
        xyz = coords_.data();
    }

    timer.Stop();
    HostLedger::Add("rdr-fsdb-io", timer.GetElapsedTime());
    HostLedger::Scope packing("rdr-fsdb-pack");
    int moltype = 0;
    FPTYPE coords[pmv2DNoElems];
    for(size_t i = 0; i < L; i++) {
        coords[0] = xyz[i]; coords[1] = xyz[L + i]; coords[2] = xyz[2 * L + i];
        const int restype = -1;// protein
        moltype += restype;
        if(!bsd.AddOneResidue(maxstrlen_, (CHTYPE)seqbuf_[i], (INTYPE)(i + 1), restype,
                              ' ', 'A', 1, coords)) {
            warning(("Structure too big and ignored; File: " + name).c_str());
            return true;
        }
    }

    PMBatchStrData::TPMBSDFinRetCode rc = bsd.FinalizeCrntStructure(
        current_, 0,
        moltype, moltype, name, std::string("A"), std::string(),
        true/* chain */, true/* model */);
    if(rc == PMBatchStrData::pmbsdfLimits || rc == PMBatchStrData::pmbsdfWritten)
        return rc == PMBatchStrData::pmbsdfWritten;
    if(rc == PMBatchStrData::pmbsdfShort)
        warning(("Chain too short and ignored; File: " + name).c_str());
    else if(rc == PMBatchStrData::pmbsdfAbandoned)
        warning(("Structure too big and ignored; File: " + name).c_str());
    return true;
}
