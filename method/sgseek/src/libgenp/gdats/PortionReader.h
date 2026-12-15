// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2026 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#ifndef __PortionReader_h__
#define __PortionReader_h__

#include <memory>
#include <vector>

#include "tsafety/TSCounterVar.h"
#include "PMBatchStrData.h"
#include "FoldseekDBRead.h"

// PortionReader: a database's entries read portion by portion into a ring of buffers, on the caller's thread: the
// dispatcher reads the next portion while the launcher runs the current one.
class PortionReader
{
public:
    // list, the entries in their order (a masked reference list is refilled in place between selections); maxstrlen,
    // the longest structure read (-1: unlimited); nbuffers, the ring; nagents, the agents a portion goes to
    PortionReader(const EntryList& list, int maxstrlen, int nbuffers, int nagents)
    :   db_(list, maxstrlen), buffers_(nbuffers), nagents_(nagents)
    {   db_.Open();
    }

    void SetPortionSize(size_t datasize, size_t datalen, size_t nstrs) {
        datasize_ = datasize; datalen_ = datalen; nstrs_ = nstrs;
    }

    // the next query pairset's references: reading starts over on them
    void Select(std::shared_ptr<const PairMask::References> references) {
        db_.SetPairMaskReferences(references);
        db_.Open();
        restart_ = true; endofdata_ = false; done_ = false;
    }

    // the next portion; false when there is none. After a (re)start a portion is read as long as the read before it
    // left entries, and the structure a portion could not take begins the next one
    bool Next(char**& descs, char**& pmbeg, char**& pmend, TSCounterVar*& cnt);

private:
    bool Read(PMBatchStrData& data, const PMBatchStrData* prev);

    FoldseekDBRead db_;
    std::vector<PMBatchStrData> buffers_;
    const int nagents_;
    size_t datasize_ = 0, datalen_ = 0, nstrs_ = 0;
    int current_ = -1;// the buffer last read into
    bool restart_ = true;// the next read is the first of a selection
    bool endofdata_ = false;// the last read left no entry
    bool done_ = false;// no portion until the next selection
};

#endif// __PortionReader_h__
