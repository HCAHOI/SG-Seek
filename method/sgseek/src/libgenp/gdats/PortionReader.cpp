// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2026 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#include "libutil/mybase.h"
#include "libutil/hostledger.h"
#include "PortionReader.h"

// Next: read the next portion into the ring's next buffer
bool PortionReader::Next(char**& descs, char**& pmbeg, char**& pmend, TSCounterVar*& cnt)
{
    if(done_) return false;
    if(!restart_ && endofdata_) {
        done_ = true;
        return false;
    }
    const int prev = current_;
    if((int)buffers_.size() <= ++current_) current_ = 0;
    // the first read of a selection takes no structure over, and its end of data does not stop the next read: a
    // structure it could not take is still to come
    const bool eod = Read(buffers_[current_], (restart_ || prev < 0)? nullptr: &buffers_[prev]);
    if(!restart_) endofdata_ = eod;
    restart_ = false;
    PMBatchStrData& data = buffers_[current_];
    descs = data.bdbCptrdescs_.get();
    pmbeg = data.bdbCpmbeg_;
    pmend = data.bdbCpmend_;
    cnt = &data.cnt_;
    return data.ContainsData();
}

// Read: read a portion into data, beginning with the structure prev could not take; return whether no entry is left
bool PortionReader::Read(PMBatchStrData& data, const PMBatchStrData* prev)
{
    static const std::string preamb = "PortionReader::Read: ";
    // the agents that took this buffer's last portion release it
    if(data.ContainsData()) data.cnt_.wait0();
    if(datasize_ < 1 || datalen_ < 1 || nstrs_ < 1)
        throw MYRUNTIME_ERROR(preamb + "Invalid requested data sizes.");
    {   HostLedger::Scope allocating("rdr-alloc");
        data.AllocateSpace(datasize_, datalen_, nstrs_);
    }
    if(prev) {
        PMBatchStrData::TPMBSDFinRetCode rcode = prev->CopyOvhdTo(data);
        if(rcode != PMBatchStrData::pmbsdfEmpty && rcode != PMBatchStrData::pmbsdfWritten)
            warning((std::string("Structure unexpectedly ignored: ") + prev->GetOvhdStrDescription()).c_str());
    }
    bool eod;
    {   HostLedger::Scope reading("rdr-readdata");
        eod = db_.ReadData(data);
    }
    {   HostLedger::Scope sorting("rdr-sort");
        data.Sort();
    }
    if(data.ContainsData()) data.cnt_.set(nagents_);
    return eod;
}
