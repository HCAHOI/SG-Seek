// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2023 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#include <thread>
#include "libutil/mybase.h"

#include <cstring>
#include <string>

#include "libmycu/cucom/cucommon.h"
#include "libgenp/gproc/gproc.h"
#include "libgenp/gproc/PairMask.h"
#include "libgenp/gproc/HitCollector.h"
#include "TdFinalizer.h"

// The name a query's rows are ordered by in the hits table (HitsTable::Write): its description's file name without the
// chain and model tags and a short extension, and its serial number in the round that aligned it.
static std::string QueryOrderName(const char* desc, int sernr)
{
    std::string name = my_basename(desc);
    std::string::size_type pos;
    if((pos = name.rfind(" Chn:")) != std::string::npos) name.erase(pos);
    if((pos = name.rfind(" (M:")) != std::string::npos) name.erase(pos);
    if((pos = name.rfind('.')) != std::string::npos && name.size() - pos <= 4) name.erase(pos);
    return name + "__" + std::to_string(sernr);
}

TdFinalizer::TdFinalizer(cudaStream_t& strcopyres, DeviceProperties dprop)
:   tobj_(nullptr), req_(CUBPTHREAD_MSG_UNSET), rsp_(CUBPTHREAD_MSG_UNSET), strcopyres_(strcopyres), dprop_(dprop)
{
    tobj_ = new std::thread([this]() { Execute(); });
}

// the termination after every pairset handed over (Notify waits for the previous message to be taken)
TdFinalizer::~TdFinalizer()
{
    if(tobj_) {
        Notify(cubpthreadmsgTerminate);
        tobj_->join();
        delete tobj_;
    }
}

// Execute: the thread's loop: a pairset's hits on each finalize message, until the termination
void TdFinalizer::Execute()
{
    myruntime_error mre;
    try {
        if(dprop_.DevidValid()) MYCUDACHECK(cudaSetDevice(dprop_.devid_));
        for(;;) {
            std::unique_lock<std::mutex> lck(mx_);
            cv_.wait(lck, [this]{
                return req_ == cubpthreadmsgFinalize || req_ == cubpthreadmsgTerminate || req_ == CUBPTHREAD_MSG_ERROR;});
            const int req = req_;
            req_ = CUBPTHREAD_MSG_UNSET;
            if(req == cubpthreadmsgFinalize) {

                if(dprop_.DevidValid()) {
                    if(ready_) MYCUDACHECK(cudaEventSynchronize(ready_));
                    else MYCUDACHECK(cudaStreamSynchronize(strcopyres_));
                    MYCUDACHECKLAST;
                }
                FinalizeQueries();
                HITS.Finalise();
            }
            rsp_ = CUBPTHREAD_MSG_UNSET;
            lck.unlock();
            cv_.notify_all();
            if(req != cubpthreadmsgFinalize) break;
        }
    } catch(myexception const& ex) {
        mre = ex;
    } catch(std::exception const& ex) {
        mre = MYRUNTIME_ERROR(ex.what());
    } catch(...) {
        mre = MYRUNTIME_ERROR("Unknown exception caught.");
    }
    if(mre.isset()) {
        error(mre.pretty_format().c_str());
        {   std::lock_guard<std::mutex> lck(mx_);
            rsp_ = CUBPTHREAD_MSG_ERROR;
        }
        cv_.notify_all();
        HITS.Fail();
    }
}

// FinalizeQueries: each query's hits in the pairset to the hit collector, in reference order: those at the TM-score
// threshold or above whose alignment has a column and whose reference the pairset held whole.
void TdFinalizer::FinalizeQueries()
{
    const bool alignments = h_results_ && HITS.Active() && HITS.Alignments();
    size_t nfields = 0;
    for(int i = 0; i < (int)nqystrs_; i++) nfields += (size_t)(int)passedstats_[nDevGlobVariables * i + dgvNPassedStrs];
    if(alignments && nfields && !packedlen_)
        throw MYRUNTIME_ERROR("TdFinalizer: alignments are read from a packed pairset only.");
    int cumnstrs = 0;
    for(int i = 0; i < (int)nqystrs_; i++) {
        const int nstrs = (int)passedstats_[nDevGlobVariables * i + dgvNPassedStrs];
        const unsigned int nposits = passedstats_[nDevGlobVariables * i + dgvNPosits];
        if(nstrs < 0 || (int)nposits < nstrs)
            throw MYRUNTIME_ERROR("TdFinalizer: invalid number of references or of their positions for query " +
                                  std::to_string(qrysernrbeg_ + i) + ".");
        const std::string query = PairMask::Key(querydesc_[i]);
        if(HITS.Active()) HITS.Named(query, QueryOrderName(querydesc_[i], qrysernrbeg_ + i));
        // packed: the query's references are its own, from cumnstrs on; otherwise every query has the same
        const int first = packedlen_? cumnstrs: 0;
        for(int s = 0; h_results_ && HITS.Active() && s < nstrs; s++) {
            const float* data = (const float*)h_results_ + nTDP2OutputAlnData * (cumnstrs + s);
            const float tmq = data[dp2oadScoreQ], tmr = data[dp2oadScoreR];
            const float tm = PCMAX(tmq, tmr);// --sort=0: the greater TM-score of the two
            const int columns = (int)(unsigned int)data[dp2oadAlnLength];
            // the reference not processed whole for lack of device memory
            if(tm < scorethld_ || columns < 1 || nposits < dist_[first + s] + (unsigned int)len_[first + s])
                continue;
            const int gaps = (int)data[dp2oadNGaps];
            CollectedHit hit{PairMask::Key(bdbCdesc_[first + s]), tmq, tmr, tm, columns - gaps, gaps, len_[first + s]};
            hit.region = data[dp2oadRegion];
            if(alignments) {
                const size_t rowlen = (size_t)nposits + nfields * ((size_t)packedlen_ + 1);
                const char* record = h_results_ + alnsoffset_ + dist_[first + s] + (size_t)(first + s) * (packedlen_ + 1);
                unsigned int begcoords;// written as a uint into the float record
                memcpy(&begcoords, data + dp2oadBegCoords, sizeof(begcoords));
                int matched = 0;
                hit.alignment = AlignmentText(record + rowlen * dp2oaQuery, record + rowlen * dp2oaTarget, columns,
                                              begcoords, &matched);
                if(matched != columns - gaps)
                    throw MYRUNTIME_ERROR("TdFinalizer: query " + query + ", reference " + hit.reference + ": the drawn "
                        "alignment has " + std::to_string(matched) + " aligned pairs, its data " +
                        std::to_string(columns - gaps) + ".");
            }
            HITS.Add(query, std::move(hit));
        }
        cumnstrs += nstrs;
    }
    // the results are read and the pairset's buffers free
    if(nqystrs_) {
        if(qrscnt_) qrscnt_->dec();
        if(cnt_) cnt_->dec();
    }
}
