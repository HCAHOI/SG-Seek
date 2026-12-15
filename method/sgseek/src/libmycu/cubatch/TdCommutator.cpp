// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2023 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#include <thread>
#include "libutil/mybase.h"
#include "libutil/hostledger.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <memory>
#include <mutex>
#include <condition_variable>
#include <thread>

#include "tsafety/TSCounterVar.h"
#include "libgenp/gdats/PM2DVectorFields.h"
#include "libgenp/gdats/PMBatchStrData.h"
#include "libmycu/cuproc/Devices.h"
#include "libmycu/culayout/cuconstant.cuh"
#include "libmycu/culayout/CuDeviceMemory.cuh"
#include "libmycu/cubatch/CuBatch.cuh"
#include "TdCommutator.h"

// _________________________________________________________________________ Class TdCommutator Constructor
TdCommutator::TdCommutator(
    size_t ringsize,
    int tid, CuDeviceMemory* dmem,
    size_t portiondatasize, size_t portiondatalen, size_t portionnstrs)
:
    ringsize_(ringsize),
    mytid_(tid),
    tobj_(NULL),
    req_msg_(THREAD_MSG_UNSET),
    msg_addressee_(THREAD_MSG_ADDRESSEE_NONE),
    rsp_msg_(THREAD_MSG_UNSET),

    dmem_(dmem),
    portiondatasize_(portiondatasize),
    portiondatalen_(portiondatalen),
    portionnstrs_(portionnstrs),
    // query-specific arguments:
    nqrsposs_(0UL),
    mstr_set_nqrsposs_(0UL),
    mstr_set_scorethld_(0.0f),
    // data arguments:
    mstr_set_lastportion_(false),
    mstr_set_portionno_(-1),
    mstr_set_qrysernrbeg_(-1),
    mstr_set_newsetqrs_(false),
    mstr_set_querydesc_(NULL),
    mstr_set_bdbCdesc_(NULL),
    mstr_set_qrscnt_(NULL),
    mstr_set_cnt_(NULL),
    scorethld_(0.0f),
    lastportion_(false),
    portionno_(-1),
    qrysernrbeg_(-1),
    newsetqrs_(false),
    querydesc_(NULL),
    bdbCdesc_(NULL),
    qrscnt_(NULL),
    cnt_(NULL)
{
    MYMSG("TdCommutator::TdCommutator", 3);

    if(dmem_ == NULL)
        throw MYRUNTIME_ERROR(
        "TdCommutator::TdCommutator: Null device memory object.");

    memset( mstr_set_querypmbeg_, 0, pmv2DTotFlds * sizeof(void*));
    memset( mstr_set_querypmend_, 0, pmv2DTotFlds * sizeof(void*));
    memset( mstr_set_bdbCpmbeg_, 0, pmv2DTotFlds * sizeof(void*));
    memset( mstr_set_bdbCpmend_, 0, pmv2DTotFlds * sizeof(void*));
    memset( querypmbeg_, 0, pmv2DTotFlds * sizeof(void*));
    memset( querypmend_, 0, pmv2DTotFlds * sizeof(void*));
    memset( bdbCpmbeg_, 0, pmv2DTotFlds * sizeof(void*));
    memset( bdbCpmend_, 0, pmv2DTotFlds * sizeof(void*));

    tobj_ = new std::thread([this]() { Execute((void*)NULL); });
}

// Destructor
TdCommutator::~TdCommutator()
{
    MYMSG("TdCommutator::~TdCommutator", 3);
    if(tobj_) {
        tobj_->join();
        delete tobj_;
        tobj_ = NULL;
    }
}

// Execute: thread's starting point and execution process
void TdCommutator::Execute( void* )
{
    MYMSG( "TdCommutator::Execute", 3 );
    myruntime_error mre;
    char msgbuf[BUF_MAX];

    // The whole of this thread's life, so the groups inside it can be checked against a measured total rather than
    // against an estimate of when the thread was created.
    HostLedger::Scope wrklife("wrk-lifetime");

    try {
        // the kernels this thread launches read its pairset-state table
        SetCurrentPairset(PairsetId{dmem_->GetPairsetBuffer()});
        CuBatch cbpc(
            ringsize_,
            dmem_,
            portiondatasize_, portiondatalen_, portionnstrs_
        );

        while(1) {
            // The device idle, seen from the thread that feeds it.
            std::unique_lock<std::mutex> lck_msg(mx_rsp_msg_, std::defer_lock);
            {   HostLedger::Scope wrkidle("wrk-idle");
            lck_msg.lock();
            cv_rsp_msg_.wait(lck_msg,
                [this]{
                    return msg_addressee_ == mytid_
                            &&
                        ((0 <= req_msg_ && req_msg_ <= tthreadmsgTerminate) ||
                        req_msg_ == THREAD_MSG_ERROR);
                }
            );
            }

            MYMSGBEGl(3)
                sprintf(msgbuf, "TdCommutator::Execute: Msg %d Adr %d",
                        req_msg_, msg_addressee_);
                MYMSG(msgbuf, 3);
            MYMSGENDl

            // thread owns the lock after the wait; read message req_msg_
            int reqmsg = req_msg_;

            // unset the message to avoid live cycle when starting over the loop
            req_msg_ = THREAD_MSG_UNSET;
            msg_addressee_ = THREAD_MSG_ADDRESSEE_NONE;

            // set response msg to error in advance if an exception throws
            rsp_msg_ = THREAD_MSG_ERROR;
            int rspmsg = rsp_msg_;

            // GetResponse takes the finalizer's mx_dataccess_, the same mutex the finalizer holds while it formats a
            // portion's results, and this call sits exactly where the trace puts the stalls
            {   HostLedger::Scope finchk("wrk-fin-check");
                cbpc.CheckFinalizer();
            }

            // immediately read the master-set data
            switch(reqmsg) {
                case tthreadmsgGetDataPortionSize:
                        // master has set the query length and the score threshold;
                        GetArgsOnMsgGetDataPortionSize(cbpc);
                        break;
                case tthreadmsgProcessNewData:
                        // master has written data addresses
                        CopyDataOnMsgProcessNewData(cbpc);
                        break;
                case tthreadmsgProbe: break;
                case tthreadmsgTerminate: break;
                default: break;
            };

            switch(reqmsg) {
                case tthreadmsgGetDataPortionSize:
                        // master has set the query length and the score threshold;
                        CalculateMaxDbDataPortionSize(cbpc);
                        rspmsg = ttrespmsgPortionSizeReady;
                        break;
                case tthreadmsgProcessNewData:
                        // master has written data addresses
                        ProcessPairset(cbpc);
                        // master does not wait for a response nor requires data to read; unset response code
                        rspmsg = THREAD_MSG_UNSET;// ttrespmsgInProgress;
                        break;
                case tthreadmsgProbe:
// cbpc.WaitForIdleChilds();
                        rspmsg = ttrespmsgProbed;
                        break;
                case tthreadmsgTerminate:
                        rspmsg = ttrespmsgTerminating;
                        break;
                default:
                        rspmsg = THREAD_MSG_UNSET;
                        break;
            };

            MYMSGBEGl(3)
                sprintf(msgbuf, "TdCommutator::Execute: Msg %d Rsp %d",reqmsg, rspmsg);
                MYMSG(msgbuf, 3);
            MYMSGENDl

            // save response code
            rsp_msg_ = rspmsg;

            // send a message back to the master: unlock the mutex to avoid to pairset the awaiting master and notify it
            lck_msg.unlock();
            cv_rsp_msg_.notify_one();

            if(reqmsg < 0 || reqmsg == tthreadmsgTerminate)
                // terminate execution
                break;
        }

    } catch( myruntime_error const& ex ) {
        mre = ex;
    } catch( myexception const& ex ) {
        mre = ex;
    } catch(std::exception const& ex) {
        mre = MYRUNTIME_ERROR(ex.what());
    } catch( ... ) {
        mre = MYRUNTIME_ERROR("Unknown exception caught.");
    }

    if(mre.isset()) {
        error(mre.pretty_format().c_str());
        {// notify the master
            std::lock_guard<std::mutex> lck_msg(mx_rsp_msg_);
            rsp_msg_ = THREAD_MSG_ERROR;
        }
        cv_rsp_msg_.notify_one();
        ResetMasterData();
        return;
    }
}

// CalculateMaxDbDataPortionSize: calculate maximum database data portion size given query length previously set by the
// master thread
void TdCommutator::CalculateMaxDbDataPortionSize(CuBatch& /* cbpc */)
{
    throw MYRUNTIME_ERROR(
    "TdCommutator::CalculateMaxDbDataPortionSize: Should not be called!");
    // safely write member variables as long as the master waiting for them is blocked
// size_t portiondatasize = cbpc.CalcMaxDbDataPortionSize( nqyposs_ )
}

// ProcessPairset: batch processing of a pairset of the matrix formed by the total number of queries and reference
// structures
void TdCommutator::ProcessPairset(CuBatch& cbpc)
{
    // the queries and the reference fields are uploaded by the pairset loop itself, per portion into the portion's
    // device buffer (CuBatch::ProcessPairset)
    char msgbuf[BUF_MAX];
    int nqueries = PMBatchStrData::GetNoStructs(querypmbeg_, querypmend_);
    int qrysernrend = qrysernrbeg_ + nqueries - 1;

    if(nqueries < 1) {
        // sprintf(msgbuf, "Invalid number of queries to be processed: %d", nqueries); warning(msgbuf); NOTE: queries
        // can be empty: decrease the counters
        if(qrscnt_) qrscnt_->dec();
        if(cnt_) cnt_->dec();
        return;
    }

    MYMSGBEGl(3)
        sprintf(msgbuf, "Processing QUERY nos. %d - %d", qrysernrbeg_, qrysernrend);
        MYMSG(msgbuf,3);
    MYMSGENDl

    // increase # portions being processed only if this is not the last portion! this ensures the processing of all
    // portions
    if(!lastportion_)
        qrscnt_->inc();// each query is referenced as many times as there are portions

    cbpc.ProcessPairset(
        scorethld_,
        qrysernrbeg_,
        querydesc_,
        querypmbeg_[0]? querypmbeg_: NULL, querypmend_[0]? querypmend_: NULL,
        bdbCdesc_,
        bdbCpmbeg_[0]? bdbCpmbeg_: NULL, bdbCpmend_[0]? bdbCpmend_: NULL,
        qrscnt_, cnt_
    );

    MYMSGBEGl(2)
        if(lastportion_) {
            sprintf(msgbuf, "Launcher %d: %d queries processed", mytid_, qrysernrbeg_ + nqueries);
            MYMSG(msgbuf,2);
        }
    MYMSGENDl
}
