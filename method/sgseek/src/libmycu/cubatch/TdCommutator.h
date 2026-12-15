// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2023 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#ifndef __TdCommutator_h__
#define __TdCommutator_h__

#include "libutil/mybase.h"

#include <stdio.h>

#include <memory>
#include <mutex>
#include <condition_variable>
#include <thread>

#include "tsafety/TSCounterVar.h"
#include "libgenp/gdats/PM2DVectorFields.h"
// #include "libgenp/gdats/PMBatchStrData.h"
#include "libmycu/cuproc/Devices.h"
#include "libmycu/culayout/CuDeviceMemory.cuh"
#include "libmycu/cubatch/CuBatch.cuh"

#define THREAD_MSG_UNSET -1
#define THREAD_MSG_ERROR -2
#define THREAD_MSG_ADDRESSEE_NONE -1

// _________________________________________________________________________ Class TdCommutator thread class for
// ensuring data flow to and from a device (GPU)
class TdCommutator
{
public:
    enum TThreadMsg {
        tthreadmsgGetDataPortionSize,
        tthreadmsgProcessNewData,
        tthreadmsgProbe,
        tthreadmsgTerminate
    };
    enum TThreadResponseMsg {
        ttrespmsgPortionSizeReady,
        ttrespmsgInProgress,
        ttrespmsgProbed,
        ttrespmsgTerminating
    };

public:
    TdCommutator(
        size_t ringsize,
        int tid, CuDeviceMemory* dmem,
        size_t portiondatasize, size_t portiondatalen, size_t portionnstrs
    );

    ~TdCommutator();

// std::mutex& GetPrivateMutex() {return mx_rsp_msg_;} std::condition_variable& GetPrivateCV() {return cv_rsp_msg_;}

    // {{NOTE: messaging functions accessed from outside!
    void Notify(int msg, int adr) {
        {// mutex must be unlocked before notifying
            std::lock_guard<std::mutex> lck(mx_rsp_msg_);
            req_msg_ = msg;
            msg_addressee_ = adr;
        }
        cv_rsp_msg_.notify_one();
    }
    int waitForDataAccess() {
        int rsp = GetResponseAsync();
        if(rsp == THREAD_MSG_ERROR)
            return rsp;
        {   std::unique_lock<std::mutex> lck(mx_dataccess_);
            cv_dataccess_.wait(lck, [this]{return GetMstrDataEmpty();});
            // mutex release
        }
        return GetResponseAsync();
    }
    int Wait(int rsp) {
        // wait for the response
        std::unique_lock<std::mutex> lck_msg(mx_rsp_msg_);
        cv_rsp_msg_.wait(lck_msg,
            [this,rsp]{
                return (rsp_msg_ == rsp ||
                        rsp_msg_ == THREAD_MSG_ERROR);
            }
        );
        // lock is back; unset the response
        int rspmsg = rsp_msg_;
        if(rsp_msg_ != THREAD_MSG_ERROR)
            rsp_msg_ = THREAD_MSG_UNSET;
        return rspmsg;
    }
    bool IsIdle(bool* mstr_set_data_empty, bool wait = false) {
        std::unique_lock<std::mutex> lck_busy(mx_rsp_msg_, std::defer_lock);
        if(mstr_set_data_empty)
        {   std::lock_guard<std::mutex> lck(mx_dataccess_);
            *mstr_set_data_empty = GetMstrDataEmpty();
        }
        // NOTE: when recycling the loop, lock may be acquired, although the thread is not idle; data emptiness should
        // be checked jointly!
        bool lck_acquired = true;
        if(wait)
            lck_busy.lock();
        else
            lck_acquired = lck_busy.try_lock();
        return lck_acquired;
        // release of the mutex if locked
    }
    int GetResponseAsync() const {
        // get a response if available
        std::unique_lock<std::mutex> lck_busy(mx_rsp_msg_, std::defer_lock);
        int rsp = THREAD_MSG_UNSET;
        if(lck_busy.try_lock())
            rsp = rsp_msg_;
        return rsp;
    }
    int GetResponse() const {
        std::lock_guard<std::mutex> lck(mx_rsp_msg_);
        return rsp_msg_;
    }
// void ResetResponse() { std::lock_guard<std::mutex> lck(mx_rsp_msg_); if( rsp_msg_!= THREAD_MSG_ERROR ) rsp_msg_ =
// THREAD_MSG_UNSET; }
    // }}


// //{{NOTE: these functions should be called, and member variables accessed, // only under locked mutex mx_rsp_msg_!


    void SetMstrQueryBDbdata(
        int portionno,
        bool lastportion,
        bool newsetqrs,
        int qrysernrbeg,
        float scorethld,
        const char** querydesc, char** querypmbeg, char** querypmend,
        const char** bdbCdesc, char** bdbCpmbeg, char** bdbCpmend,
        TSCounterVar* qrstscnt,
        TSCounterVar* tscnt)
    {
        std::lock_guard<std::mutex> lck(mx_dataccess_);
        mstr_set_portionno_ = portionno;
        mstr_set_lastportion_ = lastportion;
        mstr_set_newsetqrs_ = newsetqrs;
        mstr_set_qrysernrbeg_ = qrysernrbeg;
        mstr_set_scorethld_ = scorethld;

        mstr_set_querydesc_ = querydesc;
        mstr_set_bdbCdesc_ = bdbCdesc;
        mstr_set_qrscnt_ = qrstscnt;
        mstr_set_cnt_ = tscnt;
        if(newsetqrs) {
            if(querypmbeg && querypmend) {
                memcpy(mstr_set_querypmbeg_, querypmbeg, pmv2DTotFlds * sizeof(void*));
                memcpy(mstr_set_querypmend_, querypmend, pmv2DTotFlds * sizeof(void*));
            } else {
                memset(mstr_set_querypmbeg_, 0, pmv2DTotFlds * sizeof(void*));
                memset(mstr_set_querypmend_, 0, pmv2DTotFlds * sizeof(void*));
            }
        }
        if(bdbCpmbeg && bdbCpmend) {
            memcpy(mstr_set_bdbCpmbeg_, bdbCpmbeg, pmv2DTotFlds * sizeof(void*));
            memcpy(mstr_set_bdbCpmend_, bdbCpmend, pmv2DTotFlds * sizeof(void*));
        }
    }


protected:
    void Execute(void* args);


    // GetArgsOnMsgGetDataPortionSize: copy data set by the master on acceptance of the message
    // tthreadmsgGetDataPortionSize
    void GetArgsOnMsgGetDataPortionSize(CuBatch& /* cbpc */)
    {
        // safely read locked data
        std::lock_guard<std::mutex> lck(mx_dataccess_);
        nqrsposs_ = mstr_set_nqrsposs_;
// cbpc.SetQueryLen(nqrsposs_);
        mstr_set_nqrsposs_ = 0;
    }

    void CalculateMaxDbDataPortionSize(CuBatch&);


    // CopyDataOnMsgProcessNewData: copy data set by the master on acceptance of the message tthreadmsgProcessNewData
    void CopyDataOnMsgProcessNewData(CuBatch&)
    {
        // safely read and write addresses written by the master
        {   std::lock_guard<std::mutex> lck(mx_dataccess_);
            portionno_ = mstr_set_portionno_;
            lastportion_ = mstr_set_lastportion_;
            newsetqrs_ = mstr_set_newsetqrs_;
            qrysernrbeg_ = mstr_set_qrysernrbeg_;
            nqrsposs_ = mstr_set_nqrsposs_;
            scorethld_ = mstr_set_scorethld_;

            querydesc_ = mstr_set_querydesc_;
            bdbCdesc_ = mstr_set_bdbCdesc_;
            qrscnt_ = mstr_set_qrscnt_;
            cnt_ = mstr_set_cnt_;
            if(newsetqrs_) {
                memcpy(querypmbeg_, mstr_set_querypmbeg_, pmv2DTotFlds * sizeof(void*));
                memcpy(querypmend_, mstr_set_querypmend_, pmv2DTotFlds * sizeof(void*));
            }
            memcpy(bdbCpmbeg_, mstr_set_bdbCpmbeg_, pmv2DTotFlds * sizeof(void*));
            memcpy(bdbCpmend_, mstr_set_bdbCpmend_, pmv2DTotFlds * sizeof(void*));
        }

        ResetMasterData();
    }

    void ResetMasterData()
    {
        {   std::lock_guard<std::mutex> lck(mx_dataccess_);
            // reset addresses so that master can write the addresses of next data
            mstr_set_portionno_ = -1;
            mstr_set_lastportion_ = false;
            mstr_set_newsetqrs_ = false;
            mstr_set_qrysernrbeg_ = -1;
            mstr_set_nqrsposs_ = 0;
            mstr_set_scorethld_ = 0.0f;
            mstr_set_querydesc_ = NULL;
            mstr_set_bdbCdesc_ = NULL;
            mstr_set_qrscnt_ = NULL;
            mstr_set_cnt_ = NULL;
            memset(mstr_set_querypmbeg_, 0, pmv2DTotFlds * sizeof(void*));
            memset(mstr_set_querypmend_, 0, pmv2DTotFlds * sizeof(void*));
            memset(mstr_set_bdbCpmbeg_, 0, pmv2DTotFlds * sizeof(void*));
            memset(mstr_set_bdbCpmend_, 0, pmv2DTotFlds * sizeof(void*));
        }
        cv_dataccess_.notify_one();
    }

    bool GetMstrDataEmpty() {
        return
            mstr_set_querydesc_ == NULL &&
                mstr_set_querypmbeg_[0] == NULL && mstr_set_querypmend_[0] == NULL &&
            mstr_set_bdbCdesc_ == NULL &&
                mstr_set_bdbCpmbeg_[0] == NULL && mstr_set_bdbCpmend_[0] == NULL;
    }

    void ProcessPairset(CuBatch&);

private:
    // thread section
    size_t ringsize_;// total number of launchers assigned to GPUs
    int mytid_;// private thread id
    std::thread* tobj_;// thread object
private:
    // {{messaging broadcasting attributes:
    int req_msg_;// request message issued for thread
    int msg_addressee_;// message addressee seen by thread
    // response attributes:
    mutable std::mutex mx_rsp_msg_;// mutex for messaging between the thread and the master
    std::condition_variable cv_rsp_msg_;// condition variable for messaging
    mutable std::mutex mx_dataccess_;// mutex for accessing class data
    std::condition_variable cv_dataccess_;// condition variable for checking for null data (ready)
    int rsp_msg_;// private response message to master
    // }} properties of the device the thread's communicating with:
    CuDeviceMemory* dmem_;
    // can be reinitialized on msg tthreadmsgGetDataPortionSize
    size_t portiondatasize_;
    size_t portiondatalen_;
    size_t portionnstrs_;
    // query-specific arguments:
    size_t nqrsposs_;// total length of queries accessed under locked mutex mx_msg_!
    size_t mstr_set_nqrsposs_;// master-set length guarded by mutex mx_msg_!
    float mstr_set_scorethld_;
    // {{data arguments: master-set data/addresses:
    bool mstr_set_lastportion_;
    int mstr_set_portionno_;
    int mstr_set_qrysernrbeg_;
    bool mstr_set_newsetqrs_;// new set of queries
    const char** mstr_set_querydesc_;
    char* mstr_set_querypmbeg_[pmv2DTotFlds];
    char* mstr_set_querypmend_[pmv2DTotFlds];
    const char** mstr_set_bdbCdesc_;
    char* mstr_set_bdbCpmbeg_[pmv2DTotFlds];
    char* mstr_set_bdbCpmend_[pmv2DTotFlds];
    TSCounterVar* mstr_set_qrscnt_;// counter for queries
    TSCounterVar* mstr_set_cnt_;// counter for references
    // adresses saved by the thread
    float scorethld_;// score threshold
    bool lastportion_;
    int portionno_;// data portion serial number
    int qrysernrbeg_;// serial number of the first query in the portion
    bool newsetqrs_;// new set of queries
    const char** querydesc_;
    char* querypmbeg_[pmv2DTotFlds];
    char* querypmend_[pmv2DTotFlds];
    const char** bdbCdesc_;
    char* bdbCpmbeg_[pmv2DTotFlds];
    char* bdbCpmend_[pmv2DTotFlds];
    TSCounterVar* qrscnt_;
    TSCounterVar* cnt_;
    // }}
};

#endif// __TdCommutator_h__
