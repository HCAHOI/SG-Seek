// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2023 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#ifndef __TdFinalizer_h__
#define __TdFinalizer_h__

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <cuda_runtime_api.h>
#include "libgenp/gdats/PM2DVectorFields.h"
#include "libgenp/gproc/gproc.h"
#include "libgenp/gproc/HitCollector.h"
#include "libmycu/cuproc/Devices.h"
#include "tsafety/TSCounterVar.h"

#define CUBPTHREAD_MSG_UNSET -1
#define CUBPTHREAD_MSG_ERROR -2

// _________________________________________________________________________ Class TdFinalizer The finalizer
class TdFinalizer
{
public:
    enum TCUBPThreadMsg {
        cubpthreadmsgFinalize,
        cubpthreadmsgTerminate
    };

    TdFinalizer(cudaStream_t& strcopyres, DeviceProperties dprop);
    ~TdFinalizer();

    // held while a pairset's results are read: the launcher's single results buffer is not overwritten under it
    std::mutex& GetPrivateMutex() {return mx_;}

    // a message after the previous one has been taken, so the termination follows every pairset handed over
    void Notify(int msg) {
        {   std::unique_lock<std::mutex> lck(mx_);
            cv_.wait(lck, [this]{
                return req_ == CUBPTHREAD_MSG_UNSET || req_ == CUBPTHREAD_MSG_ERROR || rsp_ == CUBPTHREAD_MSG_ERROR;});
            if(req_ != CUBPTHREAD_MSG_ERROR) req_ = msg;
        }
        cv_.notify_all();
    }
    // read without the mutex, which the thread holds while it reads a pairset: the launcher checks it once a pairset
    // and must not wait behind the reading for one int; it is written under the mutex
    int GetResponse() const {return rsp_.load(std::memory_order_acquire);}

    // the pairset's results
    void SetCuBPBDbdata(
        float scorethld, int qrysernrbeg, size_t nqystrs,
        const char** querydesc, const char** bdbCdesc, char** bdbCpmbeg,
        TSCounterVar* qrscnt, TSCounterVar* cnt, const unsigned int* passedstats,
        const char* h_results, unsigned int packedlen, size_t alnsoffset, cudaEvent_t ready = nullptr)
    {
        std::unique_lock<std::mutex> lck(mx_);
        cv_.wait(lck, [this]{
            return req_ == CUBPTHREAD_MSG_UNSET || req_ == CUBPTHREAD_MSG_ERROR || rsp_ == CUBPTHREAD_MSG_ERROR;});
        if(req_ == CUBPTHREAD_MSG_ERROR || rsp_ == CUBPTHREAD_MSG_ERROR)
            return;
        scorethld_ = scorethld; qrysernrbeg_ = qrysernrbeg; nqystrs_ = nqystrs;
        querydesc_ = querydesc; bdbCdesc_ = bdbCdesc;
        dist_ = bdbCpmbeg? (const unsigned int*)bdbCpmbeg[pps2DDist]: nullptr;
        len_ = bdbCpmbeg? (const int*)bdbCpmbeg[pps2DLen]: nullptr;
        qrscnt_ = qrscnt; cnt_ = cnt;
        passedstats_.assign(passedstats, passedstats + nqystrs * nDevGlobVariables);
        h_results_ = h_results; packedlen_ = packedlen; alnsoffset_ = alnsoffset; ready_ = ready;
        HITS.Hand();
    }

private:
    void Execute();
    void FinalizeQueries();

    std::thread* tobj_;
    std::condition_variable cv_;
    std::mutex mx_;
    int req_;
    std::atomic<int> rsp_;
    cudaStream_t& strcopyres_;
    DeviceProperties dprop_;
    // the pairset's data (SetCuBPBDbdata)
    float scorethld_ = 0.0f;
    int qrysernrbeg_ = -1;
    size_t nqystrs_ = 0;
    const char** querydesc_ = nullptr;
    const char** bdbCdesc_ = nullptr;
    const unsigned int* dist_ = nullptr;// each reference's first position (pps2DDist)
    const int* len_ = nullptr;// each reference's length (pps2DLen)
    TSCounterVar* qrscnt_ = nullptr;
    TSCounterVar* cnt_ = nullptr;
    std::vector<unsigned int> passedstats_;
    const char* h_results_ = nullptr;
    unsigned int packedlen_ = 0;
    size_t alnsoffset_ = 0;

    cudaEvent_t ready_ = nullptr;
};

#endif// __TdFinalizer_h__
