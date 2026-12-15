// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2023 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#include "libutil/mybase.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <string>
#include <mutex>
#include <vector>

#include "libutil/alpha.h"
#include "libgenp/gdats/PM2DVectorFields.h"
#include "libmympbase/mplayout/CuMemoryBase.h"

#include "libmycu/cucom/cucommon.h"
#include "libmycu/cuproc/Devices.h"
#include "cuconstant.cuh"
#include "CuDeviceMemory.cuh"

// constructor
CuDeviceMemory::CuDeviceMemory(
    DeviceProperties dprop,
    size_t deviceallocsize,
    int nbuffers)
:
    CuMemoryBase(deviceallocsize, nbuffers),
    deviceProp_(dprop),
    d_arena_(NULL),
    // one pairset-state table per device buffer
    buffer0_(AcquirePairsetBuffers((unsigned int)nbuffers))
{
    MYMSG("CuDeviceMemory::CuDeviceMemory", 4);
    Initialize();
}

// destructor
CuDeviceMemory::~CuDeviceMemory()
{
    MYMSG("CuDeviceMemory::~CuDeviceMemory", 4);
    // the arena here: the base's destructor calls DeallocateArena once this object is gone, which is the base's (empty)
    // one; a process of one call never noticed, a session's next call found the device full
    FreeDevicePtr(d_arena_);
    if(h_pairsetfields_) { MYCUDACHECKPASS(cudaFreeHost(h_pairsetfields_)); h_pairsetfields_ = nullptr; }
    ReleasePairsetBuffers(buffer0_, (unsigned int)GetNBuffers());
}


// device addresses of vectors representing structure data and constant data:

__constant__ DevPairset dc_pairset_[kPairsetBuffers];

namespace {
std::mutex pairsetbuffersmx;
std::vector<bool> pairsetbuffersused(kPairsetBuffers, false);
thread_local unsigned int currentpairset = ~0u;
}

unsigned int AcquirePairsetBuffers(unsigned int n)
{
    std::lock_guard<std::mutex> lck(pairsetbuffersmx);
    for(unsigned int first = 0; first + n <= kPairsetBuffers; first++) {
        unsigned int k = 0;
        while(k < n && !pairsetbuffersused[first + k]) k++;
        if(k < n) {first += k; continue;}
        for(k = 0; k < n; k++) pairsetbuffersused[first + k] = true;
        return first;
    }
    throw MYRUNTIME_ERROR("AcquirePairsetBuffers: more launchers than pairset-state tables (" +
        std::to_string(kPairsetBuffers) + ").");
}

void ReleasePairsetBuffers(unsigned int first, unsigned int n)
{
    std::lock_guard<std::mutex> lck(pairsetbuffersmx);
    for(unsigned int k = 0; k < n && first + k < kPairsetBuffers; k++) pairsetbuffersused[first + k] = false;
}

void SetPairset(unsigned int buffer, size_t offset, const void* src, size_t size, cudaStream_t stream)
{
    MYCUDACHECK(cudaMemcpyToSymbolAsync(dc_pairset_, src, size, buffer * sizeof(DevPairset) + offset,
        cudaMemcpyHostToDevice, stream));
}

void SetCurrentPairset(PairsetId pairset) {currentpairset = pairset.s;}

PairsetId CurrentPairset()
{
    if(kPairsetBuffers <= currentpairset)
        throw MYRUNTIME_ERROR("CurrentPairset: a kernel launched from a thread that runs no launcher.");
    return PairsetId{currentpairset};
}

// AllocateArena: allocate device memory
inline
void CuDeviceMemory::AllocateArena()
{
    MYMSG("CuDeviceMemory::AllocateArena", 6);

    MYCUDACHECK(cudaSetDevice(deviceProp_.devid_));
    MYCUDACHECKLAST;

    // the device's free memory around the arena: what the coarse alignment holds beside it
    size_t freebefore = 0, freeafter = 0, total = 0;
    cudaMemGetInfo(&freebefore, &total);
    cudaError_t allocated = cudaMalloc((void**)&d_arena_, GetAllocSize());
    if(allocated == cudaErrorMemoryAllocation) {
        // The overlapping coarse/bypass calls use stream-ordered allocations.
        cudaGetLastError();
        cudaMemPool_t pool;
        unsigned long long reserved = 0, used = 0;
        MYCUDACHECK(cudaDeviceGetDefaultMemPool(&pool, deviceProp_.devid_));
        MYCUDACHECK(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &reserved));
        MYCUDACHECK(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &used));
        fprintf(stderr, "ARENA_RETRY bytes=%zu free_before=%zu pool_reserved=%llu pool_used=%llu\n",
                GetAllocSize(), freebefore, reserved, used);
        fflush(stderr);
        MYCUDACHECK(cudaDeviceSynchronize());
        MYCUDACHECK(cudaMemPoolTrimTo(pool, 0));
        MYCUDACHECK(cudaMemGetInfo(&freebefore, &total));
        fprintf(stderr, "ARENA_RETRY free_after_trim=%zu\n", freebefore);
        fflush(stderr);
        allocated = cudaMalloc((void**)&d_arena_, GetAllocSize());
    }
    MYCUDACHECK(allocated);
    MYCUDACHECKLAST;
    cudaMemGetInfo(&freeafter, &total);
    fprintf(stderr, "DEVMEM heap %zu MB: free %zu MB before, %zu MB after\n",
        GetAllocSize() >> 20, freebefore >> 20, freeafter >> 20);
    fflush(stderr);
}

// FreeDevicePtr: free device pointer
inline
void CuDeviceMemory::FreeDevicePtr( char*& d_ptr )
{
    MYMSG("CuDeviceMemory::FreeDevicePtr", 6);
    if( d_ptr ) {
        MYCUDACHECK(cudaFree(d_ptr));
        d_ptr = NULL;
        MYCUDACHECKLAST;
    }
}

// CopyCPMDataToDevice
template <size_t NFIELDS>
void CuDeviceMemory::CopyCPMDataToDevice(
    char** bdbCpmbeg,
    char** bdbCpmend,
    char* dev_pckdpm,
    const size_t szmaxsize,
    const size_t cmbegndx,
    const char* sinfo,
    cudaStream_t stream,
    unsigned int pairsetbuffer)
{
    MYMSG("CuDeviceMemory::CopyCPMDataToDevice", 4);
    static const std::string preamb = "CuDeviceMemory::CopyCPMDataToDevice: ";
    const size_t cszalnment = GetMemAlignment();
    myruntime_error mre;

    if( bdbCpmbeg == NULL || bdbCpmend == NULL )
        throw MYRUNTIME_ERROR(preamb + "Null data structures.");

    char msgbuf[BUF_MAX];
    size_t i, szfldna, szfld, sztot = 0UL;
    // device pointers to the fields of structure data packed to one buffer
    char* d_pckdpmdatflds[NFIELDS];
    // the caller's stream, or one of this call's own (non-blocking: independent of the coarse alignment's thread, which
    // copies on the legacy stream) synchronized before returning
    const bool ownstream = (stream == nullptr);
    cudaStream_t copystream = stream;
    if(ownstream)
        MYCUDACHECK(cudaStreamCreateWithFlags(&copystream, cudaStreamNonBlocking));

    try {
        for(i = 0; i < NFIELDS; i++ ) {
            if(bdbCpmbeg[i] == NULL || bdbCpmend[i] == NULL ||
               bdbCpmend[i] <= bdbCpmbeg[i]) {
                sprintf( msgbuf, "Invalid pointers to data field %zu: %p - %p",
                        i, bdbCpmbeg[i], bdbCpmend[i]);
                throw MYRUNTIME_ERROR(preamb + msgbuf);
            }

            szfldna = (size_t)(bdbCpmend[i] - bdbCpmbeg[i]);
            szfld = ALIGN_UP(szfldna, cszalnment);

            // NOTE: increment before sztot gets updated
            d_pckdpmdatflds[i] = dev_pckdpm + sztot;

            sztot += szfld;

            if(szmaxsize < sztot) {
                sprintf(msgbuf,
                        "%sInsufficient allocated device memory: "
                        "%zuB requested vs %zuB allowed.",
                        preamb.c_str(), sztot, szmaxsize);
                throw MYRUNTIME_ERROR(preamb + msgbuf);
            }

            // NOTE: secondary structure not calculated in host: no copy;
            if(i != pmv2Dss)
                MYCUDACHECK(cudaMemcpyAsync(d_pckdpmdatflds[i], bdbCpmbeg[i], szfldna,
                            cudaMemcpyHostToDevice, copystream));
            MYCUDACHECKLAST;
        }

        // save device addresses to the pairset-state tables: the one given, or buffer 0's.
        if(pairsetbuffer != ~0u) {
            // one pinned table a pairset-state buffer: a buffer's next upload comes only after its pairset has run
            if(!h_pairsetfields_)
                MYCUDACHECK(cudaHostAlloc((void**)&h_pairsetfields_,
                    (size_t)kPairsetBuffers * sztot_pm2dvfields * sizeof(char*), cudaHostAllocDefault));
            if(kPairsetBuffers <= pairsetbuffer) throw MYRUNTIME_ERROR(preamb + "Invalid pairset-state buffer.");
            char** hfields = h_pairsetfields_ + (size_t)pairsetbuffer * sztot_pm2dvfields + cmbegndx;
            memcpy(hfields, d_pckdpmdatflds, NFIELDS * sizeof(char*));
            SetPairset(pairsetbuffer, offsetof(DevPairset, fields) + cmbegndx * sizeof(char*),
                hfields, NFIELDS * sizeof(char*), copystream);
        }
        else
            SetPairset(GetPairsetBuffer(), offsetof(DevPairset, fields) + cmbegndx * sizeof(char*),
                d_pckdpmdatflds, NFIELDS * sizeof(char*), copystream);
        MYCUDACHECKLAST;

        MYMSGBEGl(3)
            sprintf(msgbuf, "%sPortion of %s transferred:  "
                "total data size= %zu", preamb.c_str(), sinfo, sztot);
            MYMSG(msgbuf, 3);
        MYMSGENDl

    } catch( myexception const& ex ) {
        mre = ex;
    }

    if(!ownstream) {
        if( mre.isset())
            throw mre;
        return;
    }
    const cudaError_t copyerror = cudaStreamSynchronize(copystream);
    MYCUDACHECKPASS(cudaStreamDestroy(copystream));
    if( mre.isset())
        throw mre;
    MYCUDACHECK(copyerror);
}

// TransferQueryPMDataToDevice: transfer a portion of query db structure data to device
void CuDeviceMemory::TransferQueryPMDataToDevice(
    char** querypmbeg, char** querypmend, cudaStream_t stream, unsigned int pairsetbuffer, int buffer)
{
    MYMSG("CuDeviceMemory::TransferQueryPMDataToDevice", 4);
    static const std::string preamb = "CuDeviceMemory::TransferQueryPMDataToDevice: ";

    if( sz_arenasections_[ddsEndOfQrsPortion] <= sz_arenasections_[ddsBegOfQrsPortion])
        throw MYRUNTIME_ERROR(preamb + "Unallocated memory for queries.");

    // beginning of relative data, in the given buffer's copy of the section
    char* d_qrsportiondata = d_arena_ + GetArenaSectionOffset(ddsBegOfQrsPortion, buffer);

    // maxsize for data
    size_t szmaxallowed =
        sz_arenasections_[ddsEndOfQrsPortion] - sz_arenasections_[ddsBegOfQrsPortion];

    CopyCPMDataToDevice<pmv2DTotFlds>(
        querypmbeg, querypmend,
        d_qrsportiondata,
        szmaxallowed,
        ndx_qrs_dc_pm2dvfields_,
        "query structures", stream, pairsetbuffer);
}

// TransferCPMDataToDevice: transfer a portion of target db structure data to device
void CuDeviceMemory::TransferCPMDataToDevice(
    char** bdbCpmbeg,
    char** bdbCpmend,
    cudaStream_t stream, unsigned int pairsetbuffer, int buffer)
{
    MYMSG("CuDeviceMemory::TransferCPMDataToDevice", 4);
    static const std::string preamb = "CuDeviceMemory::TransferCPMDataToDevice: ";

    if( sz_arenasections_[ddsEndOfDbsPortion] <= sz_arenasections_[ddsBegOfDbsPortion])
        throw MYRUNTIME_ERROR(preamb + "Unallocated memory for target db data.");

    // beginning of relative data, in the given buffer's copy of the section
    char* d_dbsportiondata = d_arena_ + GetArenaSectionOffset(ddsBegOfDbsPortion, buffer);

    // maxsize for data
    size_t szmaxallowed =
        sz_arenasections_[ddsEndOfDbsPortion] - sz_arenasections_[ddsBegOfDbsPortion];

    CopyCPMDataToDevice<pmv2DTotFlds>(
        bdbCpmbeg, bdbCpmend,
        d_dbsportiondata,
        szmaxallowed,
        ndx_dbs_dc_pm2dvfields_,
        "Db structures", stream, pairsetbuffer);
}
