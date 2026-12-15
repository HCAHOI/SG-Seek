// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2023 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#ifndef __CuDeviceMemory_h__
#define __CuDeviceMemory_h__

#include "libutil/mybase.h"

#include <stdio.h>
#include <stdlib.h>
#include <string>
#include <memory>

#include "libutil/CLOptions.h"
#include "libmympbase/mplayout/CuMemoryBase.h"
#include "libmycu/cuproc/Devices.h"

// ////////////////////////////////////////////////////////////////////////// CLASS CuDeviceMemory Device memory
// arrangement for structure search and alignment computation
class CuDeviceMemory: public CuMemoryBase
{
public:

    CuDeviceMemory(
        DeviceProperties dprop,
        size_t deviceallocsize,
        int nbuffers = 1);

    virtual ~CuDeviceMemory();

    const DeviceProperties& GetDeviceProp() const { return deviceProp_;}
    // the launcher's host memory (CuBatch::HostMemory), kept with this device memory across a search's rounds, or in
    // the holder a session keeps across its calls (KeepLauncherHost)
    std::shared_ptr<void>& LauncherHost() { return *launcherhost_; }
    void KeepLauncherHost(std::shared_ptr<std::shared_ptr<void>> holder) { if(holder) launcherhost_ = holder; }
    const std::string& GetDeviceName() const { return deviceProp_.name_;}

    virtual char* GetArena() const {return d_arena_;}

    // the pairset-state table (cuconstant.cuh) of the launcher's device buffer `buffer`
    unsigned int GetPairsetBuffer(int buffer = 0) const {return buffer0_ + (unsigned int)buffer;}

    virtual size_t GetMemAlignment() const {
        size_t cszalnment = 256UL;
        cszalnment = PCMAX(cszalnment, deviceProp_.textureAlignment_);
        return cszalnment;
    }


    void TransferQueryPMDataToDevice(char** querypmbeg, char** querypmend,
        cudaStream_t stream = nullptr, unsigned int pairsetbuffer = ~0u, int buffer = 0);
    void TransferCPMDataToDevice(char** bdbCpmbeg, char** bdbCpmend,
        cudaStream_t stream = nullptr, unsigned int pairsetbuffer = ~0u, int buffer = 0);

    // the host-side size of the query and reference portion sections, for a pinned staging copy of a portion
    size_t GetQrsPortionSize() const {return sz_arenasections_[ddsEndOfQrsPortion] - sz_arenasections_[ddsBegOfQrsPortion];}

protected:

    virtual void AllocateArena();
    virtual void DeallocateArena() {FreeDevicePtr(d_arena_);}

    template <size_t NFIELDS>
    void CopyCPMDataToDevice(
        char** bdbCpmbeg,
        char** bdbCpmend,
        char* dev_pckdpm,
        const size_t szmaxsize,
        const size_t cmbegndx,
        const char* sinfo = "",
        cudaStream_t stream = nullptr,
        unsigned int pairsetbuffer = ~0u
    );

    void FreeDevicePtr(char*& d_ptr);

private:
    // {{device data
    DeviceProperties deviceProp_;// the properties of device deviceno_
    char* d_arena_;// global arena containing all data written, generated, and read
    unsigned int buffer0_;// the pairset-state table of area 0, the other areas' following
    // pinned copies of the portion sections' device addresses, one row a pairset-state buffer, for the streamed uploads
    char** h_pairsetfields_ = nullptr;
    // the launcher's host memory (CuBatch::HostMemory)
    std::shared_ptr<std::shared_ptr<void>> launcherhost_ = std::make_shared<std::shared_ptr<void>>();
    // }}
};

// INLINES ...

#endif// __CuDeviceMemory_h__
