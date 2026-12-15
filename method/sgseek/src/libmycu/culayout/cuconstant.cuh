// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2023 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#ifndef __cuconstant_h__
#define __cuconstant_h__

#include <cstddef>
#include <cuda_runtime_api.h>
#include "libutil/macros.h"
#include "libutil/alpha.h"
#include "libgenp/gdats/PM2DVectorFields.h"
#include "libgenp/gproc/gproc.h"

// constant memory addresses for device code enum for indexing structure data sections of addresses in constant memory
// (corresponds to the total number of fields too):
enum {
    ndx_qrs_dc_pm2dvfields_ = 0,
    ndx_dbs_dc_pm2dvfields_ = ndx_qrs_dc_pm2dvfields_ + pmv2DTotFlds,
    ndx_qrs_dc_pm2dvndxfds_ = ndx_dbs_dc_pm2dvfields_ + pmv2DTotFlds,
    ndx_dbs_dc_pm2dvndxfds_ = ndx_qrs_dc_pm2dvndxfds_ + pmv2DTotIndexFlds,
    sztot_pm2dvfields = ndx_dbs_dc_pm2dvndxfds_ + pmv2DTotIndexFlds
};


// The state of the pairset a launcher has in flight, one table per launcher (its buffer), so that launchers in one
// process run their pairsets at once
struct DevPairset {
    // device addresses of vectors representing query AND database structure data
    char* fields[sztot_pm2dvfields];
    // packed pair dispatch
    const unsigned int* packedqry;
    unsigned int packedalnqlen;
};

struct PairsetId { unsigned int s; };

// A buffer (glossary)
struct Buffer {
    cudaStream_t streamproc;
    unsigned int maxnsteps, minfraglen;
    unsigned int nqystrs, ndbCstrs, nqyposs, ndbCposs;
    unsigned int qystr1len, dbstr1len, qystrnlen, dbstrnlen, dbxpad;
    float *scores, *tmpdpdiagbuffers, *tmpdpbotbuffer, *tmpdpalnpossbuffer;
    unsigned int* maxscoordsbuf;
    char* btckdata;
    float *wrkmem, *wrkmemccd, *wrkmemtmalt, *wrkmemtm, *wrkmemtmibest, *wrkmemaux, *wrkmem2;
    float *alndatamem, *tfmmem;
    char* alnsmem;
    unsigned int* globvarsbuf;
    // wrkmemaux's layout: field f of step s of query row q, for reference 0
    __host__ __device__ unsigned int AuxIndex(unsigned int q, unsigned int s, unsigned int f) const {
        return ((q * maxnsteps + s) * nTAuxWorkingMemoryVars + f) * ndbCstrs;
    }
};

// as many tables as half of the device's 64 KB of constant memory holds
constexpr unsigned int kPairsetBuffers = 32768u / sizeof(DevPairset);

#ifdef __CUDACC__
extern __constant__ DevPairset dc_pairset_[kPairsetBuffers];
#endif

// buffers for n launchers, consecutive; released when their device memory goes
unsigned int AcquirePairsetBuffers(unsigned int n);
void ReleasePairsetBuffers(unsigned int first, unsigned int n);

// member at offset (offsetof(DevPairset, ...)) of buffer's table, written in stream order
void SetPairset(unsigned int buffer, size_t offset, const void* src, size_t size, cudaStream_t stream);

// the buffer of the launcher running on this host thread, which kernel launches pass (CTPAIRSET); set by the launcher
// before it launches anything, and a launch without it throws
void SetCurrentPairset(PairsetId pairset);
PairsetId CurrentPairset();
#define CTPAIRSET (CurrentPairset())


#endif// __cuconstant_h__
