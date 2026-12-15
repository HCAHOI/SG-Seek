// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2026 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#include "libutil/mybase.h"

#include <stdio.h>
#include <assert.h>

#include <string>
#include <vector>
#include <numeric>
#include <algorithm>
#include <functional>

#include <fstream>


#include "libutil/CLOptions.h"
#include "libgenp/gproc/gproc.h"
#include "PMBatchStrData.h"

// template helpers: assignemnt of the block of structure-specific field using temporary buffer
template <typename T, int field>
void PMBatchStrData::sort_helper_ssfields_assign(size_t nstts)
{
    const size_t szT = TPM2DVectorFieldSize::szvfs_[field];

    for(size_t n = 0; n < nstts; n++) {
        int ndx = tmpndxs_[n];
        ((T*)(tmpbdbCdata_.get()))[n] = ((T*)(bdbCpmbeg_[field]))[ndx];
    }

    if((size_t)(bdbCpmend_[field]-bdbCpmbeg_[field]) != nstts * szT)
        throw MYRUNTIME_ERROR2(
        "sort_helper_ssfields_assign: Invalid size of copied data.",
        CRITICAL);

    // copy the whole block of data from temporary buffer to the original location:
    memcpy(bdbCpmbeg_[field], tmpbdbCdata_.get(), nstts * szT);
}

// specific instantiation for field pps2DDist
template<>
void PMBatchStrData::sort_helper_ssfields_assign<LNTYPE,pps2DDist>(size_t nstts)
{
    const size_t szT = TPM2DVectorFieldSize::szvfs_[pps2DDist];
    LNTYPE dstval = 0;

    for(size_t n = 0; n < nstts; n++) {
        // NOTE: bdbCpmbeg_ assumed to contain updated data
        INTYPE lenatndx = ((INTYPE*)(bdbCpmbeg_[pps2DLen]))[n];
        ((LNTYPE*)(tmpbdbCdata_.get()))[n] = dstval;
        dstval += lenatndx;
    }

    if((size_t)(bdbCpmend_[pps2DDist]-bdbCpmbeg_[pps2DDist]) != nstts * szT)
        throw MYRUNTIME_ERROR2(
        "sort_helper_ssfields_assign: Invalid size of copied data.",
        CRITICAL);

    // copy the whole block of data from temporary buffer to the original location:
    memcpy(bdbCpmbeg_[pps2DDist], tmpbdbCdata_.get(), nstts * szT);
}

// assignemnt of the block of position-specific field using temporary buffer
template <int field>
void PMBatchStrData::sort_helper_psfields_assign(size_t nstts)
{
    const size_t szfld = TPM2DVectorFieldSize::szvfs_[field];
    char* ptmpdat = tmpbdbCdata_.get();

    for(size_t n = 0; n < nstts; n++) {
        int ndx = tmpndxs_[n];
        LNTYPE dstatndx = ((LNTYPE*)(bdbCpmbeg_[pps2DDist]))[ndx];
        INTYPE lenatndx = ((INTYPE*)(bdbCpmbeg_[pps2DLen]))[ndx];
        size_t szdstatndx = dstatndx * szfld;
        size_t szfatndx = lenatndx * szfld;
        memcpy(ptmpdat, bdbCpmbeg_[field] + szdstatndx, szfatndx);
        ptmpdat += szfatndx;
    }

    size_t szcopied = (size_t)(ptmpdat - tmpbdbCdata_.get());

    if((size_t)(bdbCpmend_[field]-bdbCpmbeg_[field]) != szcopied)
        throw MYRUNTIME_ERROR2(
        "sort_helper_psfields_assign: Invalid size of copied data.",
        CRITICAL);

    // copy the whole block of data from temporary buffer to the original location:
    memcpy(bdbCpmbeg_[field], tmpbdbCdata_.get(), szcopied);
}

// Sort: sort data by length in-place; NOTE: used when all portion data has been compiled (after finalization)
void PMBatchStrData::Sort()
{
    if(!tmpbdbCdata_)
        throw MYRUNTIME_ERROR2(
        "Sort: Memory access error.", CRITICAL);

    size_t nstts = GetNoStructsWritten();

    if(nbdbCptrdescs_ < nstts)
        throw MYRUNTIME_ERROR2(
        "Sort: Memory access error.", CRITICAL);

    tmpndxs_.resize(nstts);
    // indices from 0 to #structures
    std::iota(tmpndxs_.begin(), tmpndxs_.end(), 0);

    std::sort(tmpndxs_.begin(), tmpndxs_.end(),
        [this](size_t n1, size_t n2) {
            // sort by length in descending order
            return
                ((INTYPE*)(bdbCpmbeg_[pps2DLen]))[n1] >
                ((INTYPE*)(bdbCpmbeg_[pps2DLen]))[n2];
        });

    // write sorted data in the temporary buffer; NOTE: start with position-specific fields since non-overwritten
    // structure-specific fields are required here:
    sort_helper_psfields_assign<pmv2DCoords>(nstts);
    sort_helper_psfields_assign<pmv2DCoords+1>(nstts);
    sort_helper_psfields_assign<pmv2DCoords+2>(nstts);
    sort_helper_psfields_assign<pmv2D_Ins_Ch_Ord>(nstts);
    sort_helper_psfields_assign<pmv2DResNumber>(nstts);
    sort_helper_psfields_assign<pmv2Drsd>(nstts);
    // NOTE: SS calculated and assigned during the processing sort_helper_psfields_assign<pmv2Dss>(nstts);

    // structure-specific fields in the end:
    sort_helper_ssfields_assign<INTYPE,pps2DLen>(nstts);
    sort_helper_ssfields_assign<INTYPE,pps2DType>(nstts);
    // NOTE: update field pps2DDist after pps2DLen has been updated!
    sort_helper_ssfields_assign<LNTYPE,pps2DDist>(nstts);

    // finally, rearrange pointers to structure descriptions
    char** tmptrdescs = reinterpret_cast<char**>(tmpbdbCdata_.get());

    for(size_t n = 0; n < nstts; n++) {
        int ndx = tmpndxs_[n];
        tmptrdescs[n] = bdbCptrdescs_[ndx];
    }
    // copy pointers back to the original location
    for(size_t n = 0; n < nstts; n++)
        bdbCptrdescs_[n] = tmptrdescs[n];
}


// Local type declarations: local structure-specific field assigner
struct TL_ss_field_assigner {
    char** l_bdbpmbeg_, **l_bdbpmend_;
    TL_ss_field_assigner(char** bdbpmbeg, char** bdbpmend)
    : l_bdbpmbeg_(bdbpmbeg), l_bdbpmend_(bdbpmend) {}
    template<typename T, int field>
    void assign(unsigned int newndx, unsigned int n) {
        if(newndx < n)
            ((T*)(l_bdbpmbeg_[field]))[newndx] = ((T*)(l_bdbpmbeg_[field]))[n];
        l_bdbpmend_[field] = (char*)(((T*)(l_bdbpmbeg_[field])) + newndx + 1);
    }
};

// local position-specific field assigner
struct TL_ps_field_assigner {
    char** l_bdbpmbeg_, **l_bdbpmend_;
    TL_ps_field_assigner(char** bdbpmbeg, char** bdbpmend)
    : l_bdbpmbeg_(bdbpmbeg), l_bdbpmend_(bdbpmend) {}
    template<typename T, int field>
    void assign(unsigned int newaddr, unsigned int address, unsigned int length) {
        if(newaddr < address)
            std::copy(
                ((T*)(l_bdbpmbeg_[field])) + address,
                ((T*)(l_bdbpmbeg_[field])) + address + length,
                ((T*)(l_bdbpmbeg_[field])) + newaddr);
        l_bdbpmend_[field] = (char*)(((T*)(l_bdbpmbeg_[field])) + newaddr + length);
    }
};

// FilterStructs: change/pack structure pointers to include structures indexed in filterdata
void PMBatchStrData::FilterStructs(
    const char** bdbdesc, char** bdbpmbeg, char** bdbpmend,
    const unsigned int* filterdata)
{
    MYMSG("PMBatchStrData::FilterStructs",4);
    static const std::string preamb = "PMBatchStrData::FilterStructs: ";

    const unsigned int ndbstrs = PMBatchStrData::GetNoStructs(bdbpmbeg, bdbpmend);
    TL_ss_field_assigner ss_assigner(bdbpmbeg, bdbpmend);
    TL_ps_field_assigner ps_assigner(bdbpmbeg, bdbpmend);

    // no data when all structures are to be filtered out:
    for(int fld = 0; fld < pmv2DTotFlds; fld++)
        bdbpmend[fld] = bdbpmbeg[fld];

    for(unsigned int n = 0; n < ndbstrs; n++) {
        unsigned int length = PMBatchStrData::GetLengthAt(bdbpmbeg, n);
        unsigned int address = PMBatchStrData::GetAddressAt(bdbpmbeg, n);
        // NOTE: data (indices and addresses) are values calculated by inclusive prefix sum!
        unsigned int newndx = filterdata[ndbstrs * fdNewReferenceIndex + n];
        unsigned int newaddr = filterdata[ndbstrs * fdNewReferenceAddress + n];
        if(newndx == 0) continue;
        // adjust the index appropriately (NOTE: newaddr is already valid):
        newndx--;
        // copy the entire structure to a different location in the same address space; structure-specific fields:
        ss_assigner.assign<INTYPE,pps2DLen>(newndx, n);
        ss_assigner.assign<INTYPE,pps2DType>(newndx, n);
        ((LNTYPE*)(bdbpmbeg[pps2DDist]))[newndx] = newaddr;
        bdbpmend[pps2DDist] = (char*)(((LNTYPE*)(bdbpmbeg[pps2DDist])) + newndx + 1);
        // position-specific fields:
        ps_assigner.assign<FPTYPE,pmv2DCoords>(newaddr, address, length);
        ps_assigner.assign<FPTYPE,pmv2DCoords+1>(newaddr, address, length);
        ps_assigner.assign<FPTYPE,pmv2DCoords+2>(newaddr, address, length);
        ps_assigner.assign<INTYPE,pmv2D_Ins_Ch_Ord>(newaddr, address, length);
        ps_assigner.assign<INTYPE,pmv2DResNumber>(newaddr, address, length);
        ps_assigner.assign<CHTYPE,pmv2Drsd>(newaddr, address, length);
        ps_assigner.assign<CHTYPE,pmv2Dss>(newaddr, address, length);
        // descriptions:
        bdbdesc[newndx] = bdbdesc[n];
    }
    // NOTE: see TODO in the header for ovhd!
}

// Copy: copy essential data from source arrays
void PMBatchStrData::Copy(
    const char** bdbdesc,
    char* const * const bdbpmbeg, char* const * const bdbpmend)
{
    MYMSG("PMBatchStrData::Copy",4);
    static const std::string preamb = "PMBatchStrData::Copy: ";
    const size_t ndbstrs = PMBatchStrData::GetNoStructs(bdbpmbeg, bdbpmend);
    const size_t nposits = PMBatchStrData::GetNoPosits(bdbpmbeg, bdbpmend);
    if(maxnstrs_ < ndbstrs || nbdbCptrdescs_ < ndbstrs)
        throw MYRUNTIME_ERROR2(preamb + "Too many structures.", CRITICAL);
    if(maxdatalen_ < nposits)
        throw MYRUNTIME_ERROR2(preamb + "Too many total positions.", CRITICAL);

    // {{actual copy
    int n = 0;
    for(; n < pps2DStrFlds; n++) {
        // std::copy(bdbpmbeg[n], bdbpmbeg[n] + (bdbpmend[n] - bdbpmbeg[n]), bdbCpmbeg_[n]);
        memcpy(bdbCpmbeg_[n], bdbpmbeg[n], (bdbpmend[n] - bdbpmbeg[n]));
        bdbCpmend_[n] = bdbCpmbeg_[n] + (bdbpmend[n] - bdbpmbeg[n]);
        bdbCpmendovhd_[n] = bdbCpmend_[n];
    }
    for(; n < pmv2DTotFlds; n++) {
        // std::copy(bdbpmbeg[n], bdbpmbeg[n] + (bdbpmend[n] - bdbpmbeg[n]), bdbCpmbeg_[n]);
        memcpy(bdbCpmbeg_[n], bdbpmbeg[n], (bdbpmend[n] - bdbpmbeg[n]));
        bdbCpmend_[n] = bdbCpmbeg_[n] + (bdbpmend[n] - bdbpmbeg[n]);
        bdbCpmendovhd_[n] = bdbCpmend_[n];
    }
    // copy descriptions; assume valid pointers
    char** ptrdescs = bdbCptrdescs_.get();
    for(size_t di = 0; di < ndbstrs; di++) {
        ptrdescs[di] = bdbCdescs_.get() + di * PMBSdatDEFDESCLEN;
        strcpy(ptrdescs[di], bdbdesc[di]);
    }
    // }}
}

// Gather
void PMBatchStrData::Gather(
    const char** bdbdesc, char* const * const bdbpmbeg,
    const unsigned int* index, size_t n)
{
    MYMSG("PMBatchStrData::Gather",4);
    static const std::string preamb = "PMBatchStrData::Gather: ";
    size_t nposits = 0;
    for(size_t i = 0; i < n; i++) nposits += GetLengthAt(bdbpmbeg, index[i]);
    if(maxnstrs_ < n || nbdbCptrdescs_ < n)
        throw MYRUNTIME_ERROR2(preamb + "Too many structures.", CRITICAL);
    if(maxdatalen_ < nposits)
        throw MYRUNTIME_ERROR2(preamb + "Too many total positions.", CRITICAL);
    const size_t* sz = TPM2DVectorFieldSize::szvfs_;
    char** ptrdescs = bdbCptrdescs_.get();
    size_t addr = 0;
    for(size_t i = 0; i < n; i++) {
        const size_t r = index[i];
        const size_t len = GetLengthAt(bdbpmbeg, (int)r);
        const size_t src = GetAddressAt(bdbpmbeg, (int)r);
        int f = 0;
        for(; f < pps2DStrFlds; f++)
            memcpy(bdbCpmbeg_[f] + i * sz[f], bdbpmbeg[f] + r * sz[f], sz[f]);
        ((LNTYPE*)(bdbCpmbeg_[pps2DDist]))[i] = (LNTYPE)addr;
        for(; f < pmv2DTotFlds; f++)
            memcpy(bdbCpmbeg_[f] + addr * sz[f], bdbpmbeg[f] + src * sz[f], len * sz[f]);
        ptrdescs[i] = (char*)bdbdesc[r];
        addr += len;
    }
    for(int f = 0; f < pmv2DTotFlds; f++) {
        bdbCpmend_[f] = bdbCpmbeg_[f] + (f < pps2DStrFlds? n: addr) * sz[f];
        bdbCpmendovhd_[f] = bdbCpmend_[f];
    }
}

// AllocateSpaceForData: allocate space for structure data plus space for the end addresses of structure descriptions
void PMBatchStrData::AllocateSpaceForData()
{
    MYMSG("PMBatchStrData::AllocateSpaceForData",4);
    static const std::string preamb = "PMBatchStrData::AllocateSpaceForData: ";
    // max size of data given max total number of positions (residues)
    size_t szdata = PMBatchStrData::GetPMDataSizeUB(maxdatalen_);
    size_t szovhd = PMBatchStrData::GetPMDataSizeUB(PMBSmaxonestructurelength);

    size_t sizefortmpdata =
        PCMAX(maxdatasize_, szdata) + // allowed size of data
        PMBSdatalignment * pmv2DTotFlds + // for data alignment
        (maxnstrs_+1) * sizeof(size_t);// description end addresses

    size_t requestedsize =
        PCMAX(maxdatasize_, szdata) + // allowed size of data
        szovhd + // extra space for one additional structure
        PMBSdatalignment * pmv2DTotFlds + // for data alignment
        (maxnstrs_+1) * sizeof(size_t);// description end addresses

    if(szbdbCdata_ < requestedsize)
    {
        char strbuf[BUF_MAX];
        sprintf(strbuf, "%sNew allocation for structure data, %zuB",
                preamb.c_str(), requestedsize);
        MYMSG(strbuf, 3);
        szbdbCdata_ = requestedsize;

        bdbCdata_.reset((char*)my_aligned_alloc(PMBSdatalignment, szbdbCdata_));

        // allocate space for tmp data too
        tmpbdbCdata_.reset((char*)std::malloc(sizefortmpdata));

        if(bdbCdata_.get() == NULL || tmpbdbCdata_.get() == NULL)
            throw MYRUNTIME_ERROR2(
            preamb + "Memory allocation failed.", CRITICAL);

        // reserve space for temporary vector of lengths (once)
        tmpndxs_.reserve(maxnstrs_+1);
        // index vectors for clustering
        tmpclustfilendxs_.reserve(maxnstrs_+1);
        tmpcluststrndxs_.reserve(maxnstrs_+1);
    }

    tmpclustfilendxs_.clear();
    tmpcluststrndxs_.clear();

    size_t szdat = 0, szval = 0;
    char* pbdbCdata = bdbCdata_.get();

    // initialize pointers:
    for(int n = 0; n < pmv2DTotFlds; n++)
    {
        bdbCpmbeg_[n] = bdbCpmend_[n] = bdbCpmendovhd_[n] = pbdbCdata;
        szdat = TPM2DVectorFieldSize::szvfs_[n] *
                    (maxdatalen_ + PMBSmaxonestructurelength);
        szval = ALIGN_UP(szdat, PMBSdatalignment);
        pbdbCdata += szval;
// szpm2dvf_[n] = szpm2dvfovhd_[n] = 0;//no data written
    }

    if(bdbCdata_.get() +
       PCMAX(maxdatasize_, szdata) + szovhd +
       PMBSdatalignment * pmv2DTotFlds < pbdbCdata)
        throw MYRUNTIME_ERROR2(
        preamb + "Invalid calculated allocation size.",
        CRITICAL);
}

// AllocateSpaceForDescriptions: allocate space for structure descriptions
bool PMBatchStrData::AllocateSpaceForDescriptions()
{
    assert(PMBSdatDEFDESCLEN > 4);

    // NOTE: +1 for one additional structure left to be included in the next round of batch data:
    size_t requestedsize = (maxnstrs_+1) * PMBSdatDEFDESCLEN;
    if( requestedsize <= szbdbCdescs_ )
        return false;
    char strbuf[BUF_MAX];
    sprintf(strbuf, "PMBatchStrData::AllocateSpaceForDescriptions: "
        "New allocation for descriptions, %zuB", requestedsize);
    MYMSG( strbuf, 3 );
    szbdbCdescs_ = requestedsize;
    bdbCdescs_.reset((char*)std::malloc(szbdbCdescs_));
    if( bdbCdescs_.get() == NULL )
        throw MYRUNTIME_ERROR2(
        "PMBatchStrData::AllocateSpaceForDescriptions: Not enough memory.",
        CRITICAL);
    return true;
}

// AllocateSpaceForDescPtrs: allocate space for pointers to the descriptions of each structure
void PMBatchStrData::AllocateSpaceForDescPtrs()
{
    static const std::string preamb = "PMBatchStrData::AllocateSpaceForDescPtrs: ";
    // NOTE: +1 for one additional structure left to be icluded in the next round of batch data:
    size_t requestedno = maxnstrs_+1;

    if(nbdbCptrdescs_ < requestedno)
    {
        char strbuf[BUF_MAX];
        sprintf(strbuf, "%sNew number of description pointers, %zu",
                preamb.c_str(), requestedno);
        MYMSG( strbuf, 3 );
        nbdbCptrdescs_ = requestedno;
        bdbCptrdescs_.reset(new char*[nbdbCptrdescs_+1]);// NOTE +1
        if(bdbCptrdescs_.get() == NULL)
            throw MYRUNTIME_ERROR2(preamb + "Not enough memory.",
            CRITICAL);
    }

    if(bdbCdescs_.get() == NULL)
        throw MYRUNTIME_ERROR2(preamb + "Space for descriptions not allocated.",
        CRITICAL);

    // initialize pointers in advance and once: NOTE: bdbCdescs_ assumed to have been initialized already
    char** ptrdescs = bdbCptrdescs_.get();
    int n = 0;

    for(; n < (int)requestedno; n++)
        ptrdescs[n] = bdbCdescs_.get() + n * PMBSdatDEFDESCLEN;

    ptrdescs[n] = NULL;
}
