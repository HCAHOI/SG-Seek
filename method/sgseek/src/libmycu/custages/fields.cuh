// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2026 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#ifndef __fields_cuh__
#define __fields_cuh__

#include "libutil/alpha.h"
#include "libgenp/gdats/PM2DVectorFields.h"
#include "libmycu/culayout/cuconstant.cuh"

// template parameter values: query and reference structures

// GetDbStrField: get a field value of a given reference (db) structure;
template<typename T, int field>
__device__ __forceinline__
T GetDbStrField(const PairsetId pairset, int dbstrndx)
{
    return ((T*)(dc_pairset_[pairset.s].fields[ndx_dbs_dc_pm2dvfields_+field]))[dbstrndx];
}


// GetQueryStrField: get a field value of a given query structure;
template<typename T, int field>
__device__ __forceinline__
T GetQueryStrField(const PairsetId pairset, int qrystrndx)
{
    return ((T*)(dc_pairset_[pairset.s].fields[ndx_qrs_dc_pm2dvfields_+field]))[qrystrndx];
}


// GetDbStrLength: get the length of the given reference (db) structure;
__device__ __forceinline__
INTYPE GetDbStrLength(const PairsetId pairset, int dbstrndx)
{
    return ((INTYPE*)(dc_pairset_[pairset.s].fields[ndx_dbs_dc_pm2dvfields_+pps2DLen]))[dbstrndx];
}

// GetDbStrDst: get the distance (address) of the given reference structure;
__device__ __forceinline__
LNTYPE GetDbStrDst(const PairsetId pairset, int dbstrndx)
{
    return ((LNTYPE*)(dc_pairset_[pairset.s].fields[ndx_dbs_dc_pm2dvfields_+pps2DDist]))[dbstrndx];
}

// GetQueryLength: get the length of the given query structure;
__device__ __forceinline__
INTYPE GetQueryLength(const PairsetId pairset, int qrystrndx)
{
    return ((INTYPE*)(dc_pairset_[pairset.s].fields[ndx_qrs_dc_pm2dvfields_+pps2DLen]))[qrystrndx];
}

// GetQueryDst: get the distance (address) of the given query structure;
__device__ __forceinline__
LNTYPE GetQueryDst(const PairsetId pairset, int qrystrndx)
{
    return ((LNTYPE*)(dc_pairset_[pairset.s].fields[ndx_qrs_dc_pm2dvfields_+pps2DDist]))[qrystrndx];
}

// PQ: the query whose data cell (qryndx, dbstrndx) reads: the portion is one row of pairs, so the query of reference
// field dbstrndx; buffers stay indexed by qryndx (the row)
__device__ __forceinline__
int PQ(const PairsetId pairset, int /* qryndx */, int dbstrndx)
{
    return (int)dc_pairset_[pairset.s].packedqry[dbstrndx];
}

// BtckRow: the first backtrack-matrix row of a cell: every field's rows start at 0 (its columns are its own), so the
// matrix needs rows for the longest query only (CuMemoryBase::QueryRows)
__device__ __forceinline__
gtoff_t BtckRow(const PairsetId /* pairset */, unsigned int /* qrydst */)
{
    return (gtoff_t)0;
}


// GetDbStrLenDst: get the length and distance from the beginning of data of the given reference (db) structure; NOTE:
// pps2DLen and pps2DDist assumed to be adjacent: see PM2DVectorFields.h!
__device__ __forceinline__
void GetDbStrLenDst(const PairsetId pairset, int dbstrndx, int* __restrict__ cache)
{
    cache[threadIdx.x] =
        ((INTYPE*)(dc_pairset_[pairset.s].fields[
            ndx_dbs_dc_pm2dvfields_+pps2DLen+threadIdx.x]))[dbstrndx];
}

// GetQueryLenDst: get the length and distance for the given query structure; the same notes hold;
__device__ __forceinline__
void GetQueryLenDst(const PairsetId pairset, int qrystrndx, int* __restrict__ cache)
{
    cache[threadIdx.x] =
        ((INTYPE*)(dc_pairset_[pairset.s].fields[
            ndx_qrs_dc_pm2dvfields_+pps2DLen+threadIdx.x]))[qrystrndx];
}

// GetDbStrSS: get the secondary structure assignment at the given reference structure position;
__device__ __forceinline__
CHTYPE GetDbStrRsd(const PairsetId pairset, int pos)
{
    return ((CHTYPE*)(dc_pairset_[pairset.s].fields[ndx_dbs_dc_pm2dvfields_ + pmv2Drsd]))[pos];
}

// GetQuerySS: get the secondary structure assignment at the given query structure position;
__device__ __forceinline__
CHTYPE GetQueryRsd(const PairsetId pairset, int pos)
{
    return ((CHTYPE*)(dc_pairset_[pairset.s].fields[ndx_qrs_dc_pm2dvfields_ + pmv2Drsd]))[pos];
}

// GetDbStrSS: get the secondary structure assignment at the given reference structure position;
__device__ __forceinline__
CHTYPE GetDbStrSS(const PairsetId pairset, int pos)
{
    return ((CHTYPE*)(dc_pairset_[pairset.s].fields[ndx_dbs_dc_pm2dvfields_ + pmv2Dss]))[pos];
}

// GetQuerySS: get the secondary structure assignment at the given query structure position;
__device__ __forceinline__
CHTYPE GetQuerySS(const PairsetId pairset, int pos)
{
    return ((CHTYPE*)(dc_pairset_[pairset.s].fields[ndx_qrs_dc_pm2dvfields_ + pmv2Dss]))[pos];
}

// GetDbStrCoord: get coordinate at the given position of reference structure;
template<int CRD>
__device__ __forceinline__
FPTYPE GetDbStrCoord(const PairsetId pairset, int pos)
{
    return ((FPTYPE*)(dc_pairset_[pairset.s].fields[
        ndx_dbs_dc_pm2dvfields_ + pmv2DCoords + CRD]))[pos];
}
__device__ __forceinline__
FPTYPE GetDbStrCoord(const PairsetId pairset, int crd, int pos)
{
    return ((FPTYPE*)(dc_pairset_[pairset.s].fields[
        ndx_dbs_dc_pm2dvfields_ + pmv2DCoords + crd]))[pos];
}

// GetQueryCoord: get coordinate at the given position of a query;
template<int CRD>
__device__ __forceinline__
FPTYPE GetQueryCoord(const PairsetId pairset, int pos)
{
    return ((FPTYPE*)(dc_pairset_[pairset.s].fields[
        ndx_qrs_dc_pm2dvfields_ + pmv2DCoords + CRD]))[pos];
}
__device__ __forceinline__
FPTYPE GetQueryCoord(const PairsetId pairset, int crd, int pos)
{
    return ((FPTYPE*)(dc_pairset_[pairset.s].fields[
        ndx_qrs_dc_pm2dvfields_ + pmv2DCoords + crd]))[pos];
}

__device__ __forceinline__
FPTYPE GetQryRfnCoord(const PairsetId pairset, int fldsection, int crd, int pos)
{
    return ((FPTYPE*)(dc_pairset_[pairset.s].fields[fldsection + pmv2DCoords + crd]))[pos];
}

// SetDbStrSecStr: set secondary structure assignment code at the given reference (db) structure position;
__device__ __forceinline__
void SetDbStrSecStr(const PairsetId pairset, int pos, char ss)
{
    ((CHTYPE*)(dc_pairset_[pairset.s].fields[ndx_dbs_dc_pm2dvfields_ + pmv2Dss]))[pos] = ss;
}

// SetQuerySecStr: set secondary structure assignment code at the given query structure position;
__device__ __forceinline__
void SetQuerySecStr(const PairsetId pairset, int pos, char ss)
{
    ((CHTYPE*)(dc_pairset_[pairset.s].fields[ndx_qrs_dc_pm2dvfields_ + pmv2Dss]))[pos] = ss;
}


#endif// __fields_cuh__
