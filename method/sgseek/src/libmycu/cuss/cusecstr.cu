// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2026 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#include "libutil/cnsts.h"
#include "libutil/macros.h"
#include "libutil/CLOptions.h"
#include "libgenp/gproc/gproc.h"
#include "libgenp/gdats/PM2DVectorFields.h"

#include "libmycu/cucom/cucommon.h"
#include "libmycu/cucom/warpscan.cuh"
#include "libmycu/cuproc/cuprocconf.h"
#include "libmycu/culayout/cuconstant.cuh"

#include "libmycu/custages/stagecnsts.cuh"
#include "libmycu/cuss/ssk.cuh"
#include "cusecstr.cuh"

// calc_secstr
void cusecstr::calc_secstr(
    cudaStream_t streamproc,
    uint nqystrs, uint ndbCstrs,
    uint /* nqyposs */, uint /* ndbCposs */,
    uint qystr1len, uint dbstr1len,
    uint /* qystrnlen */, uint /* dbstrnlen */,
    uint /* dbxpad */,
    float* __restrict__ /* tmpdpdiagbuffers */)
{
    // execution configurations for secondary structure calculation
    dim3 nthrds_qryssk(CUSS_CALCSTR_XDIM,1,1);
    dim3 nblcks_qryssk(
        (qystr1len + CUSS_CALCSTR_XDIM - 1)/CUSS_CALCSTR_XDIM,
        nqystrs,1);

    // configuration for references
    dim3 nthrds_rfnssk(CUSS_CALCSTR_XDIM,1,1);
    dim3 nblcks_rfnssk(
        (dbstr1len + CUSS_CALCSTR_XDIM - 1)/CUSS_CALCSTR_XDIM,
        ndbCstrs,1);

    CalcSecStrs<SSK_STRUCTS_QRIES>
        <<<nblcks_qryssk,nthrds_qryssk,0,streamproc>>>(CTPAIRSET);
    MYCUDACHECKLAST;

    CalcSecStrs<SSK_STRUCTS_REFNS>
        <<<nblcks_rfnssk,nthrds_rfnssk,0,streamproc>>>(CTPAIRSET);
    MYCUDACHECKLAST;
}
