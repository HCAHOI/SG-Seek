/* Starting superpositions into the pairs' transform memory (starttfm.cuh).* */
#include "libgenp/gproc/gproc.h"
#include "libmycu/cucom/cucommon.h"
#include "starttfm.cuh"

// tfmmem is indexed (qryndx * ndbCstrs + dbstrndx) * nTTranformMatrix, as custages/transform.cu initialises it; a cell
// is qryndx * ndbCstrs + dbstrndx.
__global__ void SetIdentityTransforms(
    const unsigned int ncells,
    float* __restrict__ tfmmem)
{
    const unsigned int cell = blockIdx.x * blockDim.x + threadIdx.x;
    if(ncells <= cell) return;
    float* out = tfmmem + (size_t)cell * nTTranformMatrix;
    #pragma unroll
    for(int i = 0; i < nTTranformMatrix; i++) out[i] = 0.0f;
    out[tfmmRot_0_0] = out[tfmmRot_1_1] = out[tfmmRot_2_2] = 1.0f;
}

__global__ void ScatterStartTransforms(
    const unsigned int nstarts,
    const unsigned int* __restrict__ cells,
    const float* __restrict__ starttfms,
    float* __restrict__ tfmmem)
{
    const unsigned int s = blockIdx.x * blockDim.x + threadIdx.x;
    if(nstarts <= s) return;
    float* out = tfmmem + (size_t)cells[s] * nTTranformMatrix;
    const float* in = starttfms + (size_t)s * nTTranformMatrix;
    #pragma unroll
    for(int i = 0; i < nTTranformMatrix; i++) out[i] = in[i];
}
