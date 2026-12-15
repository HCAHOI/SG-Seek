/* Write starting superpositions supplied from outside into the pairs' * transform memory, the field the
 * refinement reads its "best superposition so * far" from (curefine.cu), so the searches for one can be skipped.
 * * */
#ifndef __starttfm_cuh__
#define __starttfm_cuh__

// SetIdentityTransforms: the identity in each of the pairset's ncells cells (queries x references); a pair left there
// aligns unsuperposed, and its score says so.
__global__ void SetIdentityTransforms(
    const unsigned int ncells,
    float* __restrict__ tfmmem);

// ScatterStartTransforms: the s-th supplied transform (nTTranformMatrix floats at starttfms + s * nTTranformMatrix)
// into its cell, cells[s]; launched after SetIdentityTransforms on one stream.
__global__ void ScatterStartTransforms(
    const unsigned int nstarts,
    const unsigned int* __restrict__ cells,
    const float* __restrict__ starttfms,
    float* __restrict__ tfmmem);

#endif// __starttfm_cuh__
