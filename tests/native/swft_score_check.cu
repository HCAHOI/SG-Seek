// nvcc -std=c++17 -O3 -arch=sm_80 -rdc=true -Imethod/sgseek/src \
//   tests/native/swft_score_check.cu method/sgseek/src/libmycu/custages/covariance_swift_scan.cu \
//   build/method/sgseek-gpu/libutil/libutil.a -o /tmp/swft-score-check && /tmp/swft-score-check
#include <cuda_runtime.h>
#include <cassert>
#include <cstdio>
#include <random>
#include <type_traits>
#include <vector>
#include "libmycu/custages/covariance_swift_scan.cuh"
#include "libmycu/custages/stagecnsts.cuh"
#include "libmycu/custages/fields.cuh"

__constant__ char* dc_pm2dvfields_[sztot_pm2dvfields];
__constant__ float dc_Gonnet_scores_[NEA * NEA];
__constant__ const unsigned int* dc_pairq_;
__constant__ const unsigned int* dc_pairr_;

#define CK(call) do { cudaError_t e = (call); if(e != cudaSuccess) { \
    fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(e)); return 1; } } while(0)

int main()
{
    std::mt19937 rng(20260919);
    for(int len: {1,31,32,33,127,128,129,511,512,513,1025,8192}) {
        std::vector<void*> allocations;
        auto upload = [&](const auto& v) {
            using T = typename std::decay_t<decltype(v)>::value_type;
            T* ptr = nullptr;
            assert(cudaMalloc((void**)&ptr,v.size()*sizeof(T)) == cudaSuccess);
            assert(cudaMemcpy(ptr,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice) == cudaSuccess);
            allocations.push_back(ptr); return ptr;
        };
        constexpr int nq = 2, nr = 2, steps = 2, step = 1, q = 1, r = 1, roff = 7;
        const int stride = len + roff;
        char* fields[sztot_pm2dvfields] = {};
        fields[pps2DLen] = (char*)upload(std::vector<int>{3,len});
        fields[ndx_dbs_dc_pm2dvfields_+pps2DLen] = (char*)upload(std::vector<int>{3,len+3});
        fields[ndx_dbs_dc_pm2dvfields_+pps2DDist] = (char*)upload(std::vector<unsigned>{0,roff});
        CK(cudaMemcpyToSymbol(dc_pm2dvfields_,fields,sizeof(fields)));
        unsigned* pair = upload(std::vector<unsigned>{1});
        CK(cudaMemcpyToSymbol(dc_pairq_,&pair,sizeof(pair)));
        CK(cudaMemcpyToSymbol(dc_pairr_,&pair,sizeof(pair)));
        std::vector<float> aux(nq*steps*nTAuxWorkingMemoryVars*nr);
        for(int i = 0; i < nq*steps; ++i)
            for(int j = 0; j < nr; ++j)
                aux[(i*nTAuxWorkingMemoryVars+tawmvConverged)*nr+j] = CONVERGED_NOTMPRG_bitval;
        const int a = ((q*steps+step)*nTAuxWorkingMemoryVars)*nr+r;
        aux[a+tawmvConverged*nr] = 0;
        aux[a+tawmvNAlnPoss*nr] = len;
        std::vector<float> tfm(nq*steps*nr*nTTranformMatrix);
        const int t = ((q*steps+step)*nr+r)*nTTranformMatrix;
        tfm[t+1] = -1; tfm[t+3] = 1; tfm[t+8] = 1; tfm[t+9] = .5f;
        std::vector<float> coords(nq*steps*stride*nTDPAlignedPoss), diag(nq*steps*stride*2);
        for(int i = 0; i < len; ++i) {
            for(int d = 0; d < nTDPAlignedPoss; ++d)
                coords[((q*steps+step)*nTDPAlignedPoss+d)*stride+roff+i] = (int(rng()%33)-16)*.25f;
            if(i%17 == 0) coords[((q*steps+step)*nTDPAlignedPoss+dpapsQRYx)*stride+roff+i] = SCNTS_COORD_MASK;
            diag[((q*steps+step)*2+1)*stride+roff+i] = i%19 == 0? -1: int(rng()%(len+3));
        }
        float* da = upload(aux); float* original = upload(aux);
        float* dt = upload(tfm); float* dc = upload(coords); float* dd = upload(diag);
        CalcScoresUnrl_SWFTscanProgressive<SAVEPOS_NOSAVE,CHCKALNLEN_NOCHECK>
            <<<dim3(1,nr,nq*steps),CUS1_TBSP_SCORE_XDIM>>>(nq,nr,stride,0,steps,dc,dt,nullptr,original,dd);
        CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
        std::vector<float> expected(aux.size()), actual(aux.size());
        CK(cudaMemcpy(expected.data(),original,aux.size()*sizeof(float),cudaMemcpyDeviceToHost));
        for(unsigned packed: {0u,1u}) {
            CK(cudaMemcpy(da,aux.data(),aux.size()*sizeof(float),cudaMemcpyHostToDevice));
            CalcScoresSWFTWarp<<<dim3(1,packed? 1:nr,packed? steps:nq*steps),32>>>(
                nq,nr,stride,steps,packed,dc,dt,da,dd);
            CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(actual.data(),da,aux.size()*sizeof(float),cudaMemcpyDeviceToHost));
            if(actual != expected) {
                fprintf(stderr,"SWFT mismatch len=%d packed=%u expected=%g got=%g\n",
                    len,packed,expected[a+tawmvScore*nr],actual[a+tawmvScore*nr]);
                return 1;
            }
        }
        for(void* ptr: allocations) CK(cudaFree(ptr));
    }
    puts("SWFT warp scores match original: 12 lengths, dense/packed dispatch, masked positions, hash collisions, convergence");
}
