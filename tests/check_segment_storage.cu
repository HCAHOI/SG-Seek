// Runtime regression for byte-row allocation: binary storage must shrink and full-pool reranking must preserve
// the int8 lists, with and without forced shards. Run on an otherwise idle GPU under the experiment lock.
// nvcc -O2 -std=c++17 -arch=sm_80 -I method/sgseek/src tests/check_segment_storage.cu \
//   method/sgseek/src/libmycu/cuseg/cuseg.cu -o check_segment_storage
#include "libmycu/cuseg/cuseg.cuh"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

int main() {
    constexpr int N = 1 << 18;
    std::vector<int8_t> emb((size_t)N * CUSEG_DIM);
    std::vector<float> scale(N, 1.f / 1024), invf(N), query(CUSEG_DIM);
    std::vector<uint32_t> bits((size_t)N * (CUSEG_DIM / 32), 0);
    std::vector<long long> offsets(N + 1);
    std::iota(offsets.begin(), offsets.end(), 0);
    std::mt19937 rng(0);
    for(int s = 0; s < N; ++s) {
        int mass = 0;
        for(int d = 0; d < CUSEG_DIM; ++d) {
            const int v = (int)(rng() % 128) - 64;
            emb[(size_t)s * CUSEG_DIM + d] = v;
            mass += std::abs(v);
            if(v > 0) bits[(size_t)s * 4 + d / 32] |= 1u << (d % 32);
        }
        invf[s] = 1024.f / mass;
    }
    for(float& x: query) x = ((int)(rng() % 128) - 64) / 512.f;
    if(cudaFree(nullptr) != cudaSuccess) return 2;
    for(bool sharded: {false, true}) {
        if(sharded) setenv("SGSEEK_SCAN_SHARD_MB", "1", 1);
        else unsetenv("SGSEEK_SCAN_SHARD_MB");
        std::vector<std::vector<int>> reference, binary;
        size_t used[2] = {};
        for(int arm = 0; arm < 2; ++arm) {
            size_t before, after, total;
            cudaMemGetInfo(&before, &total);
            SegmentEngine engine;
            std::string reason;
            bool ok = arm ? engine.LoadBinary(bits.data(), invf.data(), emb.data(), scale.data(), N, offsets, N, &reason)
                          : engine.LoadIndex(emb.data(), scale.data(), N, offsets, &reason);
            if(!ok) { fprintf(stderr, "%s\n", reason.c_str()); return 3; }
            cudaDeviceSynchronize();
            cudaMemGetInfo(&after, &total);
            used[arm] = before - after;
            if(!engine.Search(query, 1, 16, arm ? binary : reference, &reason)) {
                fprintf(stderr, "%s\n", reason.c_str()); return 4;
            }
        }
        if(reference != binary || reference.size() != 1 || reference[0].size() != 16) return 5;
        if(!sharded && !(used[1] < used[0] / 2)) return 6;
        printf("sharded=%d int8_device_delta=%zu binary_device_delta=%zu rankings_identical=true\n",
               sharded, used[0], used[1]);
    }
    return 0;
}
