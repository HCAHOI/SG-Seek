// ADC rankings against decoded float16 vectors, including ties and shard merging. Dyadic inputs make accumulation
// exact, so a mismatch detects indexing/selection errors rather than an ambiguous floating-point rounding change.
// nvcc -O2 -std=c++17 -arch=sm_80 -I method/sgseek/src tests/check_segment_pq.cu \
//   method/sgseek/src/libmycu/cuseg/cuseg.cu -o check_segment_pq
#include "libmycu/cuseg/cuseg.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

int main() {
    constexpr int N = 1 << 16, Q = 3;
    std::mt19937 rng(19);
    if(cudaFree(nullptr) != cudaSuccess) return 2;
    for(int M: {32, 64}) {
        const int D = CUSEG_DIM / M;
        std::vector<float> books(256 * CUSEG_DIM), query(Q * CUSEG_DIM);
        std::vector<uint8_t> codes((size_t)N * M);
        std::vector<__half> decoded((size_t)N * CUSEG_DIM);
        std::vector<long long> offsets(N / 2 + 1);
        for(size_t i = 0; i < offsets.size(); ++i) offsets[i] = 2 * i;
        for(float& v: books) v = ((int)(rng() % 17) - 8) / 32.f;
        for(float& v: query) v = ((int)(rng() % 17) - 8) / 32.f;
        for(int s = 0; s < N; ++s) for(int m = 0; m < M; ++m) {
            const int c = codes[(size_t)s * M + m] = rng() % 256;
            for(int d = 0; d < D; ++d)
                decoded[(size_t)s * CUSEG_DIM + m * D + d] = __float2half_rn(books[(m * 256 + c) * D + d]);
        }
        for(bool sharded: {false, true}) {
            if(sharded) setenv("SGSEEK_SCAN_SHARD_MB", "1", 1);
            else unsetenv("SGSEEK_SCAN_SHARD_MB");
            std::vector<std::vector<int>> reference, adc;
            size_t used[2] = {};
            for(int arm = 0; arm < 2; ++arm) {
                size_t before, after, total;
                cudaMemGetInfo(&before, &total);
                SegmentEngine engine;
                std::string reason;
                const bool ok = arm ? engine.LoadPQ(codes.data(), books.data(), M, N, offsets, &reason)
                    : engine.LoadIndex(reinterpret_cast<const uint16_t*>(decoded.data()), N, offsets, &reason);
                if(!ok) { fprintf(stderr, "%s\n", reason.c_str()); return 3; }
                cudaDeviceSynchronize();
                cudaMemGetInfo(&after, &total);
                used[arm] = before - after;
                if(!engine.Search(query, Q, 37, arm ? adc : reference, &reason)) {
                    fprintf(stderr, "%s\n", reason.c_str()); return 4;
                }
            }
            if(reference != adc || reference.size() != Q || reference[0].size() != 37) return 5;
            if(!sharded && !(used[1] < used[0])) return 6;
            printf("M=%d sharded=%d decoded_device_delta=%zu adc_device_delta=%zu rankings_identical=true\n",
                   M, sharded, used[0], used[1]);
        }
    }
    return 0;
}
