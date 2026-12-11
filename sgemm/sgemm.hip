#include "../blas_types.hpp"
#include "sgemm.hpp"

#include <hip/hip_runtime.h>

#include <stdexcept>

#ifdef SGEMM_TIMING
#include <print>
#endif

namespace toolBLAS
{

namespace SGEMM 
{

static constexpr inline size_t BLOCK_DIM = 16; 

template <typename T>
__global__ void s_matmul_device(TensorView<T> mat_a, TensorView<T> mat_b, TensorView<T> mat_c) {
    uint64_t M = mat_a.shape[0];
    uint64_t N = mat_b.shape[1];
    uint64_t K = mat_a.shape[1];

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    uint64_t bx = blockIdx.x;
    uint64_t by = blockIdx.y;

    int tid = ty * BLOCK_DIM + tx;

    __shared__ T tile_a[64][16];
    __shared__ T tile_b[16][64];

    int load_a_row = tid / 4; int load_a_col = (tid % 4) * 4;
    int load_b_row = tid / 16; int load_b_col = (tid % 16) * 4;
    uint64_t a_row = by * 64 + load_a_row;
    uint64_t b_col = bx * 64 + load_b_col;

    T acc[4][4] = {{}};
    T reg_a[4] = {};
    T reg_b[4] = {};
    for (uint64_t i = 0; i < ((K + 15) / 16); ++i) {        
        uint64_t a_col = i * 16 + load_a_col;
        uint64_t b_row = i * 16 + load_b_row;

        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            tile_a[load_a_row][load_a_col + e] 
                = (a_row < M && a_col + e < K) ? mat_a.data[a_row * K + a_col + e] : 0.0f;
            tile_b[load_b_row][load_b_col + e] 
                = (b_row < K && b_col + e < N) ? mat_b.data[b_row * N + b_col + e] : 0.0f;
        }
        __syncthreads();

        for (int k = 0; k < 16; ++k) {
            // read 4 values from lds into the registers
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                reg_a[l] = tile_a[ty * 4 + l][k];
                reg_b[l] = tile_b[k][tx * 4 + l];
            }

            #pragma unroll
            for (int l = 0; l < 4; ++l) { 
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    acc[l][m] += reg_a[l] * reg_b[m];
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint64_t out_row = by * 64 + ty * 4 + i;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint64_t out_col = bx * 64 + tx * 4 + j;
            if (out_row < M && out_col < N)
                mat_c.data[out_row * N + out_col] = acc[i][j];
        }
    }
}

template <typename T>
Tensor<T> s_matmul(const Tensor<T>& mat_a, const Tensor<T>& mat_b) {
    // verify multiplication requirements
    if (mat_a.ndim() != 2 || mat_b.ndim() != 2) 
        throw std::runtime_error(
            "SGEMM::s_matmul_float: expected matrices as input");
    if (mat_a.shape()[1] != mat_b.shape()[0]) 
        throw std::runtime_error(
            "SGEMM::s_matmul_float: invalid dimensions for matrix multiplication");
    if (mat_a.device() != Device::GPU || mat_b.device() != Device::GPU) 
        throw std::runtime_error(
            "SGEMM::s_matmul_float: expected matrices on GPU");

    // output tensor dimensions
    const int64_t M = mat_a.shape()[0];
    const int64_t N = mat_b.shape()[1];

    Tensor<T> out = Tensor<T>::empty({M, N}, mat_a.device());

    // helper for grid dim calculation
    auto ceil_div = [](int64_t a, int64_t b) -> int64_t { return (a + b - 1) / b; };

    dim3 block(16, 16);
    dim3 grid(ceil_div(N, 64), ceil_div(M, 64));

#ifdef SGEMM_TIMING
    hipEvent_t start, stop;
    HIP_CHECK(hipEventCreate(&start));
    HIP_CHECK(hipEventCreate(&stop));

    // warmup run
    s_matmul_device<<<grid, block>>>(mat_a.view(), mat_b.view(), out.view());
    s_matmul_device<<<grid, block>>>(mat_a.view(), mat_b.view(), out.view());
    HIP_CHECK(hipDeviceSynchronize());

    HIP_CHECK(hipEventRecord(start, 0));
    s_matmul_device<<<grid, block>>>(mat_a.view(), mat_b.view(), out.view());
    HIP_CHECK(hipEventRecord(stop, 0));
    HIP_CHECK(hipEventSynchronize(stop));
    float elapsed_ms = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&elapsed_ms, start, stop));

    HIP_CHECK(hipEventDestroy(start));
    HIP_CHECK(hipEventDestroy(stop));
    HIP_CHECK(hipGetLastError());

    std::println("SGEMM::s_matmul :: Timing Debug :: Kernel time: {}ms", elapsed_ms);
#endif

#ifndef SGEMM_TIMING
    s_matmul_device<<<grid, block>>>(mat_a.view(), mat_b.view(), out.view());    
    HIP_CHECK(hipGetLastError());
#endif

    return out;
}

template Tensor<float> s_matmul(const Tensor<float>&, const Tensor<float>&);
template Tensor<double> s_matmul(const Tensor<double>&, const Tensor<double>&);

} // namespace SGEMM
} // namespace toolBLAS