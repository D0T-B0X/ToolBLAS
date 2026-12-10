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

template <typename T>
__global__ void s_matmul_device(TensorView<T> mat_a, TensorView<T> mat_b, TensorView<T> mat_c) {
    uint64_t M = mat_a.shape[0];
    uint64_t N = mat_b.shape[1];
    uint64_t K = mat_a.shape[1];

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    uint64_t bx = blockIdx.x;
    uint64_t by = blockIdx.y;

    uint64_t gx = bx * 16 + tx;
    uint64_t gy = by * 16 + ty;

    uint64_t gid = gy * N + gx;

    __shared__ T tile_a[16][16];
    __shared__ T tile_b[16][16];

    T sum = 0;
    for (int64_t i = 0; i < static_cast<int64_t>((K + 15) / 16); ++i) {
        uint64_t ka = i*16 + tx; uint64_t kb = i*16 + ty;
        tile_a[ty][tx] = mat_a.data[gy*K + ka];
        tile_b[ty][tx] = mat_b.data[kb*N + gx];
        __syncthreads();

        for (int k = 0; k < 16; ++k) 
            sum += tile_a[ty][k] * tile_b[k][tx];
        __syncthreads();
    }

    if (gy < M && gx < N)
        mat_c.data[gid] = sum;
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
    dim3 grid(ceil_div(N, 16), ceil_div(M, 16));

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