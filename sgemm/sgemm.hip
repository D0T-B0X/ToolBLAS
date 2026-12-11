#include "../blas_types.hpp"
#include "sgemm.hpp"

#include <hip/amd_detail/amd_hip_runtime.h>
#include <hip/amd_detail/amd_hip_vector_types.h>
#include <rocblas/internal/rocblas-auxiliary.h>
#include <rocblas/internal/rocblas-types.h>
#include <rocblas/rocblas.h>
#include <hip/hip_runtime.h>

#include <type_traits>
#include <stdexcept>
#include <cstdint>

#ifdef SGEMM_TIMING
#include <print>
#endif

namespace toolBLAS
{

namespace SGEMM 
{

static constexpr inline size_t BLOCK_DIM = 16;

/**
 * @brief sgemm kernel to multiply two matrices and store the result in the third
 * 
 * @tparam T 
 * @param mat_a first input matrix
 * @param mat_b second input matrix
 * @param mat_c result matrix
 * @return void
 */
template <typename T>
__global__ void sgemm_device(TensorView<T> mat_a, TensorView<T> mat_b, TensorView<T> mat_c) {
    u64 M = mat_a.shape[0];
    u64 N = mat_b.shape[1];
    u64 K = mat_a.shape[1];

    u32 tx = threadIdx.x;
    u32 ty = threadIdx.y;

    u64 bx = blockIdx.x;
    u64 by = blockIdx.y;

    u32 tid = ty * BLOCK_DIM + tx;

    __shared__ T tile_a[128][17];
    __shared__ T tile_b[16][132];

    u32 load_a_row = tid / 2; u32 load_a_col = (tid % 2) * 8;
    u32 load_b_row = tid / 16; u32 load_b_col = (tid % 16) * 8;
    u64 a_row = by * 128 + load_a_row;
    u64 b_col = bx * 128 + load_b_col;

    T acc[8][8] = {{}};
    T reg_a[8] = {};
    T reg_b[8] = {};
    for (u64 i = 0; i < ((K + 15) / 16); ++i) {        
        u64 a_col = i * 16 + load_a_col;
        u64 b_row = i * 16 + load_b_row;

        if constexpr (std::is_same_v<T, float>) {
            const float* a_ptr = &mat_a.data[a_row * K + a_col];
            if (a_row < M && a_col + 7 < K && (reinterpret_cast<uintptr_t>(a_ptr) % 16 == 0)) {
                float4 tmp_a = *reinterpret_cast<const float4*>(&mat_a.data[a_row * K + a_col]);
                tile_a[load_a_row][load_a_col + 0] = tmp_a.x;
                tile_a[load_a_row][load_a_col + 1] = tmp_a.y;
                tile_a[load_a_row][load_a_col + 2] = tmp_a.z;
                tile_a[load_a_row][load_a_col + 3] = tmp_a.w;
                tmp_a = *reinterpret_cast<const float4*>(&mat_a.data[a_row * K + a_col + 4]);
                tile_a[load_a_row][load_a_col + 4] = tmp_a.x;
                tile_a[load_a_row][load_a_col + 5] = tmp_a.y;
                tile_a[load_a_row][load_a_col + 6] = tmp_a.z;
                tile_a[load_a_row][load_a_col + 7] = tmp_a.w;
            } else {
                #pragma unroll
                for (u32 e = 0; e < 8; ++e) {
                    tile_a[load_a_row][load_a_col + e] 
                        = (a_row < M && a_col + e < K) ? mat_a.data[a_row * K + a_col + e] : T(0);
                }
            }

            const float* b_ptr = &mat_b.data[b_row * N + b_col];
            if (b_row < K && b_col + 7 < N && (reinterpret_cast<uintptr_t>(b_ptr) % 16 == 0)) {
                float4 tmp_b = *reinterpret_cast<const float4*>(b_ptr);
                *reinterpret_cast<float4*>(&tile_b[load_b_row][load_b_col]) = tmp_b;
                tmp_b = *reinterpret_cast<const float4*>(b_ptr + 4);
                *reinterpret_cast<float4*>(&tile_b[load_b_row][load_b_col + 4]) = tmp_b;
            } else {
                #pragma unroll
                for (u32 e = 0; e < 8; ++e) {
                    tile_b[load_b_row][load_b_col + e] 
                        = (b_row < K && b_col + e < N) ? mat_b.data[b_row * N + b_col + e] : T(0);
                }
            }
        } else {
            #pragma unroll
            for (u32 e = 0; e < 8; ++e) {
                tile_a[load_a_row][load_a_col + e] 
                    = (a_row < M && a_col + e < K) ? mat_a.data[a_row * K + a_col + e] : T(0);
                tile_b[load_b_row][load_b_col + e] 
                    = (b_row < K && b_col + e < N) ? mat_b.data[b_row * N + b_col + e] : T(0);
            }
        }
        __syncthreads();

        for (u32 k = 0; k < 16; ++k) {
            // read 8 values from lds into the registers
            #pragma unroll
            for (u32 l = 0; l < 8; ++l) {
                reg_a[l] = tile_a[ty * 8 + l][k];
                reg_b[l] = tile_b[k][tx * 8 + l];
            }

            #pragma unroll
            for (u32 l = 0; l < 8; ++l) { 
                #pragma unroll
                for (u32 m = 0; m < 8; ++m) {
                    acc[l][m] += reg_a[l] * reg_b[m];
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (u32 i = 0; i < 8; ++i) {
        u64 out_row = by * 128 + ty * 8 + i;
        u64 out_col = bx * 128 + tx * 8;
        if constexpr (std::is_same_v<T, float>) {
            const float* c_ptr = &mat_c.data[out_row * N + out_col];
            if (out_row < M && out_col + 7 < N && (reinterpret_cast<uintptr_t>(c_ptr) % 16 == 0)) {
                float4 tmp_c = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
                *reinterpret_cast<float4*>(&mat_c.data[out_row * N + out_col]) = tmp_c;
                tmp_c = make_float4(acc[i][4], acc[i][5], acc[i][6], acc[i][7]);
                *reinterpret_cast<float4*>(&mat_c.data[out_row * N + out_col + 4]) = tmp_c;
            } else {
                #pragma unroll
                for (u32 j = 0; j < 8; ++j) {
                    u64 out_col = bx * 128 + tx * 8 + j;
                    if (out_row < M && out_col < N)
                        mat_c.data[out_row * N + out_col] = acc[i][j];
                }  
            }
        } else {        
            #pragma unroll
            for (u32 j = 0; j < 8; ++j) {
                u64 out_col = bx * 128 + tx * 8 + j;
                if (out_row < M && out_col < N)
                    mat_c.data[out_row * N + out_col] = acc[i][j];
            }
        }
    }
}

template <typename T>
[[ nodiscard ]] Tensor<T> sgemm(const Tensor<T>& mat_a, const Tensor<T>& mat_b) {
    // verify multiplication requirements
    if (mat_a.ndim() != 2 || mat_b.ndim() != 2) 
        throw std::runtime_error(
            "SGEMM::s_matmul: expected matrices as input");
    if (mat_a.shape()[1] != mat_b.shape()[0]) 
        throw std::runtime_error(
            "SGEMM::s_matmul: invalid dimensions for matrix multiplication");
    if (mat_a.device() != Device::GPU || mat_b.device() != Device::GPU) 
        throw std::runtime_error(
            "SGEMM::s_matmul: expected matrices on GPU");

    // output tensor dimensions
    const i64 M = mat_a.shape()[0];
    const i64 N = mat_b.shape()[1];

    Tensor<T> out = Tensor<T>::empty({M, N}, mat_a.device());

    // helper for grid dim calculation
    auto ceil_div = [](i64 a, i64 b) -> i64 { return (a + b - 1) / b; };

    dim3 block(16, 16);
    dim3 grid(ceil_div(N, 128), ceil_div(M, 128));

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

    const i64 K = mat_a.shape()[1];
    std::size_t ops = M*N*K*2;
    double throughput = ops / static_cast<double>(elapsed_ms * 0.001);

    std::println("SGEMM::s_matmul :: Timing Debug :: Kernel time: {}ms", elapsed_ms);
    std::println("SGEMM::s_matmul :: Timing Debug :: Final throughout: {} TFLOPS", throughput / 1e12);
#endif

#ifndef SGEMM_TIMING
    sgemm_device<<<grid, block>>>(mat_a.view(), mat_b.view(), out.view());    
    HIP_CHECK(hipGetLastError());
#endif

    return out;
}

#ifdef SGEMM_TIMING
template <typename T>
Tensor<T> rocblas_matmul(const Tensor<T>& MatA, const Tensor<T>& MatB) {
    rocblas_handle handle;
    rocblas_create_handle(&handle);

    const float alpha = 1.0f;
    const float beta = 0.0f;

    i64 M = MatA.shape()[0];
    i64 N = MatB.shape()[1];
    i64 K = MatA.shape()[1];

    auto MatC = Tensor<T>::empty({M, N}, Device::GPU);
    hipEvent_t start, stop;
    HIP_CHECK(hipEventCreate(&start));
    HIP_CHECK(hipEventCreate(&stop));
    rocblas_sgemm(handle, rocblas_operation_none, rocblas_operation_none, N, M, K, &alpha, MatB.data(), N, MatA.data(), K, &beta, MatC.data(), N);
    rocblas_sgemm(handle, rocblas_operation_none, rocblas_operation_none, N, M, K, &alpha, MatB.data(), N, MatA.data(), K, &beta, MatC.data(), N);
    HIP_CHECK(hipGetLastError());

    HIP_CHECK(hipEventRecord(start, 0));
    rocblas_sgemm(handle, rocblas_operation_none, rocblas_operation_none, N, M, K, &alpha, MatB.data(), N, MatA.data(), K, &beta, MatC.data(), N);
    HIP_CHECK(hipEventRecord(stop, 0));
    HIP_CHECK(hipEventSynchronize(stop));
    float elapsed_ms = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&elapsed_ms, start, stop));

    std::println("SGEMM::s_matmul :: Timing Debug :: rocBLAS time: {}ms", elapsed_ms);
    std::size_t ops = M*K*N*2;
    double throughput = ops / static_cast<double>(elapsed_ms * 0.001);
    std::println("SGEMM::s_matmul :: Timing Debug :: Final throughout: {} TFLOPS", throughput / 1e12);

    rocblas_destroy_handle(handle);
    return MatC;
}

template Tensor<float> rocblas_matmul(const Tensor<float>&, const Tensor<float>&);
#endif

template Tensor<float> sgemm(const Tensor<float>&, const Tensor<float>&);
template Tensor<double> sgemm(const Tensor<double>&, const Tensor<double>&);

} // namespace SGEMM
} // namespace toolBLAS