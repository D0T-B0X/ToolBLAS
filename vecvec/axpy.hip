#include "axpy.hpp"

#include <hip/amd_detail/amd_hip_runtime.h>
#include <hip/hip_runtime.h>

#include <stdexcept>

#ifdef BLAS_TIMING
#include <print>
#endif

namespace toolBLAS
{

namespace VecVec
{

/**
* @brief 
* 
* @tparam Ty 
* @tparam Tx 
* @tparam Ta 
* @param size 
* @param y 
* @param inc_y 
* @param stride_y
* @param x 
* @param inc_x 
* @param stride_x
* @param a 
* @param batch_count 
* @return __global__ 
*/
template <typename Ty, typename Tx, typename Ta>
__global__ void axpy_device(
    const i64 size,
    TensorView<Ty> y, 
    const u32 inc_y,
    const u32 stride_y,
    const TensorView<Tx> x,
    const u32 inc_x,
    const u32 stride_x,
    const Ta a,
    const u32 batch_count
) {
    i64 tid = blockIdx.x * blockDim.x + threadIdx.x;
    i64 bid = blockIdx.y;

    if (bid < batch_count) {
        u64 idx_y = (bid * stride_y) + (tid * inc_y);
        u64 idx_x = (bid * stride_x) + (tid * inc_x);
        
        if (tid < size)
            y.data[idx_y] += static_cast<Ty>(a * x.data[idx_x]);
    }
}

template <typename Ty, typename Tx, typename Ta>
void axpy(
    const i64 size,
    Tensor<Ty>& y,
    const u32 inc_y,
    const u32 stride_y,
    const Tensor<Tx>& x,
    const u32 inc_x, 
    const u32 stride_x,
    const Ta a,
    const u32 batch_count
) {
    // requirements verification
    i64 max_idx_y = (batch_count - 1) * stride_y + (size - 1) * inc_y;
    i64 max_idx_x = (batch_count - 1) * stride_x + (size - 1) * inc_x;
    if (max_idx_x >= x.numel() || max_idx_y >= y.numel())
        throw std::runtime_error(
                "VecVec::axpy: invalid input size");
    if (y.ndim() > 2 || x.ndim() > 2) 
        throw std::runtime_error(
            "VecVec::axpy: expected vectors or matrices as input");
    if (y.device() != Device::GPU || x.device() != Device::GPU)
        throw std::logic_error(
            "VecVec::axpy: expected GPU tensors");

    auto ceil_div = [](u32 a, u32 b) -> u32 { return (a + b - 1) / b; };
    
    // lightweight vector addition can be easily   
    // accomodated by 1024 threads in one block
    dim3 block_dim(1024);
    dim3 grid_dim(ceil_div(size, 1024), batch_count);

#ifdef BLAS_TIMING
    hipEvent_t start, stop;
    HIP_CHECK(hipEventCreate(&start));
    HIP_CHECK(hipEventCreate(&stop));

    // warmup
    axpy_device<Ty, Tx, Ta><<<grid_dim, block_dim>>>(
        size, y.view(), inc_y, stride_y, x.view(), inc_x, stride_x, a, batch_count);
    axpy_device<Ty, Tx, Ta><<<grid_dim, block_dim>>>(
        size, y.view(), inc_y, stride_y, x.view(), inc_x, stride_x, a, batch_count);
    HIP_CHECK(hipDeviceSynchronize());

    HIP_CHECK(hipEventRecord(start, 0));
    axpy_device<Ty, Tx, Ta><<<grid_dim, block_dim>>>(
        size, y.view(), inc_y, stride_y, x.view(), inc_x, stride_x, a, batch_count);
    HIP_CHECK(hipEventRecord(stop, 0));
    HIP_CHECK(hipEventSynchronize(stop));
    f32 elapsed = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&elapsed, start, stop));

    HIP_CHECK(hipEventDestroy(start));
    HIP_CHECK(hipEventDestroy(stop));
    HIP_CHECK(hipGetLastError());

    const i64 ops = size * batch_count * 2;
    const i64 bytes = size * batch_count * (sizeof(Tx) + 2 * sizeof(Ty));
    f64 throughput = ops / static_cast<f64>(elapsed * 0.001);
    f64 bandwidth = bytes / static_cast<f64>(elapsed * 0.001);

    std::println("VecVec::axpy :: Timing Debug :: Kernel time: {}ms", elapsed);
    std::println("VecVec::axpy :: Timing Debug :: Throughput: {} TFLOPS", throughput / 1e12);
    std::println("VecVec::axpy :: Timing Debug :: Bandwidth: {} GB/s", bandwidth / std::pow(1000, 3));
#endif

#ifndef BLAS_TIMING
    axpy_device<Ty, Tx, Ta><<<grid_dim, block_dim>>>(
        size, y.view(), inc_y, stride_y, x.view(), inc_x, stride_x, a, batch_count);
    HIP_CHECK(hipGetLastError());
#endif
}

template void axpy<f32, f32, f32>(
        const i64 size, 
        Tensor<f32>& y, const u32 inc_y, const u32 stride_y, 
        const Tensor<f32>& x, const u32 inc_x, const u32 stride_x, 
        const f32 a, const u32 batch_count);

} // namespace VecVec
} // namespace toolBLAS