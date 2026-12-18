#include "copy.hpp"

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
 * @param size 
 * @param y 
 * @param inc_y 
 * @param stride_y 
 * @param x 
 * @param inc_x 
 * @param stride_x 
 * @param batch_count 
 * @return __global__ 
 */
template <typename Ty, typename Tx>
__global__ void copy_device(
    const i64 size, 
    TensorView<Ty> y,
    const u32 inc_y,
    const i64 stride_y,
    const TensorView<Tx> x, 
    const u32 inc_x,
    const i64 stride_x,
    const u32 batch_count
) {
    i64 tid = blockIdx.x * blockDim.x + threadIdx.x;
    i64 bid = blockIdx.y;

    if (bid < batch_count) {
        i64 idx_y = (bid * stride_y) + (tid * inc_y);
        i64 idx_x = (bid * stride_x) + (tid * inc_x);

        if (tid < size) 
            y.data[idx_y] = static_cast<Ty>(x.data[idx_x]);
    }
}

template <typename Ty, typename Tx>
void copy(
    const i64 size, 
    Tensor<Ty>& y, 
    const u32 inc_y, 
    const u32 stride_y, 
    const Tensor<Tx>& x,
    const u32 inc_x,
    const u32 stride_x,
    const u32 batch_count
) {
    i64 max_idx_y = (batch_count - 1) * stride_y + (size - 1) * inc_y;
    i64 max_idx_x = (batch_count - 1) * stride_x + (size - 1) * inc_x;
    if (max_idx_x >= x.numel() || max_idx_y >= y.numel())
        throw std::out_of_range(
            "VecVec::copy: invalid input size");
    if (y.ndim() > 2 || x.ndim() > 2)
        throw std::out_of_range(
            "VecVec::copy: expected tensors of rank 1 or 2");
    if (y.device() == Device::CPU || x.device() == Device::CPU) 
        throw std::logic_error(
            "VecVec::copy: expected device tensors, got host tensors");
    auto ceil_div = [](i64 a, i64 b) -> i64 { return (a + b - 1) / b; };

    dim3 block(1024);
    dim3 grid(ceil_div(size, 1024), batch_count);

#ifdef BLAS_TIMING
    hipEvent_t start, stop;
    HIP_CHECK(hipEventCreate(&start));
    HIP_CHECK(hipEventCreate(&stop));

    // warm-up runs
    copy_device<Ty, Tx><<<grid, block>>>(
        size, y.view(), inc_y, stride_y, x.view(), inc_x, stride_x, batch_count);
    copy_device<Ty, Tx><<<grid, block>>>(
        size, y.view(), inc_y, stride_y, x.view(), inc_x, stride_x, batch_count);
    HIP_CHECK(hipDeviceSynchronize());

    HIP_CHECK(hipEventRecord(start, 0));
    copy_device<Ty, Tx><<<grid, block>>>(
        size, y.view(), inc_y, stride_y, x.view(), inc_x, stride_x, batch_count);
    HIP_CHECK(hipEventRecord(stop, 0));
    HIP_CHECK(hipEventSynchronize(stop));
    f32 elapsed = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&elapsed, start, stop));

    HIP_CHECK(hipEventDestroy(start));
    HIP_CHECK(hipEventDestroy(stop));
    HIP_CHECK(hipGetLastError());

    i64 ops = size * batch_count;
    i64 bytes = size * batch_count * (sizeof(Tx) + sizeof(Ty));
    f64 throughput = ops / static_cast<f64>(elapsed * 0.001);
    f64 bandwidth = bytes / static_cast<f64>(elapsed * 0.001);

    std::println("VecVec::copy :: Timing Debug :: Kernel time: {}", elapsed);
    std::println("VecVec::copy :: Timing Debug :: Throughput: {} TFLOPS", throughput * 1e-12);
    std::println("VecVec::copy :: Timing Debug :: Bandwidth: {} GB/s", bandwidth / std::pow(1000, 3));
#endif

    copy_device<Ty, Tx><<<grid, block>>>(
        size, y.view(), inc_y, stride_y, x.view(), inc_x, stride_x, batch_count);
    HIP_CHECK(hipGetLastError());
}

template void copy<f32, f32>(
    const i64 size, 
    Tensor<f32>& y, const u32 inc_y, const u32 stride_y, 
    const Tensor<f32>& x, const u32 inc_x, const u32 stride_x,
    const u32 batch_count);

} // namespace VecVec
} // namespace toolBLAS