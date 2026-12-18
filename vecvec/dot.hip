#include "dot.hpp"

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

template <typename T>
__device__ __forceinline__ T constexpr ceil_div(T a, T b) {
    return (a + b - 1) / b;
}

template <typename O>
__device__ O reduce_sum(O sum, O* partial_sum) {
    u32 wid = threadIdx.x / 32;

    // calculate wave sum
    auto mask = __activemask();
    for (u32 offset = warpSize / 2; offset > 0; offset /= 2) 
        sum += __shfl_xor_sync(mask, sum, offset);
    __syncthreads();

    // upload wave sum to block lds
    if ((threadIdx.x & (warpSize - 1)) == 0)
        partial_sum[wid] = sum;
    __syncthreads();

    // get the block sum
    sum = threadIdx.x < (blockDim.x / warpSize) ? partial_sum[threadIdx.x] : O(0);
    __syncthreads();

    mask = __activemask();
    for (u32 offset = warpSize / 2; offset > 0; offset /= 2)
        sum += __shfl_xor_sync(mask, sum, offset);
    __syncthreads();

    return sum;
}

/**
 * @brief 
 * 
 * @tparam Y 
 * @tparam X 
 * @tparam O 
 * @param size 
 * @param y 
 * @param shifty 
 * @param incy 
 * @param stridey 
 * @param x 
 * @param shiftx 
 * @param incx 
 * @param stridex 
 * @param batch_count 
 * @param workspace 
 * @param out 
 * @return __global__ 
 */
template <typename Y, typename X, typename O>
__global__ void dot_block_sums_device(const i64 size,
    const TensorView<Y> y,
    const u32 shifty,
    const u32 incy,
    const u32 stridey,
    const TensorView<X> x,
    const u32 shiftx,
    const u32 incx,
    const u32 stridex,
    O* __restrict__ workspace
) {
    __shared__ O partial_block_sums[32];

    i64 gid = blockDim.x * blockIdx.x + threadIdx.x;
    i64 bid = blockIdx.y;
    i64 iterations_needed = ceil_div<i64>(size, static_cast<i64>(blockDim.x * gridDim.x));

    O sum = O(0);
    O final_sum = O(0); 
    for (i64 iter = 0; iter < iterations_needed; ++iter) {
        i64 iteration_offset = iter * blockDim.x * gridDim.x;
        i64 idx_y = shifty + (bid * stridey) + (iteration_offset + gid) * incy; 
        i64 idx_x = shiftx + (bid * stridex) + (iteration_offset + gid) * incx; 
        
        // collect the dot between each element
        auto valid_index = (iteration_offset + gid * incx) < size && (iteration_offset + gid) * incy < size;
        sum += valid_index ? static_cast<O>(y.data[idx_y] * x.data[idx_x]) : O(0);
    }

    // calculate block sum
    final_sum += reduce_sum(sum, partial_block_sums);

    // upload block sum to vram
    if (threadIdx.x == 0) {
        workspace[bid * 512 + blockIdx.x] = final_sum;
    }
    __syncthreads();
}

template <typename O>
__global__ void dot_workspace_sums_device(
    const u32 batch_count, 
    const O* __restrict__ workspace, 
    O* __restrict__ out
) {
    i64 bid = blockIdx.x;
    i64 tid = threadIdx.x;

    __shared__ O partial_sums[16];
    if (bid < batch_count) {
        O total = reduce_sum(workspace[bid * 512 + tid], partial_sums);
        if (threadIdx.x == 0)
            out[bid] = total;
    }
}

template <typename Y, typename X, typename O>
[[ nodiscard ]] std::vector<O> dot(const i64 size,
    const Tensor<Y>& y,
    const u32 shifty,
    const u32 incy,
    const u32 stridey,
    const Tensor<X>& x,
    const u32 shiftx,
    const u32 incx,
    const u32 stridex,
    const u32 batch_count
) {
    // bounds and conditions verification
    i64 max_idx_y = shifty + (batch_count - 1) * stridey + (size - 1) * incy;
    i64 max_idx_x = shiftx + (batch_count - 1) * stridex + (size - 1) * incx;
    if (max_idx_y >= y.numel() || max_idx_x >= x.numel())
        throw std::out_of_range(
            "VecVec::dot: input size exceeds tensor bounds");
    if (y.ndim() > 2 || x.ndim() > 2)
        throw std::runtime_error(
            "VecVec::dot: expected tensors of rank 1 or 2"); 
    if (y.device() != Device::GPU || x.device() != Device::GPU)
        throw std::logic_error(
            "VecVec::dot: expected tensors on device");

    dim3 block(1024);
    dim3 grid(512, batch_count);

    i64 workspace_size = 512 * batch_count;
    O* d_out = nullptr;
    O* d_workspace = nullptr;

    HIP_CHECK(hipMalloc(&d_out, sizeof(O) * batch_count));
    HIP_CHECK(hipMalloc(&d_workspace, sizeof(O) * workspace_size));
#ifdef BLAS_TIMING
    hipEvent_t start, stop;
    HIP_CHECK(hipEventCreate(&start));
    HIP_CHECK(hipEventCreate(&stop));

    dot_block_sums_device<Y, X, O><<<grid, block>>>(size, 
        y.view(), shifty, incy, stridey, 
        x.view(), shiftx, incx, stridex, 
        d_workspace);
    dot_workspace_sums_device<O><<<batch_count, 512>>>(batch_count, d_workspace, d_out);
    dot_block_sums_device<Y, X, O><<<grid, block>>>(size, 
        y.view(), shifty, incy, stridey, 
        x.view(), shiftx, incx, stridex, 
        d_workspace);
    dot_workspace_sums_device<O><<<batch_count, 512>>>(batch_count, d_workspace, d_out);
    HIP_CHECK(hipDeviceSynchronize());

    HIP_CHECK(hipEventRecord(start, 0));
    dot_block_sums_device<Y, X, O><<<grid, block>>>(size, 
        y.view(), shifty, incy, stridey, 
        x.view(), shiftx, incx, stridex, 
        d_workspace);
    dot_workspace_sums_device<O><<<batch_count, 512>>>(batch_count, d_workspace, d_out);
    HIP_CHECK(hipEventRecord(stop, 0));
    HIP_CHECK(hipEventSynchronize(stop));
    f32 elapsed = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&elapsed, start, stop));

    HIP_CHECK(hipEventDestroy(start));
    HIP_CHECK(hipEventDestroy(stop));
    HIP_CHECK(hipGetLastError());

    const i64 ops = size * batch_count * 2;
    f64 bytes = static_cast<f64>(size) * batch_count * (sizeof(X) + sizeof(Y));
    f64 throughput = ops / static_cast<f64>(elapsed * 0.001);
    f64 bandwidth = bytes / static_cast<f64>(elapsed * 0.001);

    std::println("VecVec::dot :: Timing Debug :: Kernel time: {}ms", elapsed);
    std::println("VecVec::dot :: Timing Debug :: Throughput: {} TFLOPS", throughput / 1e12);
    std::println("VecVec::dot :: Timing Debug :: Bandwidth {} GB/s", bandwidth / 1e9);
#else
    dot_block_sums_device<Y, X, O><<<grid, block>>>(size, 
        y.view(), shifty, incy, stridey, 
        x.view(), shiftx, incx, stridex, 
        d_workspace);
    HIP_CHECK(hipGetLastError());
    dot_workspace_sums_device<O><<<batch_count, 512>>>(batch_count, d_workspace, d_out);
    HIP_CHECK(hipGetLastError());
#endif

    std::vector<O> batched_outputs(batch_count);
    HIP_CHECK(hipMemcpy(batched_outputs.data(), d_out, sizeof(O) * batch_count, hipMemcpyDeviceToHost));
    
    HIP_CHECK(hipFree(d_out));
    HIP_CHECK(hipFree(d_workspace));
    return batched_outputs;
}

template std::vector<f32> dot<f32, f32, f32>(const i64 size,
    const Tensor<f32>& y, const u32 shifty, const u32 incy, const u32 stridey,
    const Tensor<f32>& x, const u32 shiftx, const u32 incx, const u32 stridex,
    const u32 batch_count);

} // namespace VecVec
} // namespace toolBLAS