#include "../../vecvec/axpy.hpp"
#include "../../vecvec/copy.hpp"
#include "../../vecvec/dot.hpp"
#include "../helper.hpp"

#include <cmath>
#include <hip/hip_runtime.h>

int main(int argc, char* argv[]) {
    auto [xa, ya, xb, yb] = Test::parse_args(argc, argv);

    auto data_a = Test::read_data<f32>("tests/float_dummy_a.bin", {xa, ya});
    auto data_b = Test::read_data<f32>("tests/float_dummy_b.bin", {xb, yb});

    auto VecY = Tensor<f32>::from_host(data_a, {xa, ya});
    const auto VecX = Tensor<f32>::from_host(data_b, {xb, yb});

    // not needed anymore
    std::free(data_a);
    std::free(data_b);

    auto HostVecY = VecY.clone().to_host();
    const auto HostVecX = VecX.clone().to_host();

    // axpy

    // GPU results
    VecVec::axpy<f32, f32, f32>(VecY.shape()[0], 
        VecY, 1, static_cast<u32>(VecY.strides()[0]), 
        VecX, 1, VecX.strides()[0], 
        2.0f, 1);
    VecY = VecY.to_host();

    // CPU control results
    Test::axpy<f32, f32, f32>(HostVecY.shape()[0], 
        HostVecY, 1, static_cast<u32>(VecY.strides()[0]), 
        HostVecX, 1, HostVecX.strides()[0], 
        2.0f, 1);

    bool error = false;
    for (i64 i = 0; i < VecY.numel(); ++i) {
        f32 a = VecY.data()[i];
        f32 b = HostVecY.data()[i];
        if (std::abs(a - b) > 1e-3) {
            std::println("VecVec::axpy :: Correctness :: value mismatch at index [{}][{}]", i / VecY.strides()[0], i);
            std::println("CPU Value: {}, GPU Value: {}", HostVecY.data()[i], VecY.data()[i]);
            error = true; break;
        }
    }    

    if (!error)
        std::println("VecVec::axpy :: Correctness :: test passed");
    else
        std::println("VecVec::axpy :: Correctness :: test failed");

    // copy 
    VecY = VecY.to_device();
    VecVec::copy<f32, f32>(VecY.shape()[0], 
    VecY, 1, static_cast<u32>(VecY.strides()[0]), 
    VecX, 1, static_cast<u32>(VecX.strides()[0]), yb);
    VecY = VecY.to_host();

    error = false;
    for (i64 bid = 0; bid < yb; ++bid) {
        for (i64 i = 0; i < VecY.shape()[0]; ++i) {
            auto a = VecY.data()[bid * VecY.strides()[0] + i];
            auto b = HostVecX.data()[bid * HostVecX.strides()[0] + i];
            if (std::abs(a - b) > 1e-3) {
                std::println("VecVec::copy: element mismatch at [{}][{}]", b, i);
                std::println("CPU value: {} GPU value: {}", b, a);
                error = true; break;
            }
        }
    }

    if (!error)
        std::println("VecVec::copy :: Correctness :: test passed");
    else
        std::println("VecVec::copy :: Correctness :: test failed");

    // dot

    auto out_device = VecVec::dot<f32, f32, f32>(VecY.shape()[0], 
        VecY, 0, 1, VecY.strides()[0], 
        VecX, 0, 1, VecX.strides()[0], yb);
    auto out_host = Test::dot<f32, f32, f32>(VecY, VecX);

    error = false;
    for (usize bid = 0; bid < yb; ++bid) {
        auto a = out_device[bid];
        auto b = out_host[bid];
        if (std::abs(a - b) > 1e-3) {
            std::println("VecVec::dot: element mismatch at [{}]", b);
            std::println("CPU value: {} GPU value: {}", b, a);
            error = true; break;
        }
    }

    if (!error)
        std::println("VecVec::dot :: Correctness :: test passed");
    else
        std::println("VecVec::dot :: Correctness :: test failed");

    return 0;
}
