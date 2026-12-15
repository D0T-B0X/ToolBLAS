#include "../../vecvec/axpy.hpp"
#include "../helper.hpp"

#include <cmath>

int main(int argc, char* argv[]) {
    auto [xa, ya, xb, yb] = Test::parse_args(argc, argv);

    auto data_a = Test::read_data<f32>("tests/float_dummy_a.bin", {xa, ya});
    auto data_b = Test::read_data<f32>("tests/float_dummy_b.bin", {xb, yb});

    auto VecY = Tensor<f32>::from_host(data_a, {xa, ya});
    auto VecX = Tensor<f32>::from_host(data_b, {xb, yb});

    // not needed anymore
    std::free(data_a);
    std::free(data_b);

    auto HostVecY = VecY.clone().to_host();
    auto HostVecX = VecX.clone().to_host();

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
    return 0;
}
