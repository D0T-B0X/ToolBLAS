#include "../../vecvec/axpy.hpp"
#include "../../vecvec/copy.hpp"
#include "../helper.hpp"

#ifdef BLAS_TIMING
int main(int argc, char* argv[]) {
    auto [xa, ya, xb, yb] = Test::parse_args(argc, argv);

    auto data_y = Test::read_data<f32>("tests/float_dummy_a.bin", {xa, ya});
    auto data_x = Test::read_data<f32>("tests/float_dummy_b.bin", {xb, yb});

    auto VecY = Tensor<f32>::from_host(data_y, {xa, ya});
    auto VecX = Tensor<f32>::from_host(data_x, {xb, yb});

    std::free(data_y);
    std::free(data_x);

    auto HostVecX = VecY.clone().to_host();
    auto HostVecY = VecX.clone().to_host();

    // --- kernel benchmarks ---
    VecVec::axpy<f32, f32, f32>(VecY.shape()[0], 
        VecY, 1, static_cast<u32>(VecY.strides()[0]), 
        VecX, 1, static_cast<u32>(VecX.strides()[0]),
        1.0f, static_cast<u32>(yb));

    VecVec::copy<f32, f32>(VecY.shape()[0],
        VecY, 1, static_cast<u32>(VecY.strides()[0]),
        VecX, 1, static_cast<u32>(VecX.strides()[0]),
        static_cast<u32>(yb));
        
    std::println("VecVec :: Timing :: all tests passed");
    return 0;
}
#else 
#include <print>
int main() {
    std::println("Recompile with flag 'BLAS_TIMING' to use this test");
    return 0;
}
#endif
