#include "../../vecvec/axpy.hpp"
#include "../../vecvec/copy.hpp"
#include "../../vecvec/dot.hpp"
#include "../helper.hpp"

#ifdef BLAS_TIMING
int main(int argc, char* argv[]) {
    auto [ra, ca, rb, cb] = Test::parse_args(argc, argv);

    auto data_y = Test::read_data<f32>("tests/float_dummy_a.bin", {ra, ca});
    auto data_x = Test::read_data<f32>("tests/float_dummy_b.bin", {rb, cb});

    auto VecY = Tensor<f32>::from_host(data_y, {ra, ca});
    auto VecX = Tensor<f32>::from_host(data_x, {rb, cb});

    std::free(data_y);
    std::free(data_x);

    auto HostVecX = VecY.clone().to_host();
    auto HostVecY = VecX.clone().to_host();

    // --- kernel benchmarks ---
    VecVec::axpy<f32, f32, f32>(VecY.shape()[1], 
        VecY, 1, static_cast<u32>(VecY.strides()[0]), 
        VecX, 1, static_cast<u32>(VecX.strides()[0]),
        1.0f, static_cast<u32>(VecY.shape()[0]));

    VecVec::copy<f32, f32>(VecY.shape()[1],
        VecY, 1, static_cast<u32>(VecY.strides()[0]),
        VecX, 1, static_cast<u32>(VecX.strides()[0]),
        static_cast<u32>(VecY.shape()[0]));

    auto _ = VecVec::dot<f32, f32, f32>(VecY.shape()[0], 
        VecY, 0, 1, static_cast<u32>(VecY.strides()[0]),
        VecX, 0, 1, static_cast<u32>(VecX.strides()[0]), cb);
        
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
