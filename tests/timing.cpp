/**
 * @file timing.cpp
 * @brief This is a simple execution of the GPU kernel, to actually verify timing you 
 *        must build your CMake build directory with the flag SGEMM_TIMING like so:
 *        cmake -S . -B build -DSGEMM_TIMING=ON
 * 
 */

#include "../sgemm/sgemm.hpp"
#include "helper.hpp"

using namespace toolBLAS;

#ifdef SGEMM_TIMING
#include <initializer_list>
int main(int argc, char* argv[]) {
    auto [XA, YA, XB, YB] = Test::parse_args(argc, argv);

    auto data_a = Test::read_data<float>("tests/float_dummy_a.bin", {XA, YA});
    auto data_b = Test::read_data<float>("tests/float_dummy_b.bin", {XB, YB});

    auto MatA = Tensor<float>::from_host(data_a, {XA, YA});
    auto MatB = Tensor<float>::from_host(data_b, {XB, YB});
    auto HostMatA = MatA.clone().to_host();
    auto HostMatB = MatB.clone().to_host();

    auto MatC = SGEMM::s_matmul(MatA, MatB).to_host();

    auto C = SGEMM::rocblas_matmul(MatA, MatB).to_host();

    std::free(data_a);
    std::free(data_b);

    return 0;
}
#else 
#include <print>
int main() {
    std::println("Set the 'SGEMM_TIMING' flag to use this test");
}
#endif
