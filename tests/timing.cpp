/**
 * @file timing.cpp
 * @brief This is a simple execution of the GPU kernel, to actually verify timing you 
 *        must build your CMake build directory with the flag SGEMM_TIMING like so:
 *        cmake -S . -B build -DSGEMM_TIMING=ON
 * 
 */

#include "../sgemm/sgemm.hpp"
#include "helper.hpp"

#include <initializer_list>

using namespace toolBLAS;

int main(int argc, char* argv[]) {
    auto [X, Y] = Test::parse_args(argc, argv);

    auto data_a = Test::read_data<float>("tests/float_dummy_a.bin", {Y, X});
    auto data_b = Test::read_data<float>("tests/float_dummy_b.bin", {Y, X});

    auto MatA = Tensor<float>::from_host(data_a, {Y, X});
    auto MatB = Tensor<float>::from_host(data_b, {Y, X});
    auto HostMatA = MatA.clone().to_host();
    auto HostMatB = MatB.clone().to_host();

    auto MatC = SGEMM::s_matmul(MatA, MatB).to_host();

    std::free(data_a);
    std::free(data_b);

    return 0;
}