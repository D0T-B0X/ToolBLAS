/**
 * @file timing.cpp
 * @brief This is a simple execution of the GPU kernel, to actually verify timing you 
 *        must build your CMake build directory with the flag BLAS_TIMING like so:
 *        cmake -S . -B build -DBLAS_TIMING=ON
 * 
 */

#include "../../matmat/sgemm.hpp"
#include "../helper.hpp"

using namespace toolBLAS;

#ifdef BLAS_TIMING
#include <initializer_list>
int main(int argc, char* argv[]) {
    auto [XA, YA, XB, YB] = Test::parse_args(argc, argv);

    auto data_a = Test::read_data<f32>("tests/float_dummy_a.bin", {XA, YA});
    auto data_b = Test::read_data<f32>("tests/float_dummy_b.bin", {XB, YB});

    auto MatA = Tensor<f32>::from_host(data_a, {XA, YA});
    auto MatB = Tensor<f32>::from_host(data_b, {XB, YB});
    auto HostMatA = MatA.clone().to_host();
    auto HostMatB = MatB.clone().to_host();

    auto MatC = MatMat::sgemm(MatA, MatB).to_host();

    auto C = MatMat::rocblas_matmul(MatA, MatB).to_host();

    std::free(data_a);
    std::free(data_b);

    return 0;
}
#else 
#include <print>
int main() {
    std::println("Set the 'BLAS_TIMING' flag to use this test");
}
#endif
