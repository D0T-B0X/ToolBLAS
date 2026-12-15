/**
 * @file correctness.cpp
 * @brief Verification test to ensure matrix multiplication results from 
 *        the kernel are correct 
 * 
 */

#include "../../matmat/sgemm.hpp"
#include "../helper.hpp"

#include <print>
#include <cmath>

using namespace toolBLAS;

int main(int argc, char* argv[]) {
    auto [XA, YA, XB, YB] = Test::parse_args(argc, argv);

    auto data_a = Test::read_data<f32>("tests/float_dummy_a.bin", {XA, YA});
    auto data_b = Test::read_data<f32>("tests/float_dummy_b.bin", {XB, YB});

    auto MatA = Tensor<f32>::from_host(data_a, {XA, YA});
    auto MatB = Tensor<f32>::from_host(data_b, {XB, YB});

    std::free(data_a);
    std::free(data_b);

    auto HostMatA = MatA.clone().to_host();
    auto HostMatB = MatB.clone().to_host();

    auto TestC = Test::matmul<f32>(HostMatA, HostMatB);
    auto MatC = MatMat::sgemm(MatA, MatB).to_host();

    // value verification
    bool error = false;
    for (i64 i = 0; i < YB; ++i) {
        error = false;
        for (i64 j = 0; j < XA; ++j) {
            std::size_t index = i*XA + j;
            f32 a = TestC.data()[index]; f32 b = MatC.data()[index];
            if (std::abs(a - b) > 1e-3f) { // 3 decimal spaces error permitted
                std::println(
                    "MatMat::sgemm :: Correctness :: value mismatch at index [{}][{}]", i, j);
                std::println("CPU value: {} GPU value: {}", a, b);
                error = true; break; // breaking so all memory is freed properly
            }
        }
        if (error) break;
    }

    if (!error)
        std::println("MatMat::sgemm :: Correctness :: Test passed");
    else
        std::println("MatMat::sgemm :: Correctness :: Test failed");
    
    return 0;
}