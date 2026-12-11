/**
 * @file correctness.cpp
 * @brief Verification test to ensure matrix multiplication results from 
 *        the kernel are correct 
 * 
 */

#include "../sgemm/sgemm.hpp"
#include "helper.hpp"

#include <print>
#include <cmath>

using namespace toolBLAS;

int main(int argc, char* argv[]) {
    auto [XA, YA, XB, YB] = Test::parse_args(argc, argv);

    auto data_a = Test::read_data<float>("tests/float_dummy_a.bin", {XA, YA});
    auto data_b = Test::read_data<float>("tests/float_dummy_b.bin", {XB, YB});

    auto MatA = Tensor<float>::from_host(data_a, {XA, YA});
    auto MatB = Tensor<float>::from_host(data_b, {XB, YB});
    auto HostMatA = MatA.clone().to_host();
    auto HostMatB = MatB.clone().to_host();

    auto TestC = Test::matmul<float>(HostMatA, HostMatB);
    auto MatC = SGEMM::sgemm(MatA, MatB).to_host();

    // value verification
    bool error = false;
    for (int64_t i = 0; i < YB; ++i) {
        error = false;
        for (int64_t j = 0; j < XA; ++j) {
            std::size_t index = i*XA + j;
            float a = TestC.data()[index]; float b = MatC.data()[index];
            if (std::abs(a - b) > 1e-3f) { // 3 decimal spaces error permitted
                std::println(
                    "Test failed :: Correctness :: value mismatch at index [{}][{}]", i, j);
                std::println("CPU value: {} GPU value: {}", a, b);
                error = true; break; // breaking so all memory is freed properly
            }
        }
        if (error) break;
    }

    if (!error)
        std::println("Test Passed :: Correctness :: all values are equal");

    std::free(data_a);
    std::free(data_b);

    return 0;
}