/**
 * @file execution.cpp
 * @brief Simple execution test to verify no runtime errors in the kernel 
 * 
 */

#include "../../matmat/sgemm.hpp"
#include "../helper.hpp"

using namespace toolBLAS;

int main(int argc, char* argv[]) {
    auto [XA, YA, XB, YB] = Test::parse_args(argc, argv);

    auto test_mat_a = Test::read_data<f32>("tests/float_dummy_a.bin", {XA, YA});
    auto test_mat_b = Test::read_data<f32>("tests/float_dummy_b.bin", {XB, YB});

    std::free(test_mat_a);
    std::free(test_mat_b);

    auto MatA = Tensor<f32>::from_host(test_mat_a, {XA, YA});
    auto MatB = Tensor<f32>::from_host(test_mat_b, {XB, YB});

    auto MatC = MatMat::sgemm(MatA, MatB);

    std::println("MatMat::sgemm :: Execution :: Test passed");
    return 0;
}