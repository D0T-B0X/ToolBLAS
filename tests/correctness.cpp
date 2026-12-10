#include "../sgemm/sgemm.hpp"
#include "helper.hpp"

#include <print>
#include <cmath>

using namespace toolBLAS;

int main(int argc, char* argv[]) {
    auto [X, Y] = Test::parse_args(argc, argv);

    auto data_a = Test::read_data<float>("tests/float_dummy_a.bin", {Y, X});
    auto data_b = Test::read_data<float>("tests/float_dummy_b.bin", {Y, X});

    auto MatA = Tensor<float>::from_host(data_a, {Y, X});
    auto MatB = Tensor<float>::from_host(data_b, {Y, X});
    auto HostMatA = MatA.clone().to_host();
    auto HostMatB = MatB.clone().to_host();

    auto TestC = Test::matmul<float>(HostMatA, HostMatB);
    auto MatC = SGEMM::s_matmul(MatA, MatB).to_host();

    // value verification
    bool error = false;
    for (int64_t i = 0; i < Y; ++i) {
        error = false;
        for (int64_t j = 0; j < X; ++j) {
            std::size_t index = i*X + j;
            float a = TestC[index]; float b = MatC.data()[index];
            if (std::abs(a - b) > 1e-3f) { // 3 decimal spaces error permitted
                std::println(
                    "Test failed :: Correctness :: value mismatch at index [{}][{}]", i, j);
                error = true; break; // breaking so all memory is freed properly
            }
        }
        if (error) break;
    }

    if (!error)
        std::println("Test Passed :: Correctness :: all values are equal");

    std::free(data_a);
    std::free(data_b);
    std::free(TestC);

    return 0;
}