#include "../sgemm/sgemm.hpp"
#include "test_loader.hpp"

#include <initializer_list>
#include <stdexcept>
#include <random>
#include <print>
#include <cmath>

using namespace toolBLAS;

static inline constexpr int64_t X = 4096; 
static inline constexpr int64_t Y = 4096; 

template <typename T>
static T* generate_dummy_matrix(const std::initializer_list<const int64_t> shape);
template <typename T>
static T* matmul(const Tensor<T>& MatA, const Tensor<T>& MatB);

int main() {
    auto data_a = Test::read_data<float>("tests/float_dummy_a.bin", {Y, X});
    auto data_b = Test::read_data<float>("tests/float_dummy_b.bin", {Y, X});

    auto MatA = Tensor<float>::from_host(data_a, {Y, X});
    auto MatB = Tensor<float>::from_host(data_b, {Y, X});
    auto HostMatA = MatA.clone().to_host();
    auto HostMatB = MatB.clone().to_host();

    auto TestC = matmul<float>(HostMatA, HostMatB);
    auto MatC = SGEMM::s_matmul(MatA, MatB).to_host();

    // value verification
    bool error = false;
    for (std::size_t i = 0; i < Y; ++i) {
        error = false;
        for (std::size_t j = 0; j < X; ++j) {
            std::size_t index = i*X + j;
            float a = TestC[index]; float b = MatC.data()[index];
            if (std::abs(a - b) > 1e-3f) { // 3 decimal spaces error permitted
                std::println(
                    "Test failed :: Correctness and Timing :: value mismatch at index [{}][{}]", i, j);
                error = true; break; // breaking so all memory is freed properly
            }
        }
        if (error) break;
    }

    std::free(data_a);
    std::free(data_b);
    std::free(TestC);

    if (!error)
        std::println("Test Passed :: Correctness and Timing :: all values are equal");
    return 0;
}

// generate a random floats matrix for a given shape
template <typename T>
static T* generate_dummy_matrix(const std::initializer_list<const int64_t> shape) {
    auto sh = std::span<const int64_t>(shape.begin(), shape.end());
    if (sh.size() != 2) 
        throw std::logic_error("generate_dummy_matrix: input shape must be for a matrix");
    if (sh[0] < 0 || sh[1] < 0)
        throw std::logic_error("generate_dummy_matrix: invalid matrix dimensions");

    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::size_t bytes = sh[0]*sh[1]*sizeof(T);
    T* mat = static_cast<T*>(malloc(bytes));
    if (!mat && bytes > 0)
        throw std::runtime_error("generate_dummy_matrix: matrix space allocation failed");
    for (std::size_t i = 0; i < sh[0]; ++i) {
        for (std::size_t j = 0; j < sh[1]; ++j) {
            mat[i*sh[1] + j] = dist(gen);
        }
    }

    return mat;
}

// CPU based matmul for verification against the GPU result
template <typename T>
static T* matmul(const Tensor<T>& MatA, const Tensor<T>& MatB) {
    // verify multiplication requirements
    if (MatA.ndim() != 2 || MatB.ndim() != 2) 
        throw std::runtime_error(
            "SGEMM::s_matmul_float: expected matrices as input");
    if (MatA.shape()[1] != MatB.shape()[0]) 
        throw std::runtime_error(
            "SGEMM::s_matmul_float: invalid dimensions for matrix multiplication");
    if (MatA.device() != Device::CPU || MatB.device() != Device::CPU) 
        throw std::runtime_error(
            "SGEMM::s_matmul_float: expected matrices on CPU");

    const int64_t M = MatA.shape()[0];
    const int64_t N = MatB.shape()[1];
    const int64_t K = MatA.shape()[1];

    std::size_t bytes = M*N*sizeof(T);
    T* mat = static_cast<T*>(malloc(bytes));
    if (!mat && bytes > 0)
        throw std::runtime_error("matmul: matrix space allocation failed");
    for (std::size_t i = 0; i < M; ++i) {
        for (std::size_t k = 0; k < K; ++k) {
            const T a = MatA.data()[i*K + k];
            for (std::size_t j = 0; j < N; ++j) {
                mat[i*N + j] += a * MatB.data()[k*N + j];
            }
        }
    }

    return mat;
}