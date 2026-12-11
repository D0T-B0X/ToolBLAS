#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <string_view>
#include <type_traits>
#include <random>
#include <print>

#include "../blas_types.hpp"

using namespace toolBLAS;

namespace Test
{

// Argument Parser
struct Config {
    i64 XA = 128;
    i64 YA = 128;
    i64 XB = 128;
    i64 YB = 128;
};

static bool parse_int64(std::string_view str, int64_t& out) {
    auto [ptr, ec] = std::from_chars(str.data(), str.data() + str.size(), out);
    return ec == std::errc{} && ptr == str.data() + str.size() && out > 0;
}

static Config parse_args(int argc, char* argv[]) {
    Config cfg;
    std::span<char*> args(argv, static_cast<std::size_t>(argc));

    for (std::size_t i = 1; i < args.size(); ++i) {
        std::string_view arg = args[i];

        if ((arg == "-x" || arg == "--x") && i + 2 < args.size()) {
            if (!parse_int64(args[++i], cfg.XA)) {
                std::println(stderr, "Invalid value for X: {}", args[i]);
                std::exit(1);
            }

            if (!parse_int64(args[++i], cfg.XB)) {
                std::println(stderr, "Invalid value for X: {}", args[i]);
                std::exit(1);
            }
        } else if ((arg == "-y" || arg == "--y") && i + 1 < args.size()) {
            if (!parse_int64(args[++i], cfg.YA)) {
                std::println(stderr, "Invalid value for Y: {}", args[i]);
                std::exit(1);
            }

            if (!parse_int64(args[++i], cfg.YB)) {
                std::println(stderr, "Invalid value for Y: {}", args[i]);
                std::exit(1);
            }
        } else if (arg == "-h" || arg == "--help") {
            std::println("Usage: {} [--x <int> <int>] [--y <int> <int>]", args[0]);
            std::exit(0);
        } else {
            std::println(stderr, "Unknown argument: {}\nUsage: {} [--x <int> <int>] [--y <int> <int>]", arg, args[0]);
            std::exit(1);
        }
    }

    std::println("Testing with dimensions x_a: {} y_a: {} x_b: {} y_b: {}", cfg.XA, cfg.YA, cfg.XB, cfg.YB);
    return cfg;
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
static Tensor<float> matmul(const Tensor<T>& MatA, const Tensor<T>& MatB) {
    // verify multiplication requirements
    if (MatA.ndim() != 2 || MatB.ndim() != 2) 
        throw std::runtime_error(
            "Test::matmul: expected matrices as input");
    if (MatA.shape()[1] != MatB.shape()[0]) 
        throw std::runtime_error(
            "Test::matmul: invalid dimensions for matrix multiplication");
    if (MatA.device() != Device::CPU || MatB.device() != Device::CPU) 
        throw std::runtime_error(
            "Test::matmul: expected matrices on CPU");

    const int64_t M = MatA.shape()[0];
    const int64_t N = MatB.shape()[1];
    const int64_t K = MatA.shape()[1];

    auto mat = Tensor<T>::from_host(static_cast<T*>(calloc(M*N, sizeof(T))), {M, N}).to_host();
    for (std::size_t i = 0; i < M; ++i) {
        for (std::size_t k = 0; k < K; ++k) {
            const T a = MatA.data()[i*K + k];
            for (std::size_t j = 0; j < N; ++j) {
                mat.data()[i*N + j] += a * MatB.data()[k*N + j];
            }
        }
    }

    return mat;
}

// read data from given files and pass the pointer
template <typename T>
static T* read_data(std::string_view filename, std::initializer_list<const int64_t> shape) {
    static_assert(std::is_trivially_copyable_v<T>, "T must be trivially copyable");
    std::span<const int64_t> sh(shape.begin(), shape.end());

    std::size_t count = 1;
    for (int i = 0; i < sh.size(); ++i) {
        count *= sh[i];
    }
    std::size_t bytes = count * sizeof(T);

    std::ifstream file(std::filesystem::path(filename), std::ios::binary | std::ios::ate);
    if (!file) {
        std::cerr << "Test::read_data: Failed to open test cases\n";
        return nullptr;
    }

    std::streamsize size = file.tellg();
    if (size <= 0 || size % sizeof(T) != 0 || size < bytes) {
        std::cerr << "Test::read_data: Invalid or empty file size\n";
        return nullptr;
    }

    file.seekg(0, std::ios::beg);

    T* numbers = static_cast<T*>(malloc(bytes));
    if (!numbers) {
        std::cerr << "Test::read_data: memory allocation failed\n";
        return nullptr;
    }
    if (!file.read(reinterpret_cast<char*>(numbers), bytes)) {
        std::cerr << "Test::read_data: data load failed\n";
        return nullptr;
    }

    return numbers;
}

} // namespace Test