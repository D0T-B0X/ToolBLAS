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
    i64 RA = 128;
    i64 CA = 128;
    i64 RB = 128;
    i64 CB = 128;
};

static bool parse_int64(std::string_view str, i64& out) {
    auto [ptr, ec] = std::from_chars(str.data(), str.data() + str.size(), out);
    return ec == std::errc{} && ptr == str.data() + str.size() && out > 0;
}

static Config parse_args(int argc, char* argv[]) {
    Config cfg;
    std::span<char*> args(argv, static_cast<std::size_t>(argc));

    std::print("Testing for dimensions: ");
    for (std::size_t i = 1; i < args.size(); ++i) {
        std::string_view arg = args[i];

        if ((arg == "-ra" || arg == "--ra") && i + 1 < args.size()) {
            if (!parse_int64(args[++i], cfg.RA)) {
                std::println(stderr, "Invalid value for RA: {}", args[i]);
                std::exit(1);
            }
            std::print("r_a: {} ", cfg.RA);
        } else if ((arg == "-ca" || arg == "--ca") && i + 1 < args.size()) {
            if (!parse_int64(args[++i], cfg.CA)) {
                std::println(stderr, "Invalid value for CA: {}", args[i]);
                std::exit(1);
            }
            std::print("c_a: {} ", cfg.CA);
        } else if ((arg == "-rb" || arg == "--rb") && i + 1 < args.size()) {
            if (!parse_int64(args[++i], cfg.RB)) {
                std::println(stderr, "Invalid value for RB: {}", args[i]);
                std::exit(1);
            }
            std::print("r_b: {} ", cfg.RB);
        } else if ((arg == "-cb" || arg == "--cb") && i + 1 < args.size()) {
            if (!parse_int64(args[++i], cfg.CB)) {
                std::println(stderr, "Invalid value for CB: {}", args[i]);
                std::exit(1);
            }
            std::print("c_b: {} ", cfg.CB);
        } else if (arg == "-h" || arg == "--help") {
            std::println("Usage: {} [-xa <int>] [-ya <int>] [-xb <int>] [-yb <int>]", args[0]);
            std::exit(0);
        } else {
            std::println(stderr, "Unknown argument: {}\nUsage: {} [-xa <int>] [-ya <int>] [-xb <int>] [-yb <int>]", arg, args[0]);
            std::exit(1);
        }
    }

    std::println("");
    return cfg;
}

// generate a random floats matrix for a given shape
template <typename T>
static T* generate_dummy_matrix(const std::initializer_list<const i64> shape) {
    auto sh = std::span<const i64>(shape.begin(), shape.end());
    if (sh.size() != 2) 
        throw std::logic_error("generate_dummy_matrix: input shape must be for a matrix");
    if (sh[0] < 0 || sh[1] < 0)
        throw std::logic_error("generate_dummy_matrix: invalid matrix dimensions");

    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<f32> dist(-1.0f, 1.0f);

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
static Tensor<f32> matmul(const Tensor<T>& MatA, const Tensor<T>& MatB) {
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

    const i64 M = MatA.shape()[0];
    const i64 N = MatB.shape()[1];
    const i64 K = MatA.shape()[1];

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

// computes the correct value for all axpy positions
template <typename Ty, typename Tx, typename Ta>
static void axpy(const i64 size,
                Tensor<Ty>& y, const u32 inc_y, const u32 stride_y,
                const Tensor<Tx>& x, const u32 inc_x, const u32 stride_x,
                const Ta a, const u32 batch_count) 
{
    i64 access_y = batch_count * static_cast<i64>(stride_y);
    i64 access_x = batch_count * static_cast<i64>(stride_x);
    if (access_y >= y.numel() || access_x >= x.numel())
        throw std::runtime_error(
            "Test::axpy: input size overflows tensor length");
    if (y.ndim() > 2 || x.ndim() > 2) 
        throw std::runtime_error(
            "Test::axpy: expected vectors or matrices as input");
    if (y.strides()[0] * inc_y >= size || x.strides()[0] * inc_x >= size)
        throw std::runtime_error(
            "Test::axpy: input size overflows tensor length");
    if (y.device() != Device::CPU || x.device() != Device::CPU)
        throw std::logic_error(
            "Test::axpy: expected CPU tensors");

    for (u32 b = 0; b < batch_count; ++b) {        
        for (i64 i = 0; i < size; ++i) {
            i64 idx_y = (b * stride_y) + (i * inc_y);
            i64 idx_x = (b * stride_x) + (i * inc_x);

            y.data()[idx_y] += static_cast<Ty>(a * x.data()[idx_x]);
        }
    }
}

template <typename Y, typename X, typename O>
std::vector<O> dot(const Tensor<Y>& y, const Tensor<X>& x) {
    if (y.ndim() > 2 || x.ndim() > 2)
        throw std::runtime_error(
            "VecVec::dot: expected tensors of rank 1 or 2"); 
    if (y.device() != Device::GPU || x.device() != Device::GPU)
        throw std::logic_error(
            "VecVec::dot: expected tensors on device");

    std::vector<O> output(y.shape()[1]);
    for (usize i = 0; i < y.shape()[1]; ++i) {
        O sum = O(0);
        for(usize j = 0; j < y.shape()[0]; ++j) {
            output[i] += static_cast<O>(x.data()[i * x.strides()[0] + j] * y.data()[i * y.strides()[0] + j]);
        }
    }

    return output;
}

// read data from given files and pass the pointer
template <typename T>
static T* read_data(std::string_view filename, std::initializer_list<const i64> shape) {
    static_assert(std::is_trivially_copyable_v<T>, "T must be trivially copyable");
    std::span<const i64> sh(shape.begin(), shape.end());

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