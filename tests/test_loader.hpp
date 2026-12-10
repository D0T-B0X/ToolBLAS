#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <string_view>
#include <type_traits>

namespace Test
{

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