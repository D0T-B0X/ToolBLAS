#pragma once

#include <initializer_list>
#include <stdexcept>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <vector>
#include <span>

#include <hip/hip_runtime.h>

#define HIP_CHECK(cmd)                                                                                      \
    do {                                                                                                    \
        hipError_t err = cmd;                                                                               \
        if (err != hipSuccess) {                                                                            \
            std::fprintf(stderr, "HIP Error: %s at %s: %d\n", hipGetErrorString(err), __FILE__, __LINE__);  \
            std::abort();                                                                                   \
        }                                                                                                   \
    } while(false)

namespace toolBLAS 
{

using u64 = uint64_t;
using u32 = uint64_t;
using i64 = int64_t;
using i32 = int32_t;

enum class DType : uint8_t { F32 = 0, F64 = 1, U32 = 2, U64 = 3 };
enum class Device : uint8_t { CPU, GPU };

template <typename T>
struct TensorView {
    T* data;
    int64_t shape[4];
    int64_t strides[4];
    int64_t numel;
    int64_t ndim;
    bool contiguous;
};

template <typename T> inline constexpr bool unsupported_type = false;
template <typename T> struct dtype_of { static_assert(unsupported_type<T>, "unsupported type"); };
// supported dtypes  
template<> struct dtype_of<float> { static constexpr DType value = DType::F32; };
template<> struct dtype_of<double> { static constexpr DType value = DType::F64; };
template<> struct dtype_of<uint32_t> { static constexpr DType value = DType::U32; };
template<> struct dtype_of<uint64_t> { static constexpr DType value = DType::U64; };

template <typename T>
class Tensor {
public:

    // we dont want a default constructor for the Tensor
    Tensor() = delete;

    // ---- Initializer -----------------------------

    /**
     * @brief Create an empty tensor
     * 
     * @param shape dimensions of the tensor
     * @param device the devive the tensor will live on
     * @return Tensor 
     */
    [[ nodiscard ]] static Tensor empty(std::span<const int64_t> shape, Device device)
    {
        std::vector<int64_t> dims(shape.begin(), shape.end());
        // size cannot be negative
        for (auto d : dims) 
            if (d < 0) throw std::invalid_argument("Tensor::empty: negative dimensions are invalid");

        int64_t numel = product(dims); // number of elements
        std::size_t bytes = static_cast<std::size_t>(numel) * sizeof(T);

        T* ptr = nullptr;
        switch (device) {
            case Device::GPU:
                HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&ptr), bytes));
                break;
            case Device::CPU:
                ptr = static_cast<T*>(std::malloc(bytes));
                if (!ptr && bytes > 0) throw std::bad_alloc();
                break;
            default:
                throw std::logic_error("Tensor::empty: Unhandled device");
        }

        std::vector<int64_t> strides(dims.size());
        int64_t s = 1;
        for (int64_t i = static_cast<int64_t>(dims.size()) - 1; i >= 0; --i) {
            strides[i] = s;
            s *= dims[i];
        }

        return Tensor(
            ptr, 
            std::move(dims), 
            std::move(strides), 
            device, 
            /* owned */ true, 
            /* contiguous */ true
        );
    }

    /**
     * @brief Create an empty tensor
     * 
     * @param shape dimensions of the tensor
     * @param device the devive the tensor will live on
     * @return Tensor 
     */    
    [[ nodiscard ]] static Tensor empty(std::initializer_list<const int64_t> shape, Device device) {
        return empty(std::span<const int64_t>(shape.begin(), shape.end()), device);
    } 

    /**
     * @brief Create a new tensor on the GPU using data from host
     * 
     * @param src Pointer to the source data
     * @param shape dimensions of the tensor
     * @return Tensor 
     */
    [[ nodiscard ]] static Tensor from_host(const T* src, std::span<const int64_t> shape) {

        // create an empty tensor and copy the data over
        Tensor out = Tensor::empty(shape, Device::GPU);
        HIP_CHECK(hipMemcpy(
            out.data_,
            src,
            sizeof(T) * static_cast<std::size_t>(out.numel_),
            hipMemcpyHostToDevice
        ));

        return out;
    }

    /**
     * @brief Create a new tensor on the GPU using data from host
     * 
     * @param src Pointer to the source data
     * @param shape dimensions of the tensor
     * @return Tensor 
     */
    [[ nodiscard ]] static Tensor from_host(const T* src, std::initializer_list<const int64_t> shape) {
        return from_host(src, std::span(shape.begin(), shape.end()));
    }

    /**
     * @brief returns a non owned tensor for device operations
     * 
     * @return TensorView<T> 
     */
    [[ nodiscard ]] const TensorView<T> view() const {
        if (ndim() > 4) throw std::runtime_error("Tensor::view: tensor rank cannot be over 4 for now");

        TensorView<T> v;
        v.data = this->data_;
        v.numel = this->numel_;
        v.contiguous = this->contiguous_;
        v.ndim = ndim();
        for (int i = 0; i < 4; ++i) {
            v.shape[i] = this->shape_[i];
            v.strides[i] = this->strides_[i];
        }
        return v;
    }

    /**
     * @brief Move a tensor from host to the device and free up host memory
     * 
     * @return Tensor 
     */
    [[ nodiscard ]] Tensor to_device() {
        // tensor is already on the GPU
        if (this->device_ == Device::GPU) return std::move(*this);
        if (!this->owned_) {
            throw std::logic_error("Tensor::to_device: cannot move a non owning tensor." 
                                        "Use clone() to copy the tensor first");
        }
        
        std::size_t bytes = sizeof(T) * this->numel_;
        // allocate memory for the tensor
        T* ptr = nullptr;
        HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&ptr), bytes));

        // move data to the device
        HIP_CHECK(hipMemcpy(
            reinterpret_cast<void*>(ptr), 
            reinterpret_cast<void*>(this->data_), 
            bytes, 
            hipMemcpyHostToDevice
        ));

        // free up memory on the host
        std::free(this->data_);
        this->data_ = ptr;

        // change the device type
        this->device_ = Device::GPU;
        return std::move(*this);
    }

    /**
     * @brief Move a tensor from the device to the host and free up device memory
     * 
     * @return Tensor 
     */
    [[ nodiscard ]] Tensor to_host() {
        // tensor is already on the host
        if (this->device_ == Device::CPU) return std::move(*this);
        if (!this->owned_) {
            throw std::logic_error("Tensor::to_host: cannot move a non-owned tensor."
                                        "Use clone() to copy the tensor first");
        }

        std::size_t bytes = sizeof(T) * this->numel_;
        T* ptr = static_cast<T*>(std::malloc(bytes));
        if (!ptr && bytes > 0) throw std::bad_alloc();

        HIP_CHECK(hipMemcpy(
            reinterpret_cast<void*>(ptr),
            reinterpret_cast<void*>(this->data_),
            bytes,
            hipMemcpyDeviceToHost
        ));

        HIP_CHECK(hipFree(this->data_));
        this->data_ = ptr;

        this->device_ = Device::CPU;
        return std::move(*this);
    }   

    /**
     * @brief 
     * 
     * @param d0 
     * @param d1 
     * @return Tensor 
     */
    [[ nodiscard ]] Tensor transpose(int64_t d0, int64_t d1) const {
        const int64_t nd = ndim();
        if (d0 < 0 || d0 >= nd || d1 < 0 || d1 >= nd) 
            throw std::out_of_range("Tensor::transpose: dimensions are out of range");

        if (d0 == d1) {
            return Tensor(this->data_, this->shape_, this->strides_,
                            this->device_, /* ownded */ false, this->contiguous_);
        }

        std::vector<int64_t> shape(this->shape_);
        std::vector<int64_t> strides(this->strides_);
        std::swap(shape[d0], shape[d1]);
        std::swap(strides[d0], strides[d1]);

        const bool is_contig = is_row_major(shape, strides);
        return Tensor(
            this->data_, 
            std::move(shape), 
            std::move(strides), 
            this->device_, 
            /* owned */ false, 
            /* contiguous */ is_contig
        );
    }   

    /**
     * @brief Clones the tensor which performs a deep copy of all of its members
     * 
     * @return Tensor 
     */
    [[ nodiscard ]] Tensor clone() const {
        std::size_t bytes = sizeof(T) * this->numel_;

        // allocate space and copy the data
        T* ptr;
        switch (this->device_) {
            case Device::GPU:
                HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&ptr), bytes));
                HIP_CHECK(hipMemcpy(
                    reinterpret_cast<void*>(ptr),
                    reinterpret_cast<void*>(this->data_),
                    bytes,
                    hipMemcpyDeviceToDevice
                ));
                break;
            case Device::CPU:
                ptr = static_cast<T*>(std::malloc(bytes));
                if (!ptr && bytes > 0) throw std::bad_alloc();
                std::memcpy(ptr, this->data_, bytes);
                break;
            default:
                throw std::logic_error("Tensor::clone: Unhandled device");
        }

        // The Tensor private ctor accepts the original strides and shape
        // as input which are copies as created since the function accepts
        // them by value and moves their ownership into a member of the clone
        // thus leaving the original untouched.
        return Tensor(ptr, this->shape_, this->strides_, this->device_, /* owned */ true, this->contiguous_);
    }

    // ---- Accessors -------------------------------
    T*                          data()                { return this->data_; }
    const T*                    data()          const { return this->data_; }

    const std::vector<int64_t>& shape()         const { return this->shape_; }
    const std::vector<int64_t>& strides()       const { return this->strides_; } // stored as row-major

    int64_t                     numel()         const { return this->numel_; }
    int64_t                     ndim()          const { return static_cast<int64_t>(this->shape_.size()); }

    static constexpr DType      dtype()               { return dtype_of<T>::value; }
    Device                      device()        const { return this->device_; }

    bool                        is_owned()      const { return this->owned_; }
    bool                        is_contiguous() const { return this->contiguous_; }

    // ---- Lifecycle ---------------------------------

    ~Tensor() {
        if (this->data_ && this->owned_) {

            // GPUs need hipFree to free up memory
            if (this->device_ == Device::GPU) {

                // TODO => Maybe log error
                hipError_t _ = hipFree(this->data_);
            } else {
                std::free(this->data_);
            }
        }
    }

    Tensor(Tensor&& src) noexcept 
      :  data_(src.data_), shape_(std::move(src.shape_)), 
         strides_(std::move(src.strides_)), numel_(src.numel_),
         device_(src.device_), owned_(src.owned_), contiguous_(src.contiguous_) 
    {
        src.data_ = nullptr; src.owned_ = false; src.numel_ = 0;
    }
    
    Tensor& operator=(Tensor&& src) noexcept {
        if (this == &src) return *this;
        if (data_ && owned_) {
            if (device_ == Device::GPU) hipFree(this->data_);
            else                        std::free(this->data_);
        }

        this->data_ = src.data_; this->shape_ = std::move(src.shape_); 
        this->strides_ = std::move(src.strides_); this->device_ = src.device_; 
        this->owned_ = src.owned_; this->numel_ = src.numel_; this->contiguous_ = src.contiguous_;

        src.data_ = nullptr; src.owned_ = false; src.numel_ = 0;
        return *this;
    }

    // no copies
    Tensor(const Tensor&) = delete;
    Tensor& operator=(const Tensor&) = delete;

private:
    Tensor(T* data, std::vector<int64_t> shape, 
           std::vector<int64_t> strides, Device device, 
           bool owned, bool contiguous) 
      :  data_(data), shape_(std::move(shape)), strides_(std::move(strides)),
         device_(device), owned_(owned), contiguous_(contiguous) 
    {
        for ( auto d : this->shape_ ) {
            if ( d < 0 ) {
                if (owned) {
                    if (device == Device::GPU) hipError_t _ = hipFree(this->data_);
                    else                                      std::free(this->data_);
                }
                throw std::invalid_argument("Tensor: Invalid dimensions");
            }
        }
        this->numel_ = product(this->shape_);
    }

    // Tensor members
    T*                      data_;
    std::vector<int64_t>    shape_;
    std::vector<int64_t>    strides_;
    int64_t                 numel_;
    Device                  device_;
    bool                    owned_;
    bool                    contiguous_;

    // helper to evaluate _numel
    [[ nodiscard ]] static int64_t product(std::span<const int64_t> v) {
        int64_t p = 1; for (auto d : v) p*= d; return p;
    } 

    // helper to evaluate a tensor's order
    [[ nodiscard ]] static bool is_row_major(std::span<const int64_t> shape, 
                                            std::span<const int64_t> strides) {
        int64_t expect = 1;
        for (int64_t i = static_cast<int64_t>(shape.size()) - 1; i >= 0; --i) {
            if (strides[i] != expect) return false;
            expect *= shape[i];
        }

        return true;
    }
};

} // namespace toolBLAS