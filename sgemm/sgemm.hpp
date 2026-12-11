#include "../blas_types.hpp"

namespace toolBLAS
{

namespace SGEMM
{

/**
 * @brief 
 * 
 * @tparam T 
 * @param mat_a 
 * @param mat_b 
 * @return Tensor<T> 
 */
template <typename T>
Tensor<T> s_matmul(const Tensor<T>& mat_a, const Tensor<T>& mat_b);

/**
 * @brief 
 * 
 * @tparam T 
 * @param mat_a 
 * @param mat_b 
 * @param mat_c 
 * @return __global__ 
 */
template <typename T>
__global__ void s_matmul_device(TensorView<T> mat_a, TensorView<T> mat_b, TensorView<T> mat_c);

#ifdef SGEMM_TIMING
template <typename T>
Tensor<T> rocblas_matmul(const Tensor<T>& MatA, const Tensor<T>& MatB);
#endif

} // namespace SGEMM
} // namespace toolBLAS