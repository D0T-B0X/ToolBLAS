#include "../blas_types.hpp"

namespace toolBLAS
{

namespace SGEMM
{

/**
 * @brief multiplies two matrices
 * 
 * @tparam T 
 * @param mat_a first matrix input
 * @param mat_b second matrix input
 * @return Tensor<T> a tensor object with the result
 */
template <typename T>
Tensor<T> sgemm(const Tensor<T>& mat_a, const Tensor<T>& mat_b);

#ifdef SGEMM_TIMING
template <typename T>
Tensor<T> rocblas_matmul(const Tensor<T>& MatA, const Tensor<T>& MatB);
#endif

} // namespace SGEMM
} // namespace toolBLAS