#include "../blas_types.hpp"

namespace toolBLAS
{

namespace VecVec
{

/**
 * @brief returns the scalar value of A dot B
 * 
 * @tparam Y 
 * @tparam X 
 * @tparam O 
 * @param size 
 * @param y first tensor
 * @param shifty initial offset for y
 * @param incy offset per step for y
 * @param stridey offset per batch increment for y
 * @param x second tensor
 * @param shiftx initial offset for x
 * @param incx offset per step for x
 * @param stridex offset per batch increment for x
 * @param batch_count 
 * @return O output that may be in a higher precision
 */
template <typename Y, typename X, typename O>
[[ nodiscard ]] std::vector<O> dot(const i64 size,
    const Tensor<Y>& y,
    const u32 shifty,
    const u32 incy,
    const u32 stridey,
    const Tensor<X>& x,
    const u32 shiftx,
    const u32 incx,
    const u32 stridex,
    const u32 batch_count
);

}
}