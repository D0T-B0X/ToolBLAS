#include "../blas_types.hpp"

namespace toolBLAS
{

namespace VecVec
{

/**
 * @brief copy elements of x into y
 * 
 * @tparam Ty 
 * @tparam Tx 
 * @param size element count per vector
 * @param y dst vector
 * @param inc_y stride of y per vector
 * @param stride_y strides between each batch
 * @param x src vector
 * @param inc_x stride of x per vector
 * @param stride_x batch x stride
 * @param batch_count 
 */
template <typename Ty, typename Tx>
void copy(
    const i64 size,
    Tensor<Ty>& y, 
    const u32 inc_y,
    const u32 stride_y,
    const Tensor<Tx>& x,
    const u32 inc_x, 
    const u32 stride_x,
    const u32 batch_count
);

} // namespace VecVec
} // namespace toolBLAS