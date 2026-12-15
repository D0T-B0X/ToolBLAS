#include "../blas_types.hpp"

namespace toolBLAS
{

namespace VecVec 
{

/**
* @brief performs y = ax + y on the provided vectors
* 
* @tparam Ty 
* @tparam Tx 
* @tparam Ta 
* @param size number of elements to perform this op on
* @param y resultant vector
* @param inc_y offset for each operational index in y
* @param stride_y stride of vector y after one batch
* @param x second operand
* @param inc_x offset for each operational index in x
* @param stride_x stride of vector x after one batch
* @param a alpha multiplied to x
* @param batch_count 
* @return Tensor<Ty> 
*/
template <typename Ty, typename Tx, typename Ta>
void axpy(
    const i64 size,
    Tensor<Ty>& y, 
    const u32 inc_y,
    const u32 stride_y,
    const Tensor<Tx>& x,
    const u32 inc_x, 
    const u32 stride_x,
    const Ta a,
    const u32 batch_count
);

} // namespace VecVec
} // namespace toolBLAS