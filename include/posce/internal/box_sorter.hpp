#pragma once

#include <cstdint>
#include <numeric>
#include <vector>
#include <cuda_runtime.h>
#include <cub/device/device_radix_sort.cuh>
#include "cuda_box_array.hpp"

namespace posce
{

namespace internal
{

/**
 * \brief Reorders box coordinates from \p src into \p dst according to sorted indices
 *
 * Each thread gathers one box's SoA coordinates from `src[idx_out[tid]]` into
 * `dst[tid]`. The corresponding `parent_lb` entries are written directly by
 * `cub::DeviceRadixSort::SortPairs`.
 *
 * @param[in] src Source box array
 * @param[out] dst Destination box array
 * @param[in] idx_out Permutation array mapping destination index to source index
 * @param[in] n Number of boxes to gather
 */
__global__ void gather_box_coords_kernel(BoxArray src,
                                         BoxArray dst,
                                         const uint32_t* idx_out,
                                         uint32_t n)
{
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n)
    {
        return;
    }

    uint32_t src_idx = idx_out[tid];
    for (int d = 0; d < src.dim; ++d)
    {
        dst.coords[static_cast<size_t>(d) * dst.capacity + tid] =
            src.coords[static_cast<size_t>(d) * src.capacity + src_idx];
    }
}

/**
 * \brief Sorts a device-side CudaBoxArray in ascending order of \c parent_lb
 *
 * Uses `cub::DeviceRadixSort::SortPairs` on `(parent_lb, index)` pairs followed
 * by a single SoA gather pass into the spare ping-pong buffer. All scratch
 * buffers are allocated once at construction for up to \c capacity boxes.
 */
class BoxSorter
{
public:
    /**
     * \brief Allocates CUB scratch and index buffers for sorting up to \p capacity boxes
     * @param[in] capacity Maximum number of boxes to sort (typically `2 * W`)
     * @param[in] block_size CUDA thread block size for the gather kernel
     * @throw std::runtime_error if any CUDA call or allocation fails
     */
    BoxSorter(uint32_t capacity, uint32_t block_size = 256u)
        : mBlockSize(block_size),
          mIdxIn(capacity),
          mIdxOut(capacity),
          mTempBytes(query_temp_bytes(capacity)),
          mTemp(mTempBytes > 0 ? mTempBytes : 1u)
    {
        std::vector<uint32_t> iota(capacity);
        std::iota(iota.begin(), iota.end(), 0u);
        mIdxIn.to_device(iota.data(), iota.size());
    }

    BoxSorter(const BoxSorter&) = delete;
    BoxSorter& operator=(const BoxSorter&) = delete;

    /**
     * \brief Sorts the first \p n boxes of \p src into \p dst by ascending \c parent_lb
     *
     * \note \p src and \p dst must not alias.
     * @param[in] src Input box array containing \p n unsorted boxes
     * @param[out] dst Output box array receiving \p n sorted boxes
     * @param[in] n Number of boxes to sort (`n <= capacity`)
     * @throw std::runtime_error if any CUDA call fails
     */
    void sort(const CudaBoxArray* src, CudaBoxArray* dst, uint32_t n)
    {
        size_t temp_bytes = mTempBytes;
        cuda_check(cub::DeviceRadixSort::SortPairs(
            mTemp(), temp_bytes,
            src->parent_lb, dst->parent_lb,
            mIdxIn(), mIdxOut(),
            static_cast<int>(n)));

        uint32_t grid = (n + mBlockSize - 1u) / mBlockSize;
        gather_box_coords_kernel<<<grid, mBlockSize>>>(
            src->view(), dst->view(), mIdxOut(), n);
        cuda_check(cudaGetLastError());
    }

private:
    static size_t query_temp_bytes(uint32_t capacity)
    {
        size_t bytes = 0;
        cuda_check(cub::DeviceRadixSort::SortPairs(
            nullptr, bytes,
            static_cast<const float*>(nullptr), static_cast<float*>(nullptr),
            static_cast<const uint32_t*>(nullptr), static_cast<uint32_t*>(nullptr),
            static_cast<int>(capacity)));
        return bytes;
    }

    uint32_t             mBlockSize; ///< Thread block size for gather kernel
    CudaBuffer<uint32_t> mIdxIn;     ///< Constant identity permutation [0, capacity)
    CudaBuffer<uint32_t> mIdxOut;    ///< Sorted index permutation output
    size_t               mTempBytes; ///< Required CUB temporary storage size in bytes
    CudaBuffer<uint8_t>  mTemp;      ///< CUB temporary storage buffer
};

} // namespace internal

} // namespace posce
