#pragma once

#include <cassert>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <cuda_runtime.h>

namespace posce
{

namespace internal
{

/**
 * \brief Check success of a CUDA API call and throw on failure
 * 
 * @param[in] err CUDA runtime status code from a CUDA API call
 * @param[in] msg Prefix string prepended to CUDA error string
 * @throws std::runtime_error if \p err != \c cudaSuccess
 */
inline void cuda_check(cudaError_t err, std::string msg = "CUDA Error: ")
{
    if (err != cudaSuccess)
    {
        throw std::runtime_error(std::string(msg) + cudaGetErrorString(err));
    }
}

/**
 * \brief Non-copyable RAII wrapper for device side buffer
 * 
 * Allocates \c n * sizeof(T) bytes on the active CUDA device upon
 * construction, and frees the allocation upon destruction.
 * 
 * \tparam T the type of the values stored in the buffer
 */
template <typename T>
class CudaBuffer
{
public:
    /** 
     * \brief Allocates a device buffer to hold \p n elements of type \p T
     * @param[in] n Number of elements of type \p T to allocate
     * @throws std::runtime_error if \c cudaMalloc fails
     */
    explicit CudaBuffer(size_t n) : mSize(n)
    {
        cuda_check( cudaMalloc((void**)&mPtr, n * sizeof(T)) );
    }

    /** 
     * \brief Destroy this CudaBuffer object
     * Releases the device side memory held by this object
     */
    ~CudaBuffer()
    {
        if (mPtr != nullptr)
        {
            cudaFree(mPtr);
            mPtr = nullptr;
        }
    }

    // do not provide a copy constructor or assignment operator
    CudaBuffer(const CudaBuffer&)            = delete;
    CudaBuffer& operator=(const CudaBuffer&) = delete;

    /**
     * \brief Accessor for the device memory pointer
     * @return Device pointer to the buffer
     */
    T* operator()() const
    {
        return mPtr;
    }

    /**
     * \brief Returns the capacity in elements of type \p T
     * @return Buffer capacity \c mSize
     */
    size_t size() const
    {
        return mSize;
    }

    /**
     * \brief Copy \p n elements from a host buffer to this device buffer
     * \warning Does not check for buffer overflow
     * @param[in] src host pointer to source buffer
     * @param[in] n number of elements to copy (default: 1)
     * @throws std::runtime_error if \c cudaMemcpy fails
     */
    void to_device(const T* src, size_t n = 1) const
    {
        assert(n <= mSize);
        cuda_check( cudaMemcpy(mPtr, src, n * sizeof(T), cudaMemcpyHostToDevice) );
    }

    /**
     * \brief Copy \p n elements from this device buffer to a host buffer
     * \warning Does not check for buffer overflow
     * @param[out] dst host pointer to destination buffer
     * @param[in] n number of elements to copy (default: 1)
     * @throws std::runtime_error if \c cudaMemcpy fails
     */
    void from_device(T* dst, size_t n = 1) const
    {
        assert(n <= mSize);
        cuda_check( cudaMemcpy(dst, mPtr, n * sizeof(T), cudaMemcpyDeviceToHost) );
    }

private:
    T*      mPtr  = nullptr; ///< Raw device pointer to allocated buffer
    size_t  mSize = 0;       ///< Capacity of buffer in elements of type \c T
};

} // namespace internal

} // namespace posce
