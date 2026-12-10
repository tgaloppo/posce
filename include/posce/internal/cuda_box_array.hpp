#pragma once

#include <cmath>
#include <vector>
#include "solver.hpp"
#include "cuda_buffer.hpp"

namespace posce
{

namespace internal
{

/**
 * \brief Device side array holding \c 2*W \c{k}-dimensional boxes
 * 
 * The main solver kernel evaluates \c W boxes per wave, potentially
 * emitting 2*W boxes for the subsequent wave. The "BoxArray" structure
 * is a generic array structure holding the input / output boxes
 * for each evaluation wave. The CudaBoxArray wires a BoxArray
 * structure to device side buffer allocation, and provides methods for
 * transferring data between the device and the host.
 * 
 * See \ref{posce::internal::BoxArray} for additional details.
 * 
 */
class CudaBoxArray : public BoxArray
{
public:
    /**
     * \brief Allocates device buffers to hold 2 * \p W \p{k}-dimensional elements
     * @param[in] k The dimension of search space
     * @param[in] W The maximum number of boxes evaluated per evalutation wave
     * @throws std::runtime_error if any device allocation fails
     */
    CudaBoxArray(int k, uint32_t W)
        : mCount(1), 
          mCoords(2 * static_cast<size_t>(W) * k), 
          mParent(2 * static_cast<size_t>(W))
    {
        dim       = k;
        capacity  = 2 * W;
        coords    = mCoords();
        parent_lb = mParent();
        count     = mCount();
    }

    // remove copy constructor and assignment operator
    CudaBoxArray(const CudaBoxArray&) = delete;
    CudaBoxArray& operator=(const CudaBoxArray&) = delete;

    /**
     * \brief Returns a generic BoxArray view of this object
     * @return BoxArray with pointers to this object's device side buffers
     */
    BoxArray view() const
    {
        return *this;
    }

    /**
     * \brief Initialize first entry in this device side box array
     * 
     * Sets entry \c 0 of this device side box array to the box specified
     * by \p domain. This is performed at the beginning of the optimization
     * process, where the \p domain specifies the search space for the
     * optimization. Lower bound is initialized to -inf.
     * 
     * @param[in] domain Vector of intervals defining bounds on each coordinate
     * @throw std::runtime_error if \c cudaMemcpy fails
     */
    void initialize(const std::vector<interval32>& domain) const
    {
        const float NEG_INF  = -INFINITY;
        const uint32_t ONE   = 1u;
        
        for (size_t j = 0; j < domain.size(); j++)
        {
            cuda_check( cudaMemcpy(&coords[j * capacity], &domain[j], sizeof(interval32), cudaMemcpyHostToDevice) );
        }
        
        mParent.to_device(&NEG_INF);
        mCount.to_device(&ONE);        
    }

    /**
     * \brief Returns the number of valid boxes in the array
     * @return The number of valid boxes in the array
     * @throw std::runtime_error if \c cudaMemcpy fails
     */
    uint32_t get_count() const
    {
        uint32_t x;
        mCount.from_device(&x);
        return x;
    }

    /**
     * \brief Sets the number of valid boxes in the array to \p count
     * @throw std::runtime_error if \c cudaMemcpy fails
     */    
    void set_count(uint32_t count) const
    {
        mCount.to_device(&count);
    }

    /**
     * \brief Returns the midpoint of a box in this box array
     * \warning This method does not check array bounds
     * @param[in] box_id The index of the box for which to find the midpoint
     * @return A float vector of length \c dim representing to coordinate-wise midpoint of box[box_id]
     * @throw std::runtime_error if any \c cudaMemcpy fails
     */
    std::vector<float> get_box_midpoint(size_t box_id) const
    {
        std::vector<float> m(dim);

        interval32 tmp;
        for (int d = 0; d < dim; d++)
        {
            cuda_check( cudaMemcpy(&tmp, &coords[static_cast<size_t>(d) * capacity + box_id], sizeof(interval32), cudaMemcpyDeviceToHost) );
            m[d] = midpoint(tmp);
        }

        return m;
    }

    /**
     * \brief Copies \p n boxes from host memory to this device side buffer starting at location \p offset
     * 
     * The method only copies data into the buffer. The count is not updated, and must be managed
     * by the caller.
     * 
     * \warning Does not enforce any array boundary checks
     * \note Box arrays are stored in row-major order
     * @param[in] offset The device side box index at which to start copying
     * @param[in] n The number of boxes to transfer to the device
     * @param[in] lbound An array of associated parent lower bounds for each box being copied
     * @param[in] boxes A row-major array of >= \c n boxes to be copied from
     * @param[in] stride The number of columns in the host side \p boxes array
     * @throw std::runtime_error if any \c cudaMemcpy fails
     */
    void to_device(size_t offset, size_t n, const float* lbound, const interval32* boxes, size_t stride) const
    {
        for (size_t d = 0; d < static_cast<size_t>(dim); d++)
        {
            cuda_check( cudaMemcpy(coords + d * capacity + offset, 
                                   boxes + d * stride, 
                                   sizeof(interval32) * n, 
                                   cudaMemcpyHostToDevice) );
        }
        cuda_check( cudaMemcpy(parent_lb + offset, lbound, sizeof(float) * n, cudaMemcpyHostToDevice) );        
    }

    /**
     * \brief Copies \p n boxes starting at location \p offset from this device side buffer to host memory
     * \warning Does not enforce any array boundary checks
     * \note Box arrays are stored in row-major order
     * @param[in] offset The device side box index from which to start copying
     * @param[in] n The number of boxes to transfer to the host buffer
     * @param[out] lbound An array of associated parent lower bounds for each box being copied
     * @param[out] boxes A row-major array of >= \c n boxes to be copied to
     * @param[in] stride The number of columns in the host side \p boxes array
     * @throw std::runtime_error if any \c cudaMemcpy fails
     */    
    void from_device(size_t offset, size_t n, float* lbound, interval32* boxes, size_t stride) const
    {
        for (size_t d = 0; d < static_cast<size_t>(dim); d++)
        {
            cuda_check( cudaMemcpy(boxes + d * stride, 
                                   coords + d * capacity + offset, 
                                   n * sizeof(interval32), 
                                   cudaMemcpyDeviceToHost) );
        }
        cuda_check( cudaMemcpy(lbound, parent_lb + offset, n * sizeof(float), cudaMemcpyDeviceToHost));        
    }

private:
    CudaBuffer<uint32_t>   mCount;  ///< Device side buffer for count
    CudaBuffer<interval32> mCoords; ///< Device side buffer for box data
    CudaBuffer<float>      mParent; ///< Device side buffer for parent lower bounds
};

} // namespace internal

} // namespace posce
