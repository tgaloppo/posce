#pragma once

#include <array>
#include <cmath>
#include <functional>
#include <queue>
#include <vector>
#include "cuda_box_array.hpp"

namespace posce
{

namespace internal
{

/**
 * \brief Host side structure to hold a box and associated lower bound
 * 
 * Holds a candidate box and the parent lower bound. When the
 * number of candidate boxes from an evaluation wave exceeds the
 * maximum number of candidate boxes to be evaluated per wave,
 * the excess candidates are placed into a min-heap via this
 * structure.
 * 
 * @tparam MaxDim The dimension of the state space
 */
template<int MaxDim>
struct HostBox
{
    float lb;                               ///< parent lower bound
    std::array<interval32, MaxDim> coords;  ///< box coordinates

    /**
     * \brief Standard comparator for priority_queue
     * @param[in] other HostBox to be compared to
     * @return True if this object's lower bound is greater than \p other
     */
    bool operator>(const HostBox& other) const
    {
        return lb > other.lb;
    }
};

/**
 * \brief Manages overflow candidates from evaluation waves
 * 
 * Each evaluation pass can process a maximum of \c W candidate boxes,
 * and emit as many as 2 * \c W new candidates. When the emitted count
 * exceeds \c W, the excess candidates are stored in a min-heap backlog
 * on the host. When a wave has less than \c W candidates, the device
 * frontier is filled from the min-heap backlog, in order of parent
 * lowest bound. 
 * 
 * @tparam MaxDim Dimension of the state space
 */
template<int MaxDim>
class HostFrontier
{
public:
    /**
     * \brief Creates a min-heap backlog for \p _dim dimensional boxes
     * @param[in] _dim Dimension of the state space
     * @param[in] _W Maximum number of box evaluations per wave
     */
    HostFrontier(size_t _dim, size_t _W)
        : dim(_dim), W(_W), coords(dim * W), lbounds(W)
    {}

    /**
     * \brief Moves excess candidate boxes into the host side backlog
     * 
     * Excess candidates that cannot be processed in a single wave are
     * pushed into the backlog; candidates are only kept if their
     * potential bound is lower than the current best.
     * 
     * \note Should only be called when the wave produced > \c W candidates
     * @param[in] cur Pointer to CudaBoxArray of candidates emitted by evaluation wave
     * @param[in,out] n_total Total number of candidates produced by evaluation wave; set to W at end
     * @param[in] f_best Current minimum objective function evaluation
     * @param[in] cutoff_tol Current bound on feasible offset from f_best
     * @throw std::runtime_error if \c cudaMemcpy fails
     */
    void push(CudaBoxArray* cur, uint32_t& n_total, float f_best, float cutoff_tol)
    {
        size_t n_elem = static_cast<size_t>(n_total) - W;
        cur->from_device(W, n_elem, lbounds.data(), coords.data(), W);

        for (size_t k = 0; k < n_elem; k++)
        {
            if (!std::isfinite(f_best) || lbounds[k] <= f_best - cutoff_tol)
            {
                HostBox<MaxDim> hb;
                hb.lb = lbounds[k];
                for (size_t d = 0; d < dim; d++)
                {
                    hb.coords[d] = coords[d * W + k];
                }
                        
                heap.push(hb);
            }
        }

        n_total = static_cast<uint32_t>(W);
    }

    /**
     * \brief Moves backlog candidate boxes into the device side candidate pool
     * 
     * When a wave emits < \c W new candidates, the device side candidate pool is
     * kept full by refilling from the backlog. Backlog candidates are discarded
     * if the most recent wave has obsoleted their lower bound.
     * 
     * \note Should only be called when the wave produced < \c W candidates
     * @param[out] cur Pointer to CudaBoxArray of candidates to be evaluated for next wave
     * @param[in,out] n_total Total number of candidates produced by evaluation wave; updated to reflect number moved from backlog at end
     * @param[in] f_best Current minimum objective function evaluation
     * @param[in] cutoff_tol Current bound on feasible offset from f_best
     * @param[out] lb_popped The minimum lower bound popped from the backlog min-heap, or INFINITY if no candidates were popped
     * @throw std::runtime_error if \c cudaMemcpy fails
     */    
    void pop(CudaBoxArray* cur, uint32_t& n_total, float f_best, float cutoff_tol, float& lb_popped)
    {
        uint32_t k = 0;

        while (k < W - n_total && !heap.empty())
        {
            if (!std::isfinite(f_best) || heap.top().lb <= f_best - cutoff_tol)
            {
                for (size_t d = 0; d < dim; d++)
                {
                    coords.data()[d * W + k] = heap.top().coords[d];
                }
                lbounds.data()[k] = heap.top().lb;
                heap.pop();
                k += 1;
            }
            else
            {
                // top of heap is min, so no more heap entries
                // are viable
                heap = {};
                break;
            }
        }

        if (k > 0)
        {
            cur->to_device(n_total, k, lbounds.data(), coords.data(), W);
            n_total += k;
            lb_popped = lbounds[0];
        }
        else
        {
            lb_popped = INFINITY;
        }
    }

    /**
     * \brief Check if backlog is empty
     * @return True if min-heap is empty, false otherwise
     */
    bool empty() const
    {
        return heap.empty();
    }

    /**
     * \brief Returns the minimum parent lower bound in the backlog
     * @return Parent lower bound of element on top of heap, or INFINITY if the backlog is empty
     */
    float min_lb() const
    {
        return heap.empty() ? INFINITY : heap.top().lb;
    }

private:
    size_t dim;                         ///< State space dimension
    size_t W;                           ///< Maximum candidate evaluations per wave
    std::vector<interval32> coords;     ///< Buffer for moving box data to/from device 
    std::vector<float>      lbounds;    ///< Buffer for moving parent lower bound data to/from device
    std::priority_queue<HostBox<MaxDim>, std::vector<HostBox<MaxDim>>, std::greater<HostBox<MaxDim>>> heap; ///< min-heap backlog
};

} // namespace internal

} // namespace posce
