#pragma once
// parallel optimization solver with certified enclosure

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>
#include <cuda_runtime.h>
#include "internal/host_frontier.hpp"
#include "internal/refiner.hpp"
#include "internal/box_sorter.hpp"

namespace posce
{

/**
 * \brief Configuration parameters controlling solver tolerances and GPU execution
 */
struct SolverOptions
{
    float    eps_abs       = 1e-4f;   ///< Absolute optimality gap tolerance (`f_best - global_lb <= eps_abs`)
    float    eps_rel       = 1e-4f;   ///< Relative optimality gap tolerance (`eps_rel * |f_best|`)
    float    eps_x         = 1e-5f;   ///< Minimum box width below which boxes are retired as leaves
    uint32_t wave_capacity = 65536u;  ///< Maximum number of boxes evaluated on-device per wave (`W`)
    uint32_t max_waves     = 10000u;  ///< Hard cap on wavefront iterations before returning `MaxWaves`
    uint32_t block_size    = 256u;    ///< CUDA thread block size for device kernels
    bool     find_all      = false;   ///< If true, disables tolerance pruning (`cutoff_tol = 0`) to retain all global minimizers
};

/**
 * \brief Termination status returned by `posce::solve`
 */
enum class SolverStatus
{
    Converged,      ///< Certified optimality gap closed or all remaining boxes retired
    MaxWaves,       ///< Reached `SolverOptions::max_waves` before closing the gap
    EmptyDomain,    ///< Search space proven completely infeasible (no feasible point found)
    InvalidInput,   ///< Domain or solver options failed validation
    CudaError       ///< Unrecoverable CUDA runtime or allocation error occurred
};

/**
 * \brief Certified optimization result returned by `posce::solve`
 */
struct SolverResult
{
    SolverStatus       status;          ///< Termination reason
    float              f_best;          ///< Certified upper bound `f(x_best).ub` (or `INFINITY` if infeasible)
    float              global_lb;       ///< Certified global lower bound on the feasible minimum
    std::vector<float> x_best;          ///< Best certified feasible point found (empty if infeasible)
    uint64_t           boxes_evaluated; ///< Total number of boxes evaluated across all waves
    uint32_t           total_waves;     ///< Number of wavefront iterations executed
};

namespace internal
{

/**
 * \brief Validates the search domain and solver configuration before launching on-device
 *
 * @tparam MaxDim Compile-time upper bound on problem dimensionality
 * @param[in] domain Initial search box for each independent variable
 * @param[in] opts Solver configuration options
 * @return True if all dimensions, bounds, and tolerances are valid, false otherwise
 */
template <int MaxDim>
bool validate_inputs(const std::vector<interval32>& domain, const SolverOptions& opts)
{
    const int dim = static_cast<int>(domain.size());

    if (opts.wave_capacity == 0 || opts.block_size == 0 || dim <= 0 || dim > MaxDim ||
        opts.eps_abs < 0.0f || opts.eps_rel < 0.0f || opts.eps_rel > 1.0f || opts.eps_x < 0.0f)
    {
        return false;
    }

    for (size_t j = 0; j < domain.size(); ++j)
    {
        if (!std::isfinite(domain[j].lb) || !std::isfinite(domain[j].ub) || domain[j].lb > domain[j].ub)
        {
            return false;
        }
    }

    return true;
}

/**
 * \brief Computes the effective cutoff tolerance `max(eps_abs, eps_rel * |f_best|)`
 *
 * Returns `0.0f` when `find_all` is enabled or no finite incumbent has been found yet.
 *
 * @param[in] opts Solver configuration options
 * @param[in] f_best Current best certified feasible upper bound
 * @return Nonnegative cutoff tolerance to subtract from `f_best` during pruning/contraction
 */
inline float compute_cutoff_tol(const SolverOptions& opts, float f_best)
{
    return (opts.find_all || !std::isfinite(f_best))
               ? 0.0f
               : std::max(opts.eps_abs, opts.eps_rel * std::fabs(f_best));
}

} // namespace internal

/**
 * \brief Globally minimizes \p f over \p domain subject to inequality constraints `g_i(x) <= 0`
 *
 * Runs a GPU wavefront branch-and-bound loop combining interval automatic differentiation,
 * constraint and Lagrangian contraction, periodic local incumbent refinement, and an
 * on-device radix sort feeding a host-side best-first overflow backlog (`HostFrontier`).
 *
 * @tparam K Maximum number of partial derivatives computed per AD pass (`0 < K <= MaxDim`)
 * @tparam MaxDim Compile-time upper bound on problem dimensionality
 * @tparam Objective Functor type of the objective function `f(x)`
 * @tparam Constraints Variadic pack of inequality constraint functor types `g_i(x) <= 0`
 * @param[in] f Objective functor callable with interval and AD vector types
 * @param[in] constraints Tuple of inequality constraint functors
 * @param[in] domain Initial bounding box for each variable
 * @param[in] opts Solver tolerances and execution parameters
 * @return `SolverResult` containing termination status, certified enclosure `[global_lb, f_best]`,
 *         incumbent point `x_best`, and throughput counters
 */
template <int K, int MaxDim, typename Objective, typename... Constraints>
SolverResult solve(Objective f,
                   const std::tuple<Constraints...>& constraints,
                   const std::vector<interval32>& domain,
                   const SolverOptions& opts = {})
{
    static_assert(K > 0);
    static_assert(K <= MaxDim);

    const uint32_t W        = opts.wave_capacity;
    const int      dim      = static_cast<int>(domain.size());
    const uint32_t inf_u32  = internal::float_to_uint32(INFINITY);
    const unsigned long long empty_packed =
        internal::pack_uint64(inf_u32, 0xFFFFFFFFu);

    if (!internal::validate_inputs<MaxDim>(domain, opts))
    {
        return SolverResult{ SolverStatus::InvalidInput, 0.0f, 0.0f, std::vector<float>(), 0, 0 };
    }

    try
    {
        internal::CudaBoxArray                   q0(dim, W);
        internal::CudaBoxArray                   q1(dim, W);
        internal::CudaBuffer<unsigned long long> d_best_packed(1);
        internal::CudaBuffer<unsigned long long> d_probe_packed(1);
        internal::CudaBuffer<unsigned long long> d_feas_probe_packed(1);
        internal::CudaBuffer<uint32_t>           d_min_lb_ordered(1);
        internal::CudaBuffer<uint32_t>           d_leaf_min_lb(1);
        internal::CudaBuffer<interval32>         d_domain(dim);

        internal::CudaBuffer<float>              d_refine_x(dim);
        internal::CudaBuffer<float>              d_refine_f(1);

        internal::HostFrontier<MaxDim>           frontier(dim, W);
        internal::BoxSorter                      sorter(q0.capacity, opts.block_size);

        d_domain.to_device(domain.data(), domain.size());
        q0.initialize(domain);

        unsigned long long best_packed = empty_packed;
        d_best_packed.to_device(&best_packed);
        d_leaf_min_lb.to_device(&inf_u32);

        internal::CudaBoxArray* cur  = &q0;
        internal::CudaBoxArray* next = &q1;
        uint32_t           num_in          = 1u;
        uint32_t           old_best_u32    = inf_u32;
        float              f_best          = INFINITY;
        float              global_lb       = -INFINITY;
        std::vector<float> x_best;
        uint64_t           boxes_evaluated = 0;
        uint32_t           total_waves     = 0;
        uint32_t           count_out, wave_lb_u32, leaf_lb_u32;

        float cutoff_tol = internal::compute_cutoff_tol(opts, f_best);

        // runs local refinement from x_cand and commits it if it tightens f_best
        auto refine_point = [&](std::vector<float> x_cand) {
            d_refine_x.to_device(x_cand.data(), dim);
            internal::refine_incumbent_kernel<K, MaxDim><<<1, 1>>>(
                f, constraints, d_refine_x(), d_domain(), dim, d_refine_f());
            internal::cuda_check(cudaGetLastError());

            float refined_f = INFINITY;
            d_refine_f.from_device(&refined_f);
            if (std::isfinite(refined_f) && refined_f < f_best)
            {
                d_refine_x.from_device(x_cand.data(), dim);
                x_best       = std::move(x_cand);
                f_best       = refined_f;
                old_best_u32 = internal::float_to_uint32(f_best);
                best_packed  = internal::pack_uint64(old_best_u32, 0xFFFFFFFFu);
                d_best_packed.to_device(&best_packed);
            }
        };

        for (uint32_t j = 0; j < opts.max_waves; ++j)
        {
            // reset per-wave counters and probe slots
            next->set_count(0);
            cur->set_count(num_in);
            d_min_lb_ordered.to_device(&inf_u32);
            d_probe_packed.to_device(&empty_packed);
            d_feas_probe_packed.to_device(&empty_packed);

            uint32_t grid = (num_in + opts.block_size - 1u) / opts.block_size;
            internal::wavefront_step_kernel<K, MaxDim><<<grid, opts.block_size>>>(
                f, constraints, cur->view(), next->view(),
                d_domain(), d_best_packed(), d_probe_packed(),
                d_feas_probe_packed(), d_min_lb_ordered(),
                d_leaf_min_lb(), cutoff_tol, opts.eps_x);
            internal::cuda_check(cudaGetLastError());

            boxes_evaluated += num_in;
            total_waves     += 1;

            count_out = next->get_count();
            d_best_packed.from_device(&best_packed);
            d_min_lb_ordered.from_device(&wave_lb_u32);
            d_leaf_min_lb.from_device(&leaf_lb_u32);

            // if the wave discovered a better feasible point, read it back and refine
            uint32_t new_best_u32, best_id;
            internal::unpack_uint64(best_packed, new_best_u32, best_id);
            if (new_best_u32 < old_best_u32)
            {
                x_best       = cur->get_box_midpoint(best_id);
                old_best_u32 = new_best_u32;
                f_best       = internal::uint32_to_float(old_best_u32);
                refine_point(x_best);
            }

            // periodically (or until a feasible incumbent exists) refine promising probe boxes
            if (!std::isfinite(f_best) || (j % 4 == 0))
            {
                unsigned long long probe_packed      = empty_packed;
                unsigned long long feas_probe_packed = empty_packed;
                d_probe_packed.from_device(&probe_packed);
                d_feas_probe_packed.from_device(&feas_probe_packed);

                uint32_t ignore_score, probe_id, feas_id;
                internal::unpack_uint64(probe_packed, ignore_score, probe_id);
                internal::unpack_uint64(feas_probe_packed, ignore_score, feas_id);

                if (probe_id < num_in)
                {
                    refine_point(cur->get_box_midpoint(probe_id));
                }
                if (feas_id < num_in && feas_id != probe_id)
                {
                    refine_point(cur->get_box_midpoint(feas_id));
                }
            }

            // advance to emitted wave and balance GPU residency with the host backlog
            std::swap(cur, next);
            num_in     = count_out;
            cutoff_tol = internal::compute_cutoff_tol(opts, f_best);

            float refilled_lb = INFINITY;
            if (num_in > W)
            {
                sorter.sort(cur, next, num_in);
                std::swap(cur, next);
                frontier.push(cur, num_in, f_best, cutoff_tol);
            }
            else if (num_in < W && !frontier.empty())
            {
                frontier.pop(cur, num_in, f_best, cutoff_tol, refilled_lb);
            }

            float wave_lb = internal::uint32_to_float(wave_lb_u32);
            float leaf_lb = internal::uint32_to_float(leaf_lb_u32);
            float heap_lb = frontier.min_lb();

            // all active boxes pruned or retired
            if (num_in == 0u && frontier.empty())
            {
                SolverStatus status = std::isfinite(f_best) ? SolverStatus::Converged : SolverStatus::EmptyDomain;
                return SolverResult
                {
                    status,
                    f_best,
                    std::min({ leaf_lb, f_best - cutoff_tol }),
                    x_best,
                    boxes_evaluated,
                    total_waves
                };
            }

            global_lb = std::min({ wave_lb, leaf_lb, heap_lb, refilled_lb, f_best - cutoff_tol });

            if (!opts.find_all && std::isfinite(f_best) && global_lb >= f_best - cutoff_tol)
            {
                return SolverResult{ SolverStatus::Converged, f_best, global_lb, x_best, boxes_evaluated, total_waves };
            }
        }

        return SolverResult{ SolverStatus::MaxWaves, f_best, global_lb, x_best, boxes_evaluated, total_waves };
    }
    catch (const std::runtime_error&)
    {
        return SolverResult{ SolverStatus::CudaError, 0.0f, 0.0f, std::vector<float>(), 0, 0 };
    }
}

/**
 * \brief Globally minimizes an unconstrained objective \p f over \p domain
 *
 * Convenience overload forwarding to the constrained `solve` with an empty constraint tuple.
 *
 * @tparam K Maximum number of partial derivatives computed per AD pass (`0 < K <= MaxDim`)
 * @tparam MaxDim Compile-time upper bound on problem dimensionality
 * @tparam Objective Functor type of the objective function `f(x)`
 * @param[in] f Objective functor callable with interval and AD vector types
 * @param[in] domain Initial bounding box for each variable
 * @param[in] opts Solver tolerances and execution parameters
 * @return Certified `SolverResult`
 */
template <int K, int MaxDim, typename Objective>
SolverResult solve(Objective f, const std::vector<interval32>& domain, const SolverOptions& opts = {})
{
    return solve<K, MaxDim, Objective>(f, std::tuple<>{}, domain, opts);
}

} // namespace posce
