#pragma once

#ifndef __CUDACC_RTC__
#include <tuple>
#include <utility>
#endif

#include "float_utils.hpp"
#include "interval_ad.hpp"
#include "lagrangian.hpp"
#include "box_eval.hpp"

namespace posce
{

namespace internal
{

/**
 * \brief Non-owning Structure-of-Arrays (SoA) view of a device-side box buffer
 *
 * Stores up to \c capacity boxes of dimension \c dim in row-major SoA layout so
 * threads in a warp access each coordinate coalesced:
 * `coords[d * capacity + k]` is coordinate `d` of box `k`.
 */
struct BoxArray
{
    int         dim;        ///< Problem dimensionality
    uint32_t    capacity;   ///< Maximum number of boxes that fit in the buffer
    interval32* coords;     ///< Device array of size `dim * capacity` (SoA layout)
    float*      parent_lb;  ///< Device array of size `capacity` holding inherited lower bounds
    uint32_t*   count;      ///< Device scalar holding the active box count
};

/**
 * \brief Packs two 32-bit unsigned integers into a 64-bit unsigned integer
 *
 * Places \p a in the upper 32 bits and \p b in the lower 32 bits so 64-bit
 * `atomicMin` orders primarily by \p a and breaks ties by \p b.
 *
 * @param[in] a High 32-bit key (typically an order-preserving encoded float)
 * @param[in] b Low 32-bit payload (typically a box/thread index)
 * @return Packed 64-bit value `(a << 32) | b`
 */
__device__ __host__ __forceinline__
unsigned long long pack_uint64(uint32_t a, uint32_t b)
{
    return (static_cast<unsigned long long>(a) << 32) | static_cast<unsigned long long>(b);
}

/**
 * \brief Unpacks a 64-bit unsigned integer into its high and low 32-bit parts
 *
 * @param[in] x Packed 64-bit value produced by `pack_uint64`
 * @param[out] a High 32-bit key
 * @param[out] b Low 32-bit payload
 */
__device__ __host__ __forceinline__
void unpack_uint64(unsigned long long x, uint32_t& a, uint32_t& b)
{
    b = static_cast<uint32_t>(x & 0xFFFFFFFFu);
    a = static_cast<uint32_t>((x >> 32) & 0xFFFFFFFFu);
}

/**
 * \brief Feasibility status of a candidate box across all inequality constraints
 */
struct BoxFeasibility
{
    bool feasible;          ///< False if any constraint proves the box completely infeasible
    bool strictly_interior; ///< True if every constraint is strictly satisfied (`g(box).ub < 0`)
};

/**
 * \brief Evaluates a single constraint `g(x) <= 0` and contracts \p box if straddling
 *
 * Prunes immediately if `g(box).lb > 0`, skips if `g(box).ub < 0`, and otherwise
 * marks \p interior false, computes the interval gradient via AD, and applies one
 * Gauss-Seidel sweep of `contract_linear_le` against `g(x) <= 0`.
 *
 * @tparam K Maximum number of partial derivatives computed per AD pass
 * @tparam MaxDim Compile-time upper bound on problem dimensionality
 * @tparam Constraint Functor type of the inequality constraint `g(x) <= 0`
 * @param[in] g Constraint functor
 * @param[in,out] box Candidate box to contract in place
 * @param[in] dim Active dimensionality of the problem
 * @param[out] scratch_center Scratch buffer for box midpoint coordinates
 * @param[out] scratch_grad Scratch buffer for interval gradient of \p g
 * @param[in,out] interior Cleared to false if \p g is not strictly negative over \p box
 * @return True if \p box remains potentially feasible, false if proven infeasible
 */
template <int K, int MaxDim, typename Constraint>
__device__ __forceinline__
bool contract_single_constraint(const Constraint& g,
                                interval32* box,
                                int dim,
                                float* scratch_center,
                                interval32* scratch_grad,
                                bool& interior)
{
    interval32 r = g(box);
    if (r.empty() || !isfinite(r.lb) || r.lb > 0.0f)
    {
        return false;
    }
    if (isfinite(r.ub) && r.ub < 0.0f)
    {
        return true;
    }

    interior = false;

    for (int base = 0; base < dim; base += K)
    {
        interval32_ad_gradient<K> view{ box, base };
        interval32_ad<K> dg = g(view);

        if (dg.val.empty() || !isfinite(dg.val.lb) || dg.val.lb > 0.0f)
        {
            return false;
        }

        for (int j = 0; j < K && base + j < dim; ++j)
        {
            scratch_grad[base + j] = dg.d[j];
        }
    }

    for (int d = 0; d < dim; ++d)
    {
        scratch_center[d] = midpoint(box[d]);
    }

    interval32 g_mid = g(point_interval_vec{ scratch_center });
    if (g_mid.empty() || !isfinite(g_mid.lb))
    {
        return true;
    }

    return contract_linear_le<MaxDim>(box, dim, scratch_center, g_mid.lb, scratch_grad, 0.0f);
}

/**
 * \brief Implementation of constraint contraction across a tuple of constraints
 *
 * Short-circuits via fold expression as soon as any constraint proves \p box infeasible.
 *
 * @tparam K Maximum number of partial derivatives computed per AD pass
 * @tparam MaxDim Compile-time upper bound on problem dimensionality
 * @tparam ConstraintsTuple Tuple type holding inequality constraint functors
 * @tparam Is Compile-time index sequence `0 .. N-1`
 * @param[in] cs Tuple of inequality constraint functors
 * @param[in,out] box Candidate box to contract in place
 * @param[in] dim Active dimensionality of the problem
 * @param[out] scratch_center Scratch buffer for midpoint coordinates
 * @param[out] scratch_grad Scratch buffer for interval gradients
 * @return Feasibility and strict-interior status of \p box
 */
template <int K, int MaxDim, typename ConstraintsTuple, size_t... Is>
__device__ __forceinline__
BoxFeasibility contract_constraints_impl(const ConstraintsTuple& cs,
                                         interval32* box,
                                         int dim,
                                         float* scratch_center,
                                         interval32* scratch_grad,
                                         std::index_sequence<Is...>)
{
    bool interior = true;
    bool feasible = (contract_single_constraint<K, MaxDim>(
                         std::get<Is>(cs), box, dim, scratch_center, scratch_grad, interior) && ...);
    return BoxFeasibility{ feasible, feasible && interior };
}

/**
 * \brief Checks feasibility and contracts \p box against all inequality constraints
 *
 * Acts as a compile-time no-op returning `{true, true}` when the constraint tuple is empty.
 *
 * @tparam K Maximum number of partial derivatives computed per AD pass
 * @tparam MaxDim Compile-time upper bound on problem dimensionality
 * @tparam ConstraintsTuple Tuple type holding inequality constraint functors
 * @param[in] cs Tuple of inequality constraint functors
 * @param[in,out] box Candidate box to contract in place
 * @param[in] dim Active dimensionality of the problem
 * @param[out] scratch_center Scratch buffer for midpoint coordinates
 * @param[out] scratch_grad Scratch buffer for interval gradients
 * @return Feasibility and strict-interior status of \p box
 */
template <int K, int MaxDim, typename ConstraintsTuple>
__device__ __forceinline__
BoxFeasibility contract_constraints(const ConstraintsTuple& cs,
                                    interval32* box,
                                    int dim,
                                    float* scratch_center,
                                    interval32* scratch_grad)
{
    constexpr size_t N = std::tuple_size<ConstraintsTuple>::value;
    if constexpr (N == 0)
    {
        return BoxFeasibility{ true, true };
    }
    else
    {
        return contract_constraints_impl<K, MaxDim>(
            cs, box, dim, scratch_center, scratch_grad, std::make_index_sequence<N>{});
    }
}

/**
 * \brief Implementation of certified point feasibility check across a constraint tuple
 *
 * @tparam ConstraintsTuple Tuple type holding inequality constraint functors
 * @tparam Is Compile-time index sequence `0 .. N-1`
 * @param[in] cs Tuple of inequality constraint functors
 * @param[in] pt Point coordinates to test
 * @return True if `g_i(pt).ub <= 0` for every constraint, false otherwise
 */
template <typename ConstraintsTuple, size_t... Is>
__device__ __host__ __forceinline__
bool point_feasible_impl(const ConstraintsTuple& cs, const float* pt, std::index_sequence<Is...>)
{
    // point is certified feasible when g_i(pt).ub <= 0 for every constraint
    point_interval_vec view{ pt };
    auto ok_one = [&](const auto& g) -> bool {
        interval32 r = g(view);
        return !r.empty() && isfinite(r.ub) && (r.ub <= 0.0f);
    };
    return (ok_one(std::get<Is>(cs)) && ...);
}

/**
 * \brief Tests whether a point is certified feasible under all inequality constraints
 *
 * @tparam ConstraintsTuple Tuple type holding inequality constraint functors
 * @param[in] cs Tuple of inequality constraint functors
 * @param[in] pt Point coordinates to test
 * @return True if \p pt satisfies every constraint with outward-rounded upper bound `<= 0`
 */
template <typename ConstraintsTuple>
__device__ __host__ __forceinline__
bool point_feasible(const ConstraintsTuple& cs, const float* pt)
{
    constexpr size_t N = std::tuple_size<ConstraintsTuple>::value;
    return point_feasible_impl(cs, pt, std::make_index_sequence<N>{});
}

/**
 * \brief Selects the coordinate dimension along which to bisect a candidate box
 *
 * Considers only dimensions that are strictly wider than \p eps_x and splittable
 * in `float32` (`lb < midpoint(x) < ub`). Among eligible dimensions, chooses the
 * one with the largest finite smear `width * max(|grad.lb|, |grad.ub|)`, falling
 * back to the widest eligible dimension if no finite nonzero smear exists.
 *
 * @param[in] box Candidate box
 * @param[in] grad Interval gradient of the objective over \p box
 * @param[in] dim Active dimensionality of the problem
 * @param[in] eps_x Minimum box width threshold for splitting
 * @return Index of the dimension to bisect, or `-1` if no dimension is eligible
 */
__device__ __forceinline__
int select_split_dim(const interval32* box,
                     const interval32* grad,
                     int dim,
                     float eps_x)
{
    float best_smear = 0.0f;
    float best_width = 0.0f;
    int   smear_dim  = -1;
    int   widest_dim = -1;

    for (int idx = 0; idx < dim; ++idx)
    {
        float w   = box[idx].ub - box[idx].lb;
        float mid = midpoint(box[idx]);

        // skip dimensions already below eps_x or unsplittable in float32
        if (!(w > eps_x) || !(mid > box[idx].lb && mid < box[idx].ub))
        {
            continue;
        }

        if (w > best_width)
        {
            best_width = w;
            widest_dim = idx;
        }

        // smear width by maximum partial derivative magnitude
        float mag = fmaxf(fabsf(grad[idx].lb), fabsf(grad[idx].ub));
        float s   = w * mag;
        if (isfinite(s) && s > best_smear)
        {
            best_smear = s;
            smear_dim  = idx;
        }
    }

    return (smear_dim >= 0) ? smear_dim : widest_dim;
}

/**
 * \brief Computes the L1 perimeter (sum of side lengths) of a box
 *
 * Used to measure relative contraction progress between passes.
 *
 * @param[in] box Candidate box
 * @param[in] dim Active dimensionality of the problem
 * @return Sum of `box[d].ub - box[d].lb` across all dimensions
 */
__device__ __forceinline__
float box_perimeter(const interval32* box, int dim)
{
    float perim = 0.0f;
    for (int d = 0; d < dim; ++d)
    {
        perim += box[d].ub - box[d].lb;
    }
    return perim;
}

/**
 * \brief Atomically updates the global incumbent if \p center improves `f_best`
 *
 * Packs `(float_to_uint32(f_mid_ub), tid)` and executes `atomicMin` on
 * \p d_best_packed. If this thread sets a new global minimum, it collapses
 * `q_in.coords[*, tid]` in place to the point interval `{center[d], center[d]}`
 * so the host can recover the exact incumbent coordinates via `get_box_midpoint(tid)`.
 *
 * @param[in,out] q_in Input box array (slot \p tid overwritten on new incumbent)
 * @param[in] tid Thread/box index within \p q_in
 * @param[in] center Certified feasible point coordinates
 * @param[in] f_mid_ub Certified upper bound `f(center).ub`
 * @param[in,out] d_best_packed Device packed `(ordered_f_ub, box_id)` incumbent
 * @param[in,out] f_best Thread-local cached incumbent value, updated to the tighter bound
 */
__device__ __forceinline__
void try_update_incumbent(BoxArray& q_in,
                          uint32_t tid,
                          const float* center,
                          float f_mid_ub,
                          unsigned long long* d_best_packed,
                          float& f_best)
{
    unsigned long long packed = pack_uint64(float_to_uint32(f_mid_ub), tid);
    unsigned long long prev   = atomicMin(d_best_packed, packed);
    if (packed < prev)
    {
        // overwrite input slot with the exact feasible point for host readback
        for (int d = 0; d < q_in.dim; ++d)
        {
            q_in.coords[static_cast<size_t>(d) * q_in.capacity + tid] =
                interval32{ center[d], center[d] };
        }
    }

    uint32_t prev_u32, ignore;
    unpack_uint64(prev, prev_u32, ignore);
    f_best = fminf(uint32_to_float(prev_u32), f_mid_ub);
}

/**
 * \brief Scores a surviving box for near-feasible incumbent refinement probing
 *
 * Combines the maximum relative constraint violation at \p center (heavily
 * weighted) with the box's lower bound \p best_lb so the lowest-scoring box is
 * nearly feasible and has a promising objective value.
 *
 * @tparam ConstraintsTuple Tuple type holding inequality constraint functors
 * @param[in] constraints Tuple of inequality constraint functors
 * @param[in] center Box center coordinates
 * @param[in] best_lb Certified lower bound of the box
 * @return Heuristic score (lower is better)
 */
template <typename ConstraintsTuple>
__device__ __forceinline__
float compute_feas_probe_score(const ConstraintsTuple& constraints,
                               const float* center,
                               float best_lb)
{
    float max_rel_viol = 0.0f;
    auto check_v = [&](const auto& c_fn) {
        interval32 iv = c_fn(point_interval_vec{ center });
        if (!iv.empty() && isfinite(iv.ub) && iv.ub > 0.0f)
        {
            float rv = iv.ub / fmaxf(1.0f, fabsf(iv.ub - iv.lb) + fabsf(iv.ub));
            max_rel_viol = fmaxf(max_rel_viol, rv);
        }
    };
    std::apply([&](const auto&... c_fns) { (check_v(c_fns), ...); }, constraints);

    return max_rel_viol * 1e6f + fmaxf(best_lb, -1e6f) * 1e-3f;
}

/**
 * \brief Executes one branch-and-bound wavefront step across all active boxes in \p q_in
 *
 * Each thread processes one box `tid < q_in.count[0]` through three stages:
 *   1. **Stale-box early exit:** Discards the box immediately if its inherited
 *      `parent_lb` already exceeds `f_best - cutoff_tol`.
 *   2. **Iterative contraction and bounding (up to 3 passes):** Applies constraint
 *      contraction, objective evaluation with monotonicity/mean-value pruning,
 *      feasible incumbent updates, Lagrangian bounding/contraction (pass 0 on
 *      boundary-straddling boxes), and objective Gauss-Seidel contraction. Stops
 *      early if the box is pruned or if perimeter reduction stalls (`> 85%`).
 *   3. **Bisection or leaf retirement:** Selects a splittable dimension via
 *      `select_split_dim`. If one exists, updates the wave lower bound and probe
 *      candidates and appends two child boxes to \p q_out; otherwise retires the
 *      box's `best_lb` into \p d_leaf_min_lb.
 *
 * @tparam K Maximum number of partial derivatives computed per AD pass
 * @tparam MaxDim Compile-time upper bound on problem dimensionality
 * @tparam Objective Functor type of the objective function
 * @tparam ConstraintsTuple Tuple type holding inequality constraint functors `g_i(x) <= 0`
 * @param[in] f Objective functor
 * @param[in] constraints Tuple of inequality constraint functors
 * @param[in,out] q_in Input wave of candidate boxes (winning incumbent slot may be overwritten)
 * @param[out] q_out Output wave receiving surviving bisected child boxes
 * @param[in] domain Global search domain for monotonicity clamping
 * @param[in,out] d_best_packed Device packed `(ordered_f_ub, box_id)` global incumbent
 * @param[in,out] d_probe_packed Device packed `(ordered_best_lb, box_id)` lowest-bound probe
 * @param[in,out] d_feas_probe_packed Device packed `(ordered_score, box_id)` near-feasible probe
 * @param[in,out] d_min_lb_ordered Device ordered `min(best_lb)` across surviving boxes in this wave
 * @param[in,out] d_leaf_min_lb Device ordered `min(best_lb)` across all retired leaf boxes
 * @param[in] cutoff_tol Tolerance subtracted from `f_best` for pruning/contraction (`0` if `find_all`)
 * @param[in] eps_x Minimum box width threshold below which boxes are retired as leaves
 */
template <int K, int MaxDim, typename Objective, typename ConstraintsTuple>
__global__ void wavefront_step_kernel(Objective f,
                                      ConstraintsTuple constraints,
                                      BoxArray q_in,
                                      BoxArray q_out,
                                      const interval32* domain,
                                      unsigned long long* d_best_packed,
                                      unsigned long long* d_probe_packed,
                                      unsigned long long* d_feas_probe_packed,
                                      uint32_t* d_min_lb_ordered,
                                      uint32_t* d_leaf_min_lb,
                                      float cutoff_tol,
                                      float eps_x)
{
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= q_in.count[0])
    {
        return;
    }

    // unpack current best feasible upper bound
    uint32_t best_u32, ignore;
    unpack_uint64(*d_best_packed, best_u32, ignore);
    float f_best = uint32_to_float(best_u32);

    // discard immediately if the inherited parent bound is already dominated
    if (isfinite(f_best) && q_in.parent_lb[tid] > __fsub_ru(f_best, cutoff_tol))
    {
        return;
    }

    float      center[MaxDim];
    interval32 box[MaxDim];
    interval32 grad[MaxDim];
    for (int j = 0; j < q_in.dim; ++j)
    {
        box[j] = q_in.coords[static_cast<size_t>(j) * q_in.capacity + tid];
    }

    constexpr int   MAX_CONTRACT_PASSES = 3;
    constexpr float SHRINK_STOP_RATIO   = 0.85f;
    float           old_perim           = box_perimeter(box, q_in.dim);
    float           best_lb             = q_in.parent_lb[tid];

    for (int pass = 0; pass < MAX_CONTRACT_PASSES; ++pass)
    {
        auto feas = contract_constraints<K, MaxDim>(constraints, box, q_in.dim, center, grad);
        if (!feas.feasible)
        {
            return;
        }

        auto res = eval_box_and_prune<K>(f, box, domain, q_in.dim, feas.strictly_interior, center, grad);
        if (!res.keep)
        {
            return;
        }

        best_lb = fmaxf(best_lb, res.f_box.lb);

        if (isfinite(res.f_mid.ub) && point_feasible(constraints, center))
        {
            try_update_incumbent(q_in, tid, center, res.f_mid.ub, d_best_packed, f_best);
        }

        float rhs = isfinite(f_best) ? __fsub_ru(f_best, cutoff_tol) : INFINITY;
        if (isfinite(rhs) && best_lb > rhs)
        {
            return;
        }

        if (pass == 0 && !feas.strictly_interior)
        {
            if (!contract_lagrangian<K, MaxDim>(
                    constraints, box, q_in.dim, center, grad, res.f_mid.lb, f_best, cutoff_tol, best_lb))
            {
                return;
            }
        }

        if (isfinite(rhs))
        {
            if (!contract_linear_le<MaxDim>(box, q_in.dim, center, res.f_mid.lb, grad, rhs))
            {
                return;
            }
        }

        // stop iterating if the box did not shrink meaningfully on this pass
        if (pass + 1 < MAX_CONTRACT_PASSES)
        {
            float new_perim = box_perimeter(box, q_in.dim);
            if (!(new_perim > 0.0f) || !isfinite(new_perim) ||
                (isfinite(old_perim) && new_perim > SHRINK_STOP_RATIO * old_perim))
            {
                break;
            }
            old_perim = new_perim;
        }
    }

    int split_dim = select_split_dim(box, grad, q_in.dim, eps_x);
    if (split_dim >= 0)
    {
        interval32_pair _split = split(box[split_dim]);
        if (_split.left.ub == box[split_dim].ub || _split.right.lb == box[split_dim].lb)
        {
            atomicMin(d_leaf_min_lb, float_to_uint32(best_lb));
            return;
        }

        // record surviving wave lower bound and refiner probe candidates
        uint32_t lb_u32 = float_to_uint32(best_lb);
        atomicMin(d_min_lb_ordered, lb_u32);
        if (d_probe_packed != nullptr)
        {
            atomicMin(d_probe_packed, pack_uint64(lb_u32, tid));
        }
        if (d_feas_probe_packed != nullptr)
        {
            float score = compute_feas_probe_score(constraints, center, best_lb);
            atomicMin(d_feas_probe_packed, pack_uint64(float_to_uint32(score), tid));
        }

        // emit left and right children into the output wave
        uint32_t out_idx = atomicAdd(q_out.count, 2u);
        if (out_idx + 1u < q_out.capacity)
        {
            q_out.parent_lb[out_idx + 0] = best_lb;
            q_out.parent_lb[out_idx + 1] = best_lb;
            for (int d = 0; d < q_out.dim; ++d)
            {
                size_t row = static_cast<size_t>(d) * q_out.capacity;
                q_out.coords[row + out_idx + 0] = (d == split_dim) ? _split.left  : box[d];
                q_out.coords[row + out_idx + 1] = (d == split_dim) ? _split.right : box[d];
            }
        }
    }
    else
    {
        atomicMin(d_leaf_min_lb, float_to_uint32(best_lb));
    }
}

} // namespace internal

} // namespace posce
