#pragma once

#ifndef __CUDACC_RTC__
#include <tuple>
#include <cuda_runtime.h>
#endif

#include "interval_ad.hpp"
#include "box_eval.hpp"
#include "nnls_solve.hpp"

namespace posce
{

namespace internal
{

/**
 * \brief Contracts a single dimension interval against a 1D linearized inequality
 *
 * Solves the 1D interval inequality `[a, b] * (x - center) <= rhs_u` for `x`
 * inside the current interval \p x, where `[a, b]` is the partial derivative
 * interval \p grad. Uses outward rounding so no feasible points are ever lost.
 *
 * When `0` lies inside `[a, b]` and `rhs_u < 0`, an open forbidden gap opens
 * around \p center. Because a single interval cannot represent a hole, the
 * interval is only shrunk if one side of the gap falls completely outside \p x,
 * or discarded if both sides fall outside.
 *
 * @param[in] x Current interval for this dimension
 * @param[in] center Expansion point for the mean-value linearization
 * @param[in] grad Interval partial derivative `[a, b]` along this dimension
 * @param[in] rhs_u Certified upper bound on `grad * (x - center)`
 * @return The contracted interval, or an empty interval if infeasible
 */
__device__ __forceinline__
interval32 contract_1d_linear_le(const interval32& x,
                                 float center,
                                 const interval32& grad,
                                 float rhs_u)
{
    if (grad.empty())
    {
        return x;
    }

    float a = grad.lb;
    float b = grad.ub;
    interval32 res = x;

    if (a > 0.0f)
    {
        // strictly positive slope: x - center <= rhs_u / slope.
        // divide by the smaller slope when rhs_u >= 0 (or larger when rhs_u < 0)
        // to obtain the loosest valid upper bound, rounding upward.
        float d_max  = (rhs_u >= 0.0f) ? __fdiv_ru(rhs_u, a) : __fdiv_ru(rhs_u, b);
        float new_ub = __fadd_ru(center, d_max);
        res.ub       = fminf(x.ub, new_ub);
        if (res.empty())
        {
            return EmptyInterval32();
        }
    }
    else if (b < 0.0f)
    {
        // strictly negative slope: x - center >= rhs_u / slope.
        // select the slope that yields the loosest valid lower bound, rounding downward.
        float d_min  = (rhs_u >= 0.0f) ? __fdiv_rd(rhs_u, b) : __fdiv_rd(rhs_u, a);
        float new_lb = __fadd_rd(center, d_min);
        res.lb       = fmaxf(x.lb, new_lb);
        if (res.empty())
        {
            return EmptyInterval32();
        }
    }
    else if (rhs_u < 0.0f)
    {
        // 0 in [a, b] and rhs_u < 0: x == center is infeasible, leaving an open
        // forbidden gap (left_ub, right_lb) around center.
        bool  has_left  = false;
        bool  has_right = false;
        float left_ub   = x.ub;
        float right_lb  = x.lb;

        if (b > 0.0f)
        {
            left_ub  = __fadd_ru(center, __fdiv_ru(rhs_u, b));
            has_left = (x.lb <= left_ub);
        }
        if (a < 0.0f)
        {
            right_lb  = __fadd_rd(center, __fdiv_rd(rhs_u, a));
            has_right = (x.ub >= right_lb);
        }

        // prune if neither side intersects x; tighten if only one side survives;
        // if both sides survive, leave x unchanged (hull is the original interval).
        if (!has_left && !has_right) return EmptyInterval32();
        if (has_left && !has_right)  res.ub = fminf(x.ub, left_ub);
        if (!has_left && has_right)  res.lb = fmaxf(x.lb, right_lb);
    }

    return res;
}

/**
 * \brief Contracts a candidate box against a linearized mean-value inequality
 *
 * Applies one Gauss-Seidel sweep over all dimensions to enforce the inequality
 * `h_mid_lb + sum_j grad[j] * (x_j - center_j) <= rhs`. For each coordinate `k`,
 * the remaining `dim - 1` terms are bounded from below to isolate a 1D upper
 * bound on `grad[k] * (x_k - center_k)`. Any tightening on `box[k]` is fed back
 * immediately into subsequent coordinates in the same sweep.
 *
 * @tparam MaxDim Compile-time upper bound on problem dimensionality
 * @param[in,out] box Candidate box to contract in place
 * @param[in] dim Active dimensionality of the problem
 * @param[in] center Expansion point used for the mean-value form
 * @param[in] h_mid_lb Certified lower bound of the function evaluated at \p center
 * @param[in] grad Interval gradient of the function over \p box
 * @param[in] rhs Certified upper bound on the function value
 * @return True if the contracted box remains non-empty, false if it can be pruned
 */
template <int MaxDim>
__device__ __forceinline__
bool contract_linear_le(interval32* box,
                        int dim,
                        const float* center,
                        float h_mid_lb,
                        const interval32* grad,
                        float rhs)
{
    if (!isfinite(h_mid_lb) || !isfinite(rhs))
    {
        return true;
    }

    // precompute the lowest possible contribution of each dimension
    float t_lb[MaxDim];
    for (int j = 0; j < dim; ++j)
    {
        interval32 dx = box[j] - interval32{ center[j], center[j] };
        t_lb[j] = (grad[j] * dx).lb;
    }

    // Gauss-Seidel sweep: tighten box[k] in place and feed back into t_lb[k]
    for (int k = 0; k < dim; ++k)
    {
        // lower bound on h(center) + sum_{j != k} grad[j] * (x_j - center_j)
        float sum_lb = h_mid_lb;
        for (int j = 0; j < dim; ++j)
        {
            if (j != k)
            {
                sum_lb = __fadd_rd(sum_lb, t_lb[j]);
            }
        }
        if (!isfinite(sum_lb)) continue;

        // upper bound on the isolated k-th term: grad[k] * (x_k - center_k) <= U
        float U = __fsub_ru(rhs, sum_lb);
        if (!isfinite(U)) continue;

        interval32 contracted = contract_1d_linear_le(box[k], center[k], grad[k], U);
        if (contracted.empty())
        {
            return false;
        }

        // if dimension k shrank, update its cached lower contribution immediately
        if (contracted.lb != box[k].lb || contracted.ub != box[k].ub)
        {
            box[k] = contracted;
            interval32 dx = box[k] - interval32{ center[k], center[k] };
            t_lb[k] = (grad[k] * dx).lb;
        }
    }

    return true;
}

/**
 * \brief Evaluates a single inequality constraint and extracts midpoint data if straddling
 *
 * Checks whether the constraint `g(x) <= 0` is infeasible (`g(box) > 0`),
 * strictly inactive (`g(box) < 0`), or straddling (`0 in g(box)`). For straddling
 * constraints with a non-degenerate gradient, caches the scalar midpoint gradient
 * and the lower bound of `g(center)` for use in multiplier estimation.
 *
 * \note Only scalar midpoint gradients are cached here to avoid storing an
 *       `N x MaxDim` array of `interval32` gradients in local memory/registers.
 *
 * @tparam K Maximum number of partial derivatives computed per AD pass
 * @tparam Constraint Functor type of the constraint function `g(x) <= 0`
 * @param[in] g Constraint functor
 * @param[in] box Candidate box
 * @param[in] dim Active dimensionality of the problem
 * @param[in] center Expansion point of \p box
 * @param[out] mid_grad_out Scalar midpoint gradient of \p g (populated if straddling)
 * @param[out] mid_lb_out Lower bound of `g(center)` (populated if straddling)
 * @param[out] is_straddling_out Set to true if \p g straddles zero with usable gradient
 * @return True if the box remains potentially feasible, false if proven infeasible
 */
template <int K, typename Constraint>
__device__ __forceinline__
bool collect_straddling_constraint(const Constraint& g,
                                   interval32* box,
                                   int dim,
                                   const float* center,
                                   float* mid_grad_out,
                                   float& mid_lb_out,
                                   bool& is_straddling_out)
{
    is_straddling_out = false;

    // fast interval check: prune if strictly positive, skip if strictly negative
    interval32 r = g(box);
    if (r.empty() || !isfinite(r.lb) || r.lb > 0.0f)
    {
        return false;
    }
    if (isfinite(r.ub) && r.ub < 0.0f)
    {
        return true;
    }

    // straddling constraint: compute AD gradient and retain only its midpoint
    float norm2 = 0.0f;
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
            float mg = midpoint(dg.d[j]);
            mid_grad_out[base + j] = mg;
            norm2 += mg * mg;
        }
    }

    // evaluate g at the expansion center for the Lagrangian mean-value form
    interval32 g_mid = g(point_interval_vec{ center });
    if (g_mid.empty() || !isfinite(g_mid.lb))
    {
        return true;
    }

    // ignore near-flat constraints whose gradients destabilize the Gram matrix
    if (isfinite(norm2) && norm2 > 1e-12f)
    {
        mid_lb_out        = g_mid.lb;
        is_straddling_out = true;
    }

    return true;
}

/**
 * \brief Estimates nonnegative Lagrange multipliers via NNLS gradient cancellation
 *
 * Solves the normal equations for `min_{lam >= 0} ||grad_f + sum_i lam_i * grad_g_i||_2^2`
 * using scalar midpoint gradients over the straddling constraints. Cancelling the
 * objective gradient with active constraint gradients shrinks the interval width of
 * the Lagrangian gradient, tightening the resulting mean-value bound.
 *
 * \note Multipliers are purely heuristic; any `lam >= 0` produces a valid lower bound
 *       once evaluated with certified interval arithmetic.
 *
 * @tparam N Total number of constraints
 * @tparam MaxDim Compile-time upper bound on problem dimensionality
 * @param[in] f_grad Interval gradient of the objective function over the box
 * @param[in] g_mid_grad Cached scalar midpoint gradients of the constraints
 * @param[in] straddling Boolean mask indicating which constraints are straddling
 * @param[in] dim Active dimensionality of the problem
 * @param[out] lam_out Nonnegative multiplier for each constraint (0 for inactive/dropped)
 * @return True if at least one strictly positive multiplier was found, false otherwise
 */
template <size_t N, int MaxDim>
__device__ __forceinline__
bool estimate_lagrangian_multipliers(const interval32* f_grad,
                                     const float g_mid_grad[N][MaxDim],
                                     const bool* straddling,
                                     int dim,
                                     float* lam_out)
{
    int act_idx[N];
    int m = 0;
    for (size_t i = 0; i < N; ++i)
    {
        if (straddling[i])
        {
            act_idx[m++] = static_cast<int>(i);
        }
    }
    if (m == 0)
    {
        return false;
    }

    // extract scalar midpoint gradient of the objective
    float f_mid_grad[MaxDim];
    for (int d = 0; d < dim; ++d)
    {
        f_mid_grad[d] = midpoint(f_grad[d]);
    }

    // assemble symmetric Gram matrix G_ab = grad_g_a . grad_g_b
    // and right-hand side rhs_a = -grad_f . grad_g_a
    float G[N][N];
    float rhs[N];
    for (int row = 0; row < m; ++row)
    {
        size_t i = static_cast<size_t>(act_idx[row]);

        float bi = 0.0f;
        for (int d = 0; d < dim; ++d)
        {
            bi -= f_mid_grad[d] * g_mid_grad[i][d];
        }
        rhs[row] = bi;

        for (int col = 0; col <= row; ++col)
        {
            size_t j = static_cast<size_t>(act_idx[col]);
            float dot = 0.0f;
            for (int d = 0; d < dim; ++d)
            {
                dot += g_mid_grad[i][d] * g_mid_grad[j][d];
            }
            G[row][col] = dot;
            G[col][row] = dot;
        }
    }

    // solve G * sol = rhs subject to sol >= 0
    float sol[N];
    if (!solve_active_set_nnls<N>(G, rhs, m, sol))
    {
        return false;
    }

    // scatter compressed solution back into full [0, N) constraint indexing
    for (size_t i = 0; i < N; ++i)
    {
        lam_out[i] = 0.0f;
    }
    for (int a = 0; a < m; ++a)
    {
        lam_out[act_idx[a]] = sol[a];
    }

    return true;
}

/**
 * \brief Accumulates a single active constraint into the certified Lagrangian
 *
 * Re-evaluates the certified interval gradient of \p g and adds `lam * g_mid_lb`
 * (rounded downward) to \p L_mid_lb and `lam * grad_g` to \p L_grad. Skips the
 * constraint if `lam <= 0` or if adding `lam * g_mid_lb` would overflow.
 *
 * @tparam K Maximum number of partial derivatives computed per AD pass
 * @tparam Constraint Functor type of the constraint function `g(x) <= 0`
 * @param[in] g Constraint functor
 * @param[in] lam Nonnegative Lagrange multiplier for \p g
 * @param[in] g_mid_lb Certified lower bound of `g(center)` from Pass 1
 * @param[in] box Candidate box
 * @param[in] dim Active dimensionality of the problem
 * @param[in,out] L_mid_lb Running certified lower bound of `L(center)`
 * @param[in,out] L_grad Running certified interval gradient of `L` over \p box
 */
template <int K, typename Constraint>
__device__ __forceinline__
void accumulate_lagrangian_constraint(const Constraint& g,
                                      float lam,
                                      float g_mid_lb,
                                      interval32* box,
                                      int dim,
                                      float& L_mid_lb,
                                      interval32* L_grad)
{
    if (!(lam > 0.0f))
    {
        return;
    }

    float next_mid_lb = __fadd_rd(L_mid_lb, __fmul_rd(lam, g_mid_lb));
    if (!isfinite(next_mid_lb))
    {
        return;
    }

    L_mid_lb = next_mid_lb;
    interval32 lam_iv{ lam, lam };

    for (int base = 0; base < dim; base += K)
    {
        interval32_ad_gradient<K> view{ box, base };
        interval32_ad<K> dg = g(view);
        for (int j = 0; j < K && base + j < dim; ++j)
        {
            L_grad[base + j] = L_grad[base + j] + lam_iv * dg.d[j];
        }
    }
}

/**
 * \brief Computes a certified mean-value lower bound over a box
 *
 * Evaluates `mid_lb + sum_d (grad[d] * (box[d] - center[d])).lb` using downward
 * rounding so the result is a mathematically valid lower bound on the function
 * over \p box.
 *
 * @param[in] box Candidate box
 * @param[in] dim Active dimensionality of the problem
 * @param[in] center Expansion point of \p box
 * @param[in] mid_lb Certified lower bound of the function evaluated at \p center
 * @param[in] grad Certified interval gradient over \p box
 * @return Certified finite lower bound, or `-INFINITY` if any bound is non-finite
 */
__device__ __forceinline__
float mv_lower_bound(const interval32* box,
                     int dim,
                     const float* center,
                     float mid_lb,
                     const interval32* grad)
{
    if (!isfinite(mid_lb))
    {
        return -INFINITY;
    }

    float lb = mid_lb;
    for (int d = 0; d < dim; ++d)
    {
        if (!box[d].is_finite())
        {
            return -INFINITY;
        }
        interval32 dx = box[d] - interval32{ center[d], center[d] };
        float term_lb = (grad[d] * dx).lb;
        if (!isfinite(term_lb))
        {
            return -INFINITY;
        }
        lb = __fadd_rd(lb, term_lb);
    }

    return isfinite(lb) ? lb : -INFINITY;
}

/**
 * \brief Implementation of the Lagrangian bounding and contraction pipeline
 *
 * Constructs a certified Lagrangian `L(x) = f(x) + sum_i lam_i * g_i(x)` with
 * `lam_i >= 0` in five stages:
 *   1. Filter constraints for infeasibility and cache midpoint gradients of
 *      straddling constraints (Pass 1).
 *   2. Estimate nonnegative multipliers `lam` via NNLS gradient cancellation.
 *   3. Re-evaluate AD gradients only for constraints with `lam_i > 0` to build
 *      the certified interval gradient of `L` (Pass 2).
 *   4. Compute a certified mean-value lower bound on `L`, tighten \p best_lb,
 *      and prune if it exceeds the incumbent cutoff.
 *   5. Contract \p box against `L(x) <= f_best - cutoff_tol` via Gauss-Seidel.
 *
 * @tparam K Maximum number of partial derivatives computed per AD pass
 * @tparam MaxDim Compile-time upper bound on problem dimensionality
 * @tparam ConstraintsTuple Tuple type holding inequality constraint functors `g_i(x) <= 0`
 * @tparam Is Compile-time index sequence `0 .. N-1`
 * @param[in] cs Tuple of inequality constraint functors
 * @param[in,out] box Candidate box to bound and contract in place
 * @param[in] dim Active dimensionality of the problem
 * @param[in] center Expansion point of \p box
 * @param[in] f_grad Certified interval gradient of the objective over \p box
 * @param[in] f_mid_lb Certified lower bound of `f(center)`
 * @param[in] f_best Current best feasible objective value (incumbent)
 * @param[in] cutoff_tol Tolerance subtracted from \p f_best for pruning/contraction
 * @param[in,out] best_lb Running best certified lower bound on the box
 * @return True if the box survives pruning and contraction, false if it can be discarded
 */
template <int K, int MaxDim, typename ConstraintsTuple, size_t... Is>
__device__ __forceinline__
bool contract_lagrangian_impl(const ConstraintsTuple& cs,
                              interval32* box,
                              int dim,
                              const float* center,
                              const interval32* f_grad,
                              float f_mid_lb,
                              float f_best,
                              float cutoff_tol,
                              float& best_lb,
                              std::index_sequence<Is...>)
{
    constexpr size_t N = sizeof...(Is);
    if (!isfinite(f_mid_lb))
    {
        return true;
    }

    // Pass 1: filter constraints and cache midpoint gradients/values for straddling ones
    float g_mid_grad[N][MaxDim];
    float g_mid_lb[N];
    bool  straddling[N];

    bool feasible = (collect_straddling_constraint<K>(
                         std::get<Is>(cs), box, dim, center,
                         g_mid_grad[Is], g_mid_lb[Is], straddling[Is]) && ...);
    if (!feasible)
    {
        return false;
    }

    // Stage 2: estimate nonnegative multipliers to cancel objective gradient
    float lam[N];
    if (!estimate_lagrangian_multipliers<N, MaxDim>(f_grad, g_mid_grad, straddling, dim, lam))
    {
        return true;
    }

    // Pass 2: build certified Lagrangian center bound and interval gradient
    interval32 L_grad[MaxDim];
    for (int d = 0; d < dim; ++d)
    {
        L_grad[d] = f_grad[d];
    }
    float L_mid_lb = f_mid_lb;

    (accumulate_lagrangian_constraint<K>(
         std::get<Is>(cs), lam[Is], g_mid_lb[Is], box, dim, L_mid_lb, L_grad), ...);

    // compute outward-rounded cutoff threshold once for both pruning and contraction
    float rhs = isfinite(f_best) ? __fsub_ru(f_best, cutoff_tol) : INFINITY;

    // Stage 4: certified Lagrangian lower bound and cutoff test
    float L_lb = mv_lower_bound(box, dim, center, L_mid_lb, L_grad);
    if (isfinite(L_lb))
    {
        best_lb = fmaxf(best_lb, L_lb);
        if (isfinite(rhs) && best_lb > rhs)
        {
            return false;
        }
    }

    // Stage 5: Gauss-Seidel contraction on L(x) <= f_best - cutoff_tol
    if (isfinite(rhs))
    {
        if (!contract_linear_le<MaxDim>(box, dim, center, L_mid_lb, L_grad, rhs))
        {
            return false;
        }
    }

    return true;
}

/**
 * \brief Bounds and contracts a candidate box using the Lagrangian relaxation
 *
 * Entry point for Lagrangian bounding and contraction over a tuple of inequality
 * constraints `g_i(x) <= 0`. Acts as a compile-time no-op when the constraint
 * tuple is empty.
 *
 * @tparam K Maximum number of partial derivatives computed per AD pass
 * @tparam MaxDim Compile-time upper bound on problem dimensionality
 * @tparam ConstraintsTuple Tuple type holding inequality constraint functors
 * @param[in] cs Tuple of inequality constraint functors
 * @param[in,out] box Candidate box to bound and contract in place
 * @param[in] dim Active dimensionality of the problem
 * @param[in] center Expansion point of \p box
 * @param[in] f_grad Certified interval gradient of the objective over \p box
 * @param[in] f_mid_lb Certified lower bound of `f(center)`
 * @param[in] f_best Current best feasible objective value (incumbent)
 * @param[in] cutoff_tol Tolerance subtracted from \p f_best for pruning/contraction
 * @param[in,out] best_lb Running best certified lower bound on the box
 * @return True if the box survives pruning and contraction, false if it can be discarded
 */
template <int K, int MaxDim, typename ConstraintsTuple>
__device__ __forceinline__
bool contract_lagrangian(const ConstraintsTuple& cs,
                         interval32* box,
                         int dim,
                         const float* center,
                         const interval32* f_grad,
                         float f_mid_lb,
                         float f_best,
                         float cutoff_tol,
                         float& best_lb)
{
    constexpr size_t N = std::tuple_size<ConstraintsTuple>::value;
    if constexpr (N == 0)
    {
        return true;
    }
    else
    {
        return contract_lagrangian_impl<K, MaxDim>(
            cs, box, dim, center, f_grad, f_mid_lb, f_best, cutoff_tol, best_lb,
            std::make_index_sequence<N>{});
    }
}

} // namespace internal

} // namespace posce
