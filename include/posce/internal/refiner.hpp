#pragma once

#ifndef __CUDACC_RTC__
#include <tuple>
#include <cuda_runtime.h>
#endif

#include "interval_math.hpp"
#include "interval_ad.hpp"

namespace posce
{

namespace internal
{

/**
 * \brief Evaluates a single constraint at a point and appends a normalized Jacobian row if active
 *
 * Computes `g(pt)` and updates \p max_viol. If the constraint is violated (`g(pt).ub > 0`)
 * or, when \p include_near_active is set, within ~1e-2 Euclidean distance of the constraint
 * surface (`g(pt).ub > -1e-2 * ||grad g||`), appends the unit-normalized gradient row to
 * \p J_out and the scaled violation to \p r_out.
 *
 * @tparam K Maximum number of partial derivatives computed per AD pass
 * @tparam MaxDim Compile-time upper bound on problem dimensionality
 * @tparam Constraint Functor type of the constraint function `g(x) <= 0`
 * @param[in] g Constraint functor
 * @param[in] pt Point coordinates at which to evaluate \p g
 * @param[in] pt_box Point-interval representation of \p pt for AD evaluation
 * @param[in] dim Active dimensionality of the problem
 * @param[in] include_near_active If true, include constraints near the boundary as well as violated ones
 * @param[in,out] max_viol Running maximum upper-bound violation across constraints
 * @param[out] r_out Array of normalized constraint violations `max(0, g.ub) / ||grad g||`
 * @param[out] J_out Matrix of unit-norm constraint gradient rows
 * @param[in,out] m Current number of rows populated in \p r_out and \p J_out
 */
template <int K, int MaxDim, typename Constraint>
__device__ __forceinline__
void eval_constraint_row(const Constraint& g,
                         const float* pt,
                         interval32* pt_box,
                         int dim,
                         bool include_near_active,
                         float& max_viol,
                         float* r_out,
                         float (*J_out)[MaxDim],
                         int& m)
{
    interval32 val = g(point_interval_vec{ pt });
    if (val.empty() || !isfinite(val.ub))
    {
        return;
    }
    max_viol = fmaxf(max_viol, val.ub);

    // skip strictly satisfied constraints when only violated ones are requested
    if (val.ub <= 0.0f && !include_near_active)
    {
        return;
    }

    // evaluate scalar midpoint gradient via AD
    float row_grad[MaxDim];
    float norm2 = 0.0f;
    for (int base = 0; base < dim; base += K)
    {
        interval32_ad_gradient<K> view{ pt_box, base };
        interval32_ad<K> dg = g(view);
        for (int j = 0; j < K && base + j < dim; ++j)
        {
            float gj = midpoint(dg.d[j]);
            if (!isfinite(gj))
            {
                return;
            }
            row_grad[base + j] = gj;
            norm2 += gj * gj;
        }
    }

    // ignore near-flat constraints whose gradients cannot be reliably normalized
    if (!(norm2 > 1e-14f) || !isfinite(norm2))
    {
        return;
    }

    float norm     = sqrtf(norm2);
    float inv_norm = 1.0f / norm;

    // include if violated (ub > 0) or within ~1e-2 Euclidean distance of constraint surface
    if (val.ub > 0.0f || (include_near_active && val.ub > -1e-2f * norm))
    {
        r_out[m] = fmaxf(0.0f, val.ub) * inv_norm;
        for (int d = 0; d < dim; ++d)
        {
            J_out[m][d] = row_grad[d] * inv_norm;
        }
        ++m;
    }
}

/**
 * \brief Collects violated (and optionally near-active) constraint rows at a point
 *
 * Builds the point-interval box for \p pt and evaluates every constraint in \p cs,
 * populating \p r_out and \p J_out with unit-norm equilibrated rows.
 *
 * @tparam K Maximum number of partial derivatives computed per AD pass
 * @tparam MaxDim Compile-time upper bound on problem dimensionality
 * @tparam ConstraintsTuple Tuple type holding inequality constraint functors `g_i(x) <= 0`
 * @tparam Is Compile-time index sequence `0 .. N-1`
 * @param[in] cs Tuple of inequality constraint functors
 * @param[in] pt Point coordinates
 * @param[in,out] pt_box Scratch buffer populated with point intervals for \p pt
 * @param[in] dim Active dimensionality of the problem
 * @param[in] include_near_active If true, include near-active constraints in addition to violated ones
 * @param[out] max_viol_out Maximum upper-bound violation observed across all constraints
 * @param[out] r_out Normalized constraint violations
 * @param[out] J_out Unit-norm constraint Jacobian rows
 * @return Number of active/violated rows written to \p r_out and \p J_out
 */
template <int K, int MaxDim, typename ConstraintsTuple, size_t... Is>
__device__ __forceinline__
int eval_violated_or_active(const ConstraintsTuple& cs,
                            const float* pt,
                            interval32* pt_box,
                            int dim,
                            bool include_near_active,
                            float& max_viol_out,
                            float* r_out,
                            float (*J_out)[MaxDim],
                            std::index_sequence<Is...>)
{
    for (int d = 0; d < dim; ++d)
    {
        pt_box[d] = interval32{ pt[d], pt[d] };
    }

    int   m        = 0;
    float max_viol = -INFINITY;

    (eval_constraint_row<K, MaxDim>(
         std::get<Is>(cs), pt, pt_box, dim, include_near_active,
         max_viol, r_out, J_out, m), ...);

    max_viol_out = max_viol;
    return m;
}

/**
 * \brief Solves the damped Gram linear system `(J * J^T + damping * I) * coeff = rhs`
 *
 * Uses Gaussian elimination with partial pivoting and back-substitution on the
 * small `m x m` symmetric positive-definite Gram matrix formed from unit-norm
 * Jacobian rows \p J.
 *
 * @tparam MaxN Compile-time upper bound on the number of active rows
 * @tparam MaxDim Compile-time upper bound on problem dimensionality
 * @param[in] m Active row count (`m <= MaxN`)
 * @param[in] dim Active dimensionality of the problem
 * @param[in] J Unit-norm Jacobian rows (`m x dim`)
 * @param[in] rhs Right-hand side vector of length \p m
 * @param[in] damping Levenberg-Marquardt diagonal regularization added to `J * J^T`
 * @param[out] coeff_out Solution vector of length \p m
 * @return True if the system solved cleanly with finite outputs, false if singular or non-finite
 */
template <int MaxN, int MaxDim>
__device__ __forceinline__
bool solve_gram_system(int m,
                       int dim,
                       const float (*J)[MaxDim],
                       const float* rhs,
                       float damping,
                       float* coeff_out)
{
    // rows of J are already unit-norm equilibrated, so diagonal entries of J * J^T are ~1.0
    float A[MaxN][MaxN + 1];
    for (int r = 0; r < m; ++r)
    {
        for (int c = 0; c <= r; ++c)
        {
            float dot = 0.0f;
            for (int d = 0; d < dim; ++d)
            {
                dot += J[r][d] * J[c][d];
            }
            A[r][c] = dot;
            A[c][r] = dot;
        }
        A[r][r] += damping;
        A[r][m]  = rhs[r];
    }

    // forward elimination with partial pivoting
    for (int p = 0; p < m; ++p)
    {
        int   piv     = p;
        float max_val = fabsf(A[p][p]);
        for (int r = p + 1; r < m; ++r)
        {
            float v = fabsf(A[r][p]);
            if (v > max_val)
            {
                max_val = v;
                piv     = r;
            }
        }
        if (!(max_val > 1e-10f) || !isfinite(max_val))
        {
            return false;
        }
        if (piv != p)
        {
            for (int c = p; c <= m; ++c)
            {
                float tmp = A[p][c];
                A[p][c]   = A[piv][c];
                A[piv][c] = tmp;
            }
        }
        float inv_piv = 1.0f / A[p][p];
        for (int r = p + 1; r < m; ++r)
        {
            float factor = A[r][p] * inv_piv;
            for (int c = p + 1; c <= m; ++c)
            {
                A[r][c] -= factor * A[p][c];
            }
        }
    }

    // back-substitution
    for (int r = m - 1; r >= 0; --r)
    {
        float sum = A[r][m];
        for (int c = r + 1; c < m; ++c)
        {
            sum -= A[r][c] * coeff_out[c];
        }
        coeff_out[r] = sum / A[r][r];
        if (!isfinite(coeff_out[r]))
        {
            return false;
        }
    }
    return true;
}

/**
 * \brief Tests whether a candidate point reduces scale-invariant constraint violation
 *
 * Compares \p cand against \p pt using a sum of squared relative violations, where
 * each constraint is normalized by `max(1, |g(cand).ub|, |g(pt).ub|)` so poorly
 * scaled constraints do not dominate the line-search merit function.
 *
 * @tparam ConstraintsTuple Tuple type holding inequality constraint functors
 * @param[in] constraints Tuple of inequality constraint functors
 * @param[in] cand Trial point after taking a damped restoration step
 * @param[in] pt Current point before the step
 * @return True if \p cand has strictly lower relative violation merit than \p pt
 */
template <typename ConstraintsTuple>
__device__ __forceinline__
bool reduces_violation_merit(const ConstraintsTuple& constraints,
                             const float* cand,
                             const float* pt)
{
    float new_merit = 0.0f;
    float old_merit = 0.0f;

    auto accum_merit = [&](const auto& c_fn) {
        interval32 iv_new = c_fn(point_interval_vec{ cand });
        interval32 iv_old = c_fn(point_interval_vec{ pt });
        float scale = fmaxf(1.0f, fmaxf(fabsf(iv_new.ub), fabsf(iv_old.ub)));
        if (!iv_new.empty() && isfinite(iv_new.ub) && iv_new.ub > 0.0f)
        {
            float vn = iv_new.ub / scale;
            new_merit += vn * vn;
        }
        if (!iv_old.empty() && isfinite(iv_old.ub) && iv_old.ub > 0.0f)
        {
            float vo = iv_old.ub / scale;
            old_merit += vo * vo;
        }
    };

    std::apply([&](const auto&... c_fns) { (accum_merit(c_fns), ...); }, constraints);
    return new_merit < old_merit;
}

/**
 * \brief Projects an infeasible point onto the feasible set via damped Gauss-Newton
 *
 * Repeatedly computes the minimum-norm Newton step `step = -J^T * (J * J^T + mu * I)^{-1} * r`
 * over the violated constraints, with a slight target overshoot (`1.02 * r + 1e-6`) to push
 * into the strict feasible interior. Each iteration uses a backtracking line search clamped
 * to \p domain, accepting steps that either achieve feasibility or lower violation merit.
 *
 * @tparam K Maximum number of partial derivatives computed per AD pass
 * @tparam MaxDim Compile-time upper bound on problem dimensionality
 * @tparam MaxN Compile-time upper bound on the number of constraints (at least 1)
 * @tparam ConstraintsTuple Tuple type holding inequality constraint functors
 * @param[in] constraints Tuple of inequality constraint functors
 * @param[in,out] pt Candidate point updated in place toward feasibility
 * @param[in,out] pt_box Scratch buffer for point-interval AD evaluation
 * @param[in] domain Domain bounds for each independent variable
 * @param[in] dim Active dimensionality of the problem
 * @param[in] gn_iters Maximum number of Gauss-Newton restoration iterations
 * @return True if \p pt is certified feasible upon return, false otherwise
 */
template <int K, int MaxDim, int MaxN, typename ConstraintsTuple>
__device__ __forceinline__
bool restore_feasibility(const ConstraintsTuple& constraints,
                         float* pt,
                         interval32* pt_box,
                         const interval32* domain,
                         int dim,
                         int gn_iters)
{
    constexpr size_t N_raw = std::tuple_size<ConstraintsTuple>::value;
    if constexpr (N_raw == 0)
    {
        return true;
    }
    else
    {
        if (point_feasible(constraints, pt))
        {
            return true;
        }

        float r_viol[MaxN];
        float J[MaxN][MaxDim];
        float coeff[MaxN];
        float step_vec[MaxDim];
        float cand[MaxDim];

        for (int it = 0; it < gn_iters; ++it)
        {
            float max_viol = INFINITY;
            int m = eval_violated_or_active<K, MaxDim>(
                constraints, pt, pt_box, dim, false, max_viol, r_viol, J,
                std::make_index_sequence<N_raw>{});

            if (max_viol <= 0.0f && point_feasible(constraints, pt))
            {
                return true;
            }
            if (m == 0)
            {
                return false;
            }

            // overshoot violation slightly so the step lands cleanly inside the feasible interior
            for (int r = 0; r < m; ++r)
            {
                r_viol[r] = r_viol[r] * 1.02f + 1e-6f;
            }

            if (!solve_gram_system<MaxN, MaxDim>(m, dim, J, r_viol, 1e-6f, coeff))
            {
                return false;
            }

            // minimum-norm Newton step: step_vec = -J^T * coeff
            for (int d = 0; d < dim; ++d)
            {
                float s = 0.0f;
                for (int r = 0; r < m; ++r)
                {
                    s -= J[r][d] * coeff[r];
                }
                step_vec[d] = s;
            }

            // backtracking line search clamped to domain
            float damping  = 1.0f;
            bool  improved = false;
            for (int bt = 0; bt < 8; ++bt)
            {
                for (int d = 0; d < dim; ++d)
                {
                    cand[d] = fminf(fmaxf(pt[d] + damping * step_vec[d], domain[d].lb), domain[d].ub);
                }

                if (point_feasible(constraints, cand))
                {
                    for (int d = 0; d < dim; ++d) pt[d] = cand[d];
                    return true;
                }

                if (reduces_violation_merit(constraints, cand, pt))
                {
                    for (int d = 0; d < dim; ++d) pt[d] = cand[d];
                    improved = true;
                    break;
                }

                damping *= 0.5f;
            }

            if (!improved)
            {
                break;
            }
        }

        return point_feasible(constraints, pt);
    }
}

/**
 * \brief Evaluates the objective value and scalar midpoint gradient at a point
 *
 * Wraps \p pt as point intervals and runs AD in chunks of size \p K to populate
 * \p f_val_out and \p grad_out.
 *
 * @tparam K Maximum number of partial derivatives computed per AD pass
 * @tparam Objective Functor type of the objective function
 * @param[in] f Objective functor
 * @param[in] pt Point coordinates
 * @param[in,out] pt_box Scratch buffer populated with point intervals for \p pt
 * @param[in] dim Active dimensionality of the problem
 * @param[out] f_val_out Certified point-interval evaluation `f(pt)`
 * @param[out] grad_out Scalar midpoint gradient of \p f at \p pt
 * @return True if both `f(pt)` and all partial derivatives are valid and finite, false otherwise
 */
template <int K, typename Objective>
__device__ __forceinline__
bool eval_point_objective_grad(const Objective& f,
                               const float* pt,
                               interval32* pt_box,
                               int dim,
                               interval32& f_val_out,
                               float* grad_out)
{
    for (int i = 0; i < dim; ++i)
    {
        pt_box[i] = interval32{ pt[i], pt[i] };
    }

    f_val_out = EmptyInterval32();
    for (int base = 0; base < dim; base += K)
    {
        interval32_ad_gradient<K> view{ pt_box, base };
        interval32_ad<K> r = f(view);
        if (r.val.empty() || !isfinite(r.val.ub))
        {
            return false;
        }
        if (base == 0)
        {
            f_val_out = r.val;
        }
        for (int j = 0; j < K && base + j < dim; ++j)
        {
            float gj = midpoint(r.d[j]);
            if (!isfinite(gj))
            {
                return false;
            }
            grad_out[base + j] = gj;
        }
    }
    return true;
}

/**
 * \brief Computes a tangent-space projected descent direction at the current point
 *
 * Starts from the normalized steepest-descent direction `-g / ||g||`. When
 * constraints are present, gathers violated and near-active constraints and
 * solves `(J * J^T + mu * I) * lam = -J * (g / ||g||)` to project out components
 * pointing into active boundaries (retaining only positive multipliers `lam > 0`).
 *
 * @tparam K Maximum number of partial derivatives computed per AD pass
 * @tparam MaxDim Compile-time upper bound on problem dimensionality
 * @tparam MaxN Compile-time upper bound on the number of constraints (at least 1)
 * @tparam ConstraintsTuple Tuple type holding inequality constraint functors
 * @param[in] constraints Tuple of inequality constraint functors
 * @param[in] x Current feasible point
 * @param[in,out] pt_box Scratch buffer for point-interval AD evaluation
 * @param[in] g Objective gradient at \p x
 * @param[in] dim Active dimensionality of the problem
 * @param[out] dir_out Resulting descent direction vector
 * @param[out] dir_norm_out Euclidean norm of \p dir_out
 * @return True if a valid non-zero descent direction was found, false if stationary/degenerate
 */
template <int K, int MaxDim, int MaxN, typename ConstraintsTuple>
__device__ __forceinline__
bool compute_projected_descent_dir(const ConstraintsTuple& constraints,
                                   const float* x,
                                   interval32* pt_box,
                                   const float* g,
                                   int dim,
                                   float* dir_out,
                                   float& dir_norm_out)
{
    constexpr size_t N_raw = std::tuple_size<ConstraintsTuple>::value;

    float g_norm2 = 0.0f;
    for (int d = 0; d < dim; ++d)
    {
        g_norm2 += g[d] * g[d];
    }
    if (!(g_norm2 > 1e-16f) || !isfinite(g_norm2))
    {
        return false;
    }

    float inv_gn = 1.0f / sqrtf(g_norm2);
    for (int d = 0; d < dim; ++d)
    {
        dir_out[d] = -g[d] * inv_gn;
    }

    // project normalized gradient onto the tangent space of violated/near-active constraints
    if constexpr (N_raw > 0)
    {
        float r_act[MaxN];
        float J[MaxN][MaxDim];
        float rhs[MaxN];
        float lam[MaxN];
        float max_viol = -INFINITY;

        int m = eval_violated_or_active<K, MaxDim>(
            constraints, x, pt_box, dim, true, max_viol, r_act, J,
            std::make_index_sequence<N_raw>{});

        if (m > 0)
        {
            for (int r = 0; r < m; ++r)
            {
                float dot = 0.0f;
                for (int d = 0; d < dim; ++d)
                {
                    dot += (g[d] * inv_gn) * J[r][d];
                }
                rhs[r] = -dot;
            }

            if (solve_gram_system<MaxN, MaxDim>(m, dim, J, rhs, 1e-6f, lam))
            {
                for (int d = 0; d < dim; ++d)
                {
                    float p_grad = g[d] * inv_gn;
                    for (int r = 0; r < m; ++r)
                    {
                        if (lam[r] > 0.0f)
                        {
                            p_grad += lam[r] * J[r][d];
                        }
                    }
                    dir_out[d] = -p_grad;
                }
            }
        }
    }

    float dir_norm2 = 0.0f;
    for (int d = 0; d < dim; ++d)
    {
        dir_norm2 += dir_out[d] * dir_out[d];
    }
    if (!(dir_norm2 > 1e-16f) || !isfinite(dir_norm2))
    {
        return false;
    }

    dir_norm_out = sqrtf(dir_norm2);
    return true;
}

/**
 * \brief Locally refines an incumbent candidate to tighten the feasible upper bound
 *
 * Runs a two-phase local refinement starting from \p d_x:
 *   1. Clamps \p d_x to \p domain and projects it onto the feasible set via damped
 *      Gauss-Newton feasibility restoration. If restoration fails, writes `INFINITY`
 *      to \p d_f_ub and exits.
 *   2. Performs up to \p max_iters iterations of tangent-space projected gradient
 *      descent with backtracking line search and curved-boundary restoration,
 *      accepting only strictly feasible steps that reduce the certified upper bound
 *      `f(x).ub`.
 *
 * @tparam K Maximum number of partial derivatives computed per AD pass
 * @tparam MaxDim Compile-time upper bound on problem dimensionality
 * @tparam Objective Functor type of the objective function
 * @tparam ConstraintsTuple Tuple type holding inequality constraint functors `g_i(x) <= 0`
 * @param[in] f Objective functor
 * @param[in] constraints Tuple of inequality constraint functors
 * @param[in,out] d_x Device buffer holding the initial candidate; overwritten with refined point
 * @param[in] domain Domain bounds for each independent variable
 * @param[in] dim Active dimensionality of the problem
 * @param[out] d_f_ub Certified upper bound `f(d_x).ub` of the refined point, or `INFINITY` if infeasible
 * @param[in] max_iters Maximum number of projected gradient descent iterations
 */
template <int K, int MaxDim, typename Objective, typename ConstraintsTuple>
__global__ void refine_incumbent_kernel(Objective f,
                                        ConstraintsTuple constraints,
                                        float* d_x,
                                        const interval32* domain,
                                        int dim,
                                        float* d_f_ub,
                                        int max_iters = 20)
{
    constexpr size_t N_raw = std::tuple_size<ConstraintsTuple>::value;
    constexpr int    MaxN  = (N_raw > 0) ? static_cast<int>(N_raw) : 1;

    float x[MaxDim];
    float x_try[MaxDim];
    float g[MaxDim];
    float dir[MaxDim];
    interval32 pt_box[MaxDim];

    // clamp initial candidate to domain and compute domain scale once
    float dom_scale = 0.0f;
    for (int i = 0; i < dim; ++i)
    {
        x[i]      = fminf(fmaxf(d_x[i], domain[i].lb), domain[i].ub);
        dom_scale = fmaxf(dom_scale, domain[i].ub - domain[i].lb);
    }

    // Phase 1: project infeasible candidate onto the feasible set
    if (!restore_feasibility<K, MaxDim, MaxN>(constraints, x, pt_box, domain, dim, 16))
    {
        *d_f_ub = INFINITY;
        return;
    }

    interval32 f_cur;
    if (!eval_point_objective_grad<K>(f, x, pt_box, dim, f_cur, g))
    {
        *d_f_ub = INFINITY;
        return;
    }

    // Phase 2: tangent-space projected gradient descent + curved-boundary restoration
    for (int iter = 0; iter < max_iters; ++iter)
    {
        float dir_norm = 0.0f;
        if (!compute_projected_descent_dir<K, MaxDim, MaxN>(
                constraints, x, pt_box, g, dim, dir, dir_norm))
        {
            break;
        }

        // cap initial step to 5% of the largest domain span
        float step_scale = fminf(1.0f, 0.05f * dom_scale / dir_norm);

        bool accepted = false;
        interval32 f_try;
        for (int bt = 0; bt < 8; ++bt)
        {
            for (int d = 0; d < dim; ++d)
            {
                x_try[d] = fminf(fmaxf(x[d] + step_scale * dir[d], domain[d].lb), domain[d].ub);
            }

            // restore feasibility in case the tangent step drifted off a curved boundary
            if (restore_feasibility<K, MaxDim, MaxN>(constraints, x_try, pt_box, domain, dim, 4))
            {
                f_try = f(point_interval_vec{ x_try });
                if (!f_try.empty() && isfinite(f_try.ub) && f_try.ub < f_cur.ub)
                {
                    accepted = true;
                    break;
                }
            }
            step_scale *= 0.25f;
        }

        if (!accepted)
        {
            break;
        }

        for (int d = 0; d < dim; ++d)
        {
            x[d] = x_try[d];
        }
        if (!eval_point_objective_grad<K>(f, x, pt_box, dim, f_cur, g))
        {
            f_cur = f_try;
            break;
        }
        if (f_try.ub < f_cur.ub)
        {
            f_cur = f_try;
        }
    }

    for (int i = 0; i < dim; ++i)
    {
        d_x[i] = x[i];
    }
    *d_f_ub = f_cur.ub;
}

} // namespace internal

} // namespace posce
