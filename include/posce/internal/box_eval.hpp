#pragma once

#include "interval_math.hpp"
#include "interval_ad.hpp"

#ifdef __CUDA_ARCH__
#define BOX_EVAL_PRAGMA_UNROLL _Pragma("unroll")
#else
#define BOX_EVAL_PRAGMA_UNROLL
#endif

namespace posce
{

namespace internal
{

/**
 * \brief Evaluation result for a candidate box
 */
struct BoxEvalResult
{
    interval32 f_box; ///< Objective value evaluated over a candidate box
    interval32 f_mid; ///< Objective value evaluated at center of candidate box
    bool keep;        ///< Flag whether to keep or discard the candidate 
};

/**
 * \brief Applies monotonicity clamping for minimization to a dimension interval
 * 
 * Uses the gradient and current position within the domain to determine if
 * the bounds can be collapsed, or if the interval can be discarded outright.
 * 
 * @param[in] x Interval representing bounds on an independent variable of the objective function
 * @param[in] g Interval partial derivative of objective function with respect to \p x
 * @param[in] domain Interval domain for independent variable \p x
 * @return A clamped interval based on the gradient and domain bounds, or an empty interval if it can be pruned outright.
 */
__device__ __forceinline__
interval32 monotonicity_clamp(const interval32& x, const interval32& g, const interval32& domain)
{
    interval32 clamped = x;
    if (g.lb > 0.0f)
    {
        // if the interval lower bound is greater than the domain lower bound,
        // and the gradient is strictly positive, then there must be lower 
        // objective function values below this interval lower bound, in which case
        // the current evaluation box should be discarded.
        if (x.lb > domain.lb)
        {
            return EmptyInterval32(); 
        }

        // the lower bound is at the domain edge, and since the gradient is
        // strictly positive, the upper bound can be collapsed.
        clamped.ub = clamped.lb;
    }
    else if (g.ub < 0.0f)
    {
        // if the interval upper bound is less than the domain upper bound
        // and the gradient is strictly negative, then there must be lower 
        // objective function values above this interval upper bound, in which
        // case the current evaluation box should be discarded.
        if (x.ub < domain.ub)
        {
            return EmptyInterval32();
        }

        // the upper bound is at the domain edge, and since the gradient
        // is strictly negative, the lower bound can be collapsed.
        clamped.lb = clamped.ub;
    }
    return clamped;
}

/**
 * \brief Returns the lower Baumann point of an interval
 * 
 * The Baumann point is an optimal center point for computing the mean-value form, 
 * chosen to maximize the resulting lower bound.
 *
 * \note Lower Baumann point is used for minimization problems.
 * @param[in] x An interval representing bounds on an independent variable of the objective function
 * @param[in] g Interval partial derivative of objective function with respect to \p x
 * @return The lower Baumann point of \p x when \p g spans zero and bounds are finite, or the midpoint of \p x otherwise.
 */
__device__ __forceinline__
float baumann_point(const interval32& x, const interval32& g)
{
    if (x.is_finite() && g.spans_zero())
    {
        float w = x.ub - x.lb;
        float denom = g.ub - g.lb;
        if (isfinite(denom) && isfinite(w) && denom > 0.0f)
        {
            float t = -g.lb / denom;
            return fminf(fmaxf(fmaf(t, w, x.lb), x.lb), x.ub);
        }
    }
    
    return midpoint(x);
}

/**
 * \brief Evaluates the objective function for a given candidate box, applying clamping and pruning as possible
 * 
 * Evaluates the objective function and uses monotonicity pruning and mean-value form to maximize
 * the resulting lower bound. Candidates found to be incapable of containing the global minima are
 * marked for pruning.
 * 
 * @tparam K The maximum number of partial derivatives per evaluation
 * @tparam Objective The functor type of the objective function
 * 
 * @param[in] f The objective function
 * @param[in,out] box The candidate box
 * @param[in] domain Domain of the independent variables of \p f
 * @param[in] dim The dimensionality of \p f
 * @param[in] allow_monotonicity Flag whether monotonicity pruning is applicable (based on constraint intervals)
 * @param[out] center The [Baumann] center of the candidate box
 * @param[out] grad Array of the partial derivatives of \p f w.r.t. each interval in \p box
 * @return The interval bounding f(box), the evaluation of f(center), and a flag whether to keep or discard the candidate
 */
template <int K, typename Objective>
__device__ __forceinline__
BoxEvalResult eval_box_and_prune(Objective&& f,
                                 interval32* box,
                                 const interval32* domain,
                                 int dim,
                                 bool allow_monotonicity,
                                 float* center,
                                 interval32* grad)
{
    interval32 f_out    = InfiniteInterval32();
    interval32 mv_delta = interval32{ 0.0f, 0.0f };
    bool mv_valid       = true;

    // we have to loop ceil(dim / K) iterations to
    // collect full gradient information
    for (int base = 0; base < dim; base += K)
    {
        // create gradient view for partial derivatives [base, base + K) 
        interval32_ad_gradient<K> view{ box, base };

        // evaluate objective function and partial derivatives
        interval32_ad<K> res = f(view);

        // if the result value is empty, return an empty result
        if (res.val.empty())
        {
            return BoxEvalResult{ EmptyInterval32(), EmptyInterval32(), false };
        }

        // since each iteration can change box intervals, the
        // result may change per iteration, so we merge the 
        // intervals to maintain the tightest bound
        f_out = intersection(f_out, res.val);
        if (f_out.empty())
        {
            return BoxEvalResult{ EmptyInterval32(), EmptyInterval32(), false };
        }

        BOX_EVAL_PRAGMA_UNROLL
        for (int j = 0; j < K; j++)
        {
            int idx = base + j;
            if (idx >= dim) break;

            // extract partial derivative
            interval32 g = res.d[j];
            grad[idx]    = g;

            // apply monotonicity clamping, if allowed (the intervals on all
            // constraints are strictly < 0.0)
            if (allow_monotonicity)
            {
                box[idx] = monotonicity_clamp(box[idx], g, domain[idx]);
                if (box[idx].empty())
                {
                    return BoxEvalResult{ EmptyInterval32(), EmptyInterval32(), false };
                }
            }

            // calculate the baumann point for this dimension
            center[idx] = baumann_point(box[idx], g);

            // if the mean-value sum has not become invalid, add the
            // contribution for this dimension
            mv_valid = mv_valid && box[idx].is_finite();
            if (mv_valid)
            {
                interval32 dx = box[idx] - interval32{ center[idx], center[idx] };
                mv_delta = mv_delta + g * dx;
            }
        }
    }

    // create an array-like view of point intervals from the [baumann] center
    point_interval_vec mid_view{ center };
    // evaluate the objective function at the center point
    interval32 f_mid = f(mid_view);

    // if we have a valid mean-value summation, then
    // calculate the mean-value form (f_centered) and
    // take the intersection with the evaluated result (f_out)
    if (mv_valid && !f_mid.empty())
    {
        interval32 f_centered = f_mid + mv_delta;
        if (!f_centered.empty())
        {
            f_out = intersection(f_out, f_centered);
            if (f_out.empty())
            {
                return BoxEvalResult{ EmptyInterval32(), f_mid, false };
            }
        }
    }

    return BoxEvalResult{ f_out, f_mid, true };
}

} // namespace internal

} // namespace posce

#undef BOX_EVAL_PRAGMA_UNROLL
