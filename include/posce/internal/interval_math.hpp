#pragma once
#ifndef __CUDACC_RTC__
#include <cstdint>
#include <cfloat>
#include <cuda_runtime.h>
#else
using int32_t  = int;
using uint32_t = unsigned int;
#ifndef INFINITY
#define INFINITY (__builtin_inff())
#endif
#ifndef FLT_MAX
#define FLT_MAX 0x1.fffffep+127f
#endif
#endif

#include "float_utils.hpp"
#include "math.hpp"

namespace posce
{

/**
 * \brief Represents an interval bounding a value
 * 
 * An interval32 represents lower and upper bounds on a value, and
 * all operations yield a new interval representing the lower / upper 
 * bounds on the operation over the entire interval. Every operation is 
 * performed with rounding semantics with the lower bound rounding
 * toward -inf and the upper bound rounding toward +inf, guaranteeing
 * that the true value is spanned by the interval representation.
 * 
 * Note that operations on empty intervals result in empty intervals.
 * 
 */
struct alignas(8) interval32
{
    float lb; ///< lower bound
    float ub; ///< upper bound

    /**
     * \brief Creates an interval with lb = ub = \p x
     * @param[in] x The value for this point interval
     */
    __host__ __device__ 
    constexpr interval32(float x) 
        : lb(x), ub(x) 
    {}

    /**
     * \brief Creates an interval [ \p _lb, \p _ub ]
     * @param[in] _lb Lower bound value
     * @param[in] _ub Upper bound value
     */
    __host__ __device__
    constexpr interval32(float _lb, float _ub)
        : lb(_lb), ub(_ub)
    {}

    // restore the default constructor
    interval32() = default;

    /**
     * \brief Check if an interval is empty
     * 
     * An empty interval is defined by lb > ub, and is
     * typically instantiated as lb = +inf, ub = -inf.
     * 
     * @return true if this is an empty interval, false otherwise
     */
    __host__ __device__ __forceinline__
    bool empty() const
    {
        return !(lb <= ub);
    }

    /**
     * \brief Check if interval is the zero interval
     * 
     * The zero interval has lb == ub == 0.0.
     * 
     * @return true if this is a zero interval, false otherwise
     */
    __host__ __device__ __forceinline__
    bool is_zero() const
    {
        return lb == 0.0f && ub == 0.0f;
    }

    /**
     * \brief Check if this interval spans zero
     * @return true if zero is included in this interval, false otherwise
     */
    __host__ __device__ __forceinline__
    bool spans_zero() const
    {
        return lb <= 0.0f && ub >= 0.0f;
    }

    /**
     * \brief Determine if an interval is finite
     * @return True if both interval bounds are finite
     */
    __host__ __device__ __forceinline__
    bool is_finite() const
    {
        return isfinite(lb) && isfinite(ub);
    }    
};

__device__ __host__ constexpr interval32 EmptyInterval32()    { return { INFINITY, -INFINITY }; } ///< The standard empty interval
__device__ __host__ constexpr interval32 InfiniteInterval32() { return { -INFINITY, INFINITY }; } ///< The infinite interval
__device__ __host__ constexpr interval32 ZeroInterval()       { return { 0.0f, 0.0f }; }          ///< The zero interval

/**
 * \brief Represents an interval pair resulting from bisecting an interval
 */
struct interval32_pair
{
    interval32 left;  ///< The "left" or "low" interval
    interval32 right; ///< The "right" or "high" interval

    /**
     * \brief Instantiates an interval pair
     * @param[in] _left The left interval
     * @param[in] _right The right interval
     */
    __host__ __device__
    interval32_pair(const interval32& _left, const interval32& _right)
        : left(_left), right(_right)
    {}
};

/**
 * \brief Calculates the midpoint of an interval
 * @param[in] x An interval for which to find the midpoint
 * @return The interval midpoint; logically (lb + ub) / 2
 */
__device__ __host__ __forceinline__
float midpoint(const interval32& x)
{
    // avoid (x.lb + x.ub) to prevent overflow
    return 0.5f * x.lb + 0.5f * x.ub;
}

/**
 * \brief Bisect an interval into two equal width intervals
 * @param[in] x The interval to be bisected
 * @return An interval_pair representing the bisected interval. An empty interval becomes two empty intervals.
 */
__device__ __forceinline__
interval32_pair split(const interval32& x)
{
    if (x.empty())
    {
        return interval32_pair{ EmptyInterval32(), EmptyInterval32() };
    }

    float mid = midpoint(x);
    return interval32_pair
    {
        interval32{ x.lb, mid },
        interval32{ mid, x.ub }
    };
}

/**
 * \brief Compute the intersection of two intervals
 * @param[in] a Any interval
 * @param[in] b Any interval
 * @return A new interval defined by [max(a.lb, b.lb), min(a.ub, b.ub)]
 */
__device__ __forceinline__
interval32 intersection(const interval32& a, const interval32& b)
{
    return interval32{ fmaxf(a.lb, b.lb), fminf(a.ub, b.ub) };    
}

/**
 * \brief Negate an interval
 * @param[in] x An interval to be negated
 * @return A new interval with lb = -x.ub and ub = -x.lb
 */
__device__ __forceinline__
interval32 operator-(const interval32& x)
{
    return interval32
    {
        -x.ub,
        -x.lb
    };
}

/**
 * \brief Add two intervals
 * @param[in] a Any interval32
 * @param[in] b Any interval32
 * @return The new interval [a.lb + b.lb, a.ub + b.ub]
 */
__device__ __forceinline__
interval32 operator+(const interval32& a, const interval32& b)
{
    if ( a.empty() || b.empty() )
    {
        return EmptyInterval32();
    }

    return interval32
    {
        __fadd_rd(a.lb, b.lb),
        __fadd_ru(a.ub, b.ub)
    };
}

/**
 * \brief Subtract two intervals
 * @param[in] a Any interval32
 * @param[in] b Any interval32
 * @return The new interval [a.lb - b.ub, a.ub - b.lb]
 */
__device__ __forceinline__
interval32 operator-(const interval32& a, const interval32& b)
{
    if ( a.empty() || b.empty() )
    {
        return EmptyInterval32();
    }

    return interval32
    {
        __fsub_rd(a.lb, b.ub),
        __fsub_ru(a.ub, b.lb)
    };
}    

/**
 * \brief Multiply two intervals
 * @param[in] a Any interval32
 * @param[in] b Any interval32
 * @return The new interval [min(a.lb * b.lb, a.lb * b.ub, a.ub * b.lb, a.ub * b.ub), max(a.lb * b.lb, a.lb * b.ub, a.ub * b.lb, a.ub * b.ub)]
 */
__device__ __forceinline__
interval32 operator*(const interval32& a, const interval32& b)
{
    if ( a.empty() || b.empty() )
    {
        return EmptyInterval32();
    }

    if ( a.is_zero() || b.is_zero() )
    {
        return ZeroInterval();
    }

    return interval32
    {
        fminf(fminf(__fmul_rd(a.lb, b.lb), __fmul_rd(a.lb, b.ub)), 
              fminf(__fmul_rd(a.ub, b.lb), __fmul_rd(a.ub, b.ub))), 
        fmaxf(fmaxf(__fmul_ru(a.lb, b.lb), __fmul_ru(a.lb, b.ub)), 
              fmaxf(__fmul_ru(a.ub, b.lb), __fmul_ru(a.ub, b.ub)))
    };
}    

/**
 * \brief Divide interval \p a by interval \p b
 * \note if \p b spans zero, the result must be the infinite interval
 * @param[in] a Any interval
 * @param[in] b Any interval
 * @return If b does not span zero, then the new interval [min(a.lb / b.lb, a.lb / b.ub, a.ub / b.lb, a.ub / b.ub), max(a.lb / b.lb, a.lb / b.ub, a.ub / b.lb, a.ub / b.ub)]
 */
__device__ __forceinline__
interval32 operator/(const interval32& a, const interval32& b)
{
    if ( a.empty() || b.empty() )
    {
        return EmptyInterval32();
    }

    if (b.spans_zero())
    {
        return InfiniteInterval32();
    }

    return interval32
    {
        fminf(fminf(__fdiv_rd(a.lb, b.lb), __fdiv_rd(a.lb, b.ub)), 
              fminf(__fdiv_rd(a.ub, b.lb), __fdiv_rd(a.ub, b.ub))), 
        fmaxf(fmaxf(__fdiv_ru(a.lb, b.lb), __fdiv_ru(a.lb, b.ub)), 
              fmaxf(__fdiv_ru(a.ub, b.lb), __fdiv_ru(a.ub, b.ub)))
    };
}    

/**
 * \brief Returns the interval for \p x * \p x
 * \note Using this function rather than simply "x * x" is more efficient
 * @param[in] x Any interval
 * @return The new interval representing x * x
 */
__device__ __forceinline__
interval32 sqr(const interval32& x)
{
    if ( x.empty() )
    {
        return EmptyInterval32();
    }

    float low  = (x.spans_zero()) ? 0.0f : fminf(fabsf(x.lb), fabsf(x.ub));
    float high = fmaxf(fabsf(x.lb), fabsf(x.ub));

    return interval32
    {
        __fmul_rd(low, low),
        __fmul_ru(high, high)
    };
}

/**
 * \brief Scalar \p x * \p x
 * 
 * This is a convenience function to allow objective function functors
 * to be evaluated over float values.
 * 
 * @param[in] x Any value
 * @return x * x
 */
__host__ __device__ __forceinline__
float sqr(float x) 
{ 
    return x * x; 
}

/**
 * \brief Evaluate the square root over an interval
 * @param[in] x Any interval
 * @return If x.ub < 0, returns an empty interval; if x.lb < 0, returns [0, sqrt(ub)], else returns [sqrt(lb), sqrt(ub)]
 */
__device__ __forceinline__
interval32 sqrt(const interval32& x)
{
    if (x.empty() || x.ub < 0.0f)
    {
        return EmptyInterval32();
    }

    return interval32
    {
        x.lb >= 0.0f ? __fsqrt_rd(x.lb) : 0.0f,
        __fsqrt_ru(x.ub)
    };
}

/**
 * \brief Evaluate the exponential function over an interval
 * @param[in] x Any interval
 * @return A new interval representing exp( \p x )
 */
__device__ __forceinline__
interval32 exp(const interval32& x)
{
    if (x.empty())
    {
        return EmptyInterval32();
    }

    // first exponentiate lower bound
    float e_lb = expf(x.lb);
    // expf does not support _ru/_rd rounding semantics, so we have to
    // adjust manually. If e_lb is finite, round down conservatively,
    // clamping to zero (e^-inf = 0); otherwise, if e_lb is non-finite, but
    // x.lb is finite, create a lower bound several ULP from FLT_MAX,
    // otherwise, lb is +inf
    float lb = isfinite(e_lb) ? fmaxf(0.0f, internal::ulp_down(e_lb, 5))
                              : (isfinite(x.lb) ? internal::ulp_down(FLT_MAX, 5) : INFINITY);

    return interval32
    {
        lb,
        internal::ulp_up(expf(x.ub), 5)  // OK if this is +inf
    };
}

/**
 * \brief Evaluate natural log over interval
 * @param[in] x Any interval
 * @return A new interval representing log( \p x )
 */
__device__ __forceinline__
interval32 log(const interval32& x)
{
    if (x.empty() || x.ub <= 0.0f)
    {
        return EmptyInterval32();
    }

    // logf does not support rounding modes, so we use
    // ulp_{up, down} to maintain envelope
    return interval32
    {
        (x.lb <= 0.0f) ? -INFINITY : internal::ulp_down(logf(x.lb), 3),
        internal::ulp_up(logf(x.ub), 3)
    };
}

/**
 * \brief Evaluate x^n for integer n
 * @param[in] x Any interval
 * @param[in] n Any finite integer exponent
 * @return A new interval representing x^n
 */
__device__ __forceinline__
interval32 pow(const interval32& x, int n)
{
    if (x.empty())
    {
        return EmptyInterval32();
    }

    // special case: x^0 = 1.0
    if (n == 0)
    {
        return { 1.0f, 1.0f };
    }

    // convert exponent to absolute value; if n < 0, note that
    // static_cast<uint32_t>(n) = 2^32 + n, and -(2^32 + n) = -n (mod 2^32) = |n|
    uint32_t k = (n < 0) ? -static_cast<uint32_t>(n) : static_cast<uint32_t>(n);

    // even powers have nice properties, particularly
    // when the interval spans zero.
    if (n % 2 == 0) // even power
    {
        float low  = (x.spans_zero()) ? 0.0f : fminf(fabsf(x.lb), fabsf(x.ub));
        float high = fmaxf(fabsf(x.lb), fabsf(x.ub));

        float c_low  = internal::pow_rd(low, k);
        float c_high = internal::pow_ru(high, k); 

        if (n > 0)
        {
            return interval32{ c_low, c_high };
        }
        else if (c_high == 0.0f)
        {
            return EmptyInterval32();
        }
        else
        {
            return interval32
            {
                __fdiv_rd(1.0f, c_high),
                __fdiv_ru(1.0f, c_low)
            };
        }
    }
    else          // odd power
    {
        float low  = (x.lb < 0.0f) ? -internal::pow_ru(-x.lb, k) : internal::pow_rd(x.lb, k);
        float high = (x.ub < 0.0f) ? -internal::pow_rd(-x.ub, k) : internal::pow_ru(x.ub, k);

        if (n > 0)
        {
            return { low, high };
        }
        else if (x.is_zero())
        {
            return EmptyInterval32();
        }
        else if (x.spans_zero())
        {
            return InfiniteInterval32();
        }
        else
        {
            return interval32
            {
                __fdiv_rd(1.0f, high),
                __fdiv_ru(1.0f, low)
            };
        }
    }
}

/**
 * \brief Evaluate x^n for interval x
 * @param[in] x Any interval
 * @param[in] n Any finite float exponent
 * @return A new interval representing x^n
 */
__device__ __forceinline__
interval32 pow(const interval32& x, float n)
{
    return exp(n * log(x));
}

/**
 * \brief Evaluate sine over interval
 * @param[in] x Any interval
 * @return A new interval representing the lower/upper bounds of sine over interval \p x
 */
__device__ __forceinline__
interval32 sin(const interval32& x)
{
    if (x.empty())
    {
        return EmptyInterval32();
    }

    double diff = static_cast<double>(x.ub) - static_cast<double>(x.lb);

    if (!(fabsf(x.lb) <= 1e6f && fabsf(x.ub) <= 1e6f) || diff >= 6.2831853071795865)
    {
        return interval32{ -1.0f, 1.0f };
    }

    int32_t q_lo = static_cast<int32_t>(floor(static_cast<double>(x.lb) * internal::TWO_OVER_PI));
    int32_t q_hi = static_cast<int32_t>(floor(static_cast<double>(x.ub) * internal::TWO_OVER_PI));

    bool hits_max = ((q_lo - 1) >> 2) < ((q_hi - 1) >> 2); // sin == +1 at 4k + 1
    bool hits_min = ((q_lo - 3) >> 2) < ((q_hi - 3) >> 2); // sin == -1 at 4k + 3

    float s_lo = sinf(x.lb);
    float s_hi = sinf(x.ub);

    float lb = hits_min ? -1.0f : fmaxf(-1.0f, internal::ulp_down(fminf(s_lo, s_hi), 5));
    float ub = hits_max ?  1.0f : fminf( 1.0f, internal::ulp_up(  fmaxf(s_lo, s_hi), 5));

    return interval32{ lb, ub };
}

/**
 * \brief Evaluate cosine over interval
 * @param[in] x Any interval
 * @return A new interval representing the lower/upper bounds of cosine over interval \p x
 */
__device__ __forceinline__
interval32 cos(const interval32& x)
{
    if (x.empty())
    {
        return EmptyInterval32();
    }

    double diff = static_cast<double>(x.ub) - static_cast<double>(x.lb);

    if (!(fabsf(x.lb) <= 1e6f && fabsf(x.ub) <= 1e6f) || diff >= internal::TWO_PI)
    {
        return interval32{ -1.0f, 1.0f };
    }

    int32_t q_lo = static_cast<int32_t>(floor(static_cast<double>(x.lb) * internal::TWO_OVER_PI));
    int32_t q_hi = static_cast<int32_t>(floor(static_cast<double>(x.ub) * internal::TWO_OVER_PI));

    bool hits_max = ((q_lo - 0) >> 2) < ((q_hi - 0) >> 2); // cos == +1 at 4k + 0
    bool hits_min = ((q_lo - 2) >> 2) < ((q_hi - 2) >> 2); // cos == -1 at 4k + 2

    float c_lo = cosf(x.lb);
    float c_hi = cosf(x.ub);

    float lb = hits_min ? -1.0f : fmaxf(-1.0f, internal::ulp_down(fminf(c_lo, c_hi), 5));
    float ub = hits_max ?  1.0f : fminf( 1.0f, internal::ulp_up(  fmaxf(c_lo, c_hi), 5));

    return interval32{ lb, ub };
}

} // namespace posce
