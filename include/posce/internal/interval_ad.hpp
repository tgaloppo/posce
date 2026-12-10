#pragma once
#include "interval_math.hpp"

#ifdef __CUDA_ARCH__
#define PRAGMA_UNROLL _Pragma("unroll")
#else
#include <climits>
#define PRAGMA_UNROLL
#endif

namespace posce
{

namespace internal
{

/**
 * \brief Forward Auto-Differentiation using dual form representation
 * 
 * This is a dual representation for the interval32 type allowing forward
 * auto-differentiation. To support generic formulas, every binary operator
 * is defined for every combination of parameters:
 * 
 *   (interval32_ad, interval32_ad)
 *   (interval32_ad, interval32)
 *   (interval32, interval32_ad)
 *   (interval32_ad, float)
 *   (float, interval32_ad)
 *  
 * The template parameter \p K defines the number of partial derivatives supported
 * per structure. Since this is a device side structure, high dimensional problems
 * can cause heavy register spill if full gradient information is held in a single
 * structure. By restricting the number of partial derivatives per instance, register usage
 * can be more efficiently managed. The \ref interval32_ad_gradient structure provides a
 * lightweight "overlay" template giving access to all gradient information.
 * 
 * @tparam K The maximum number of partial derivatives per forward pass
 */
template <int K>
struct interval32_ad
{
    interval32 val;
    interval32 d[K];

    interval32_ad() = default;

    __host__ __device__ __forceinline__
    interval32_ad(const interval32& v)
        : val(v)
    {
        PRAGMA_UNROLL
        for (int i = 0; i < K; ++i)
        {
            d[i] = interval32{ 0.0f, 0.0f };
        }
    }

    __host__ __device__ __forceinline__
    interval32_ad(float x)
        : val(x, x)
    {
        PRAGMA_UNROLL
        for (int i = 0; i < K; ++i)
        {
            d[i] = interval32{ 0.0f, 0.0f };
        }
    }
};

/**
 * \brief Constructs an empty interval32 dual structure
 * @tparam K The maximum number of partial derivatives per structure
 * @return An empty interval32_ad
 */
template <int K>
__host__ __device__ __forceinline__
interval32_ad<K> EmptyDual32()
{
    interval32_ad<K> r;
    r.val = EmptyInterval32();
    PRAGMA_UNROLL
    for (int i = 0; i < K; ++i)
    {
        r.d[i] = EmptyInterval32();
    }
    return r;
}

/**
 * \brief Overlay view to extract partial derivatives from interval32_ad
 * 
 * Given a box \c x and a dimension offset \c base this provides access
 * to partial derivative information for a formula defined over
 * interval32_ad terms. For a problem of size D, ceil(D / K) forward evaluations
 * are required to extract full gradient information.
 * 
 * @tparam K The maximum number of partial derivatives per structure
 */
template <int K>
struct interval32_ad_gradient
{
    const interval32* x;
    int base;

    __device__ __forceinline__
    interval32_ad<K> operator[](int i) const
    {
        interval32_ad<K> r;
        r.val = x[i];
        PRAGMA_UNROLL
        for (int j = 0; j < K; ++j)
        {
            float delta = (i == base + j) ? 1.0f : 0.0f;
            r.d[j] = interval32{ delta, delta };
        }
        return r;
    }
};

/**
 * \brief Lightweight view providing array style access to box interval midpoints
 */
struct box_midpoint_vec
{
    const interval32* x;

    __device__ __forceinline__
    interval32 operator[](int i) const
    {
        float m = midpoint(x[i]);
        return interval32{ m, m };
    }
};

/**
 * \brief Lightweight view providing point intervals from an array of floats
 */
struct point_interval_vec
{
    const float* x;

    __device__ __forceinline__
    interval32 operator[](int i) const
    {
        return interval32{ x[i], x[i] };
    }
};

//
// Unary minus (negation)
//

template <int K>
__device__ __forceinline__
interval32_ad<K> operator-(const interval32_ad<K>& u)
{
    interval32_ad<K> r;
    r.val = -u.val;
    PRAGMA_UNROLL
    for (int i = 0; i < K; ++i)
    {
        r.d[i] = -u.d[i];
    }
    return r;
}

//
// Addition
//

template <int K>
__device__ __forceinline__
interval32_ad<K> operator+(const interval32_ad<K>& u, const interval32_ad<K>& v)
{
    interval32_ad<K> r;
    r.val = u.val + v.val;
    if (r.val.empty())
    {
        return EmptyDual32<K>();
    }

    PRAGMA_UNROLL
    for (int i = 0; i < K; ++i)
    {
        r.d[i] = u.d[i] + v.d[i];
    }
    return r;
}

template <int K>
__device__ __forceinline__
interval32_ad<K> operator+(const interval32_ad<K>& u, const interval32& c)
{
    interval32_ad<K> r = u;

    r.val = u.val + c;
    if (r.val.empty())
    {
        return EmptyDual32<K>();
    }

    return r;
}

template <int K>
__device__ __forceinline__
interval32_ad<K> operator+(const interval32& c, const interval32_ad<K>& u)
{
    return u + c;
}

template <int K>
__device__ __forceinline__
interval32_ad<K> operator+(const interval32_ad<K>& u, float c)
{
    return u + interval32{ c, c };
}

template <int K>
__device__ __forceinline__
interval32_ad<K> operator+(float c, const interval32_ad<K>& u)
{
    return u + interval32{ c, c };
}

//
// Subtraction
// 

template <int K>
__device__ __forceinline__
interval32_ad<K> operator-(const interval32_ad<K>& u, const interval32_ad<K>& v)
{
    interval32_ad<K> r;
    r.val = u.val - v.val;
    if (r.val.empty()) 
    {
        return EmptyDual32<K>();
    }

    PRAGMA_UNROLL
    for (int i = 0; i < K; ++i)
    {
        r.d[i] = u.d[i] - v.d[i];
    }
    return r;
}

template <int K>
__device__ __forceinline__
interval32_ad<K> operator-(const interval32_ad<K>& u, const interval32& c)
{
    interval32_ad<K> r = u;
    r.val = u.val - c;
    if (r.val.empty())
    {
        return EmptyDual32<K>();
    }
    return r;
}

template <int K>
__device__ __forceinline__
interval32_ad<K> operator-(const interval32& c, const interval32_ad<K>& u)
{
    interval32_ad<K> r;
    r.val = c - u.val;
    if (r.val.empty()) 
    {
        return EmptyDual32<K>();
    }

    PRAGMA_UNROLL
    for (int i = 0; i < K; ++i)
    {
        r.d[i] = -u.d[i];
    }
    return r;
}

template <int K>
__device__ __forceinline__
interval32_ad<K> operator-(const interval32_ad<K>& u, float c)
{
    return u - interval32{ c, c };
}

template <int K>
__device__ __forceinline__
interval32_ad<K> operator-(float c, const interval32_ad<K>& u)
{
    return interval32{ c, c } - u;
}

//
// Multiplication
//

template <int K>
__device__ __forceinline__
interval32_ad<K> operator*(const interval32_ad<K>& u, const interval32_ad<K>& v)
{
    interval32_ad<K> r;
    r.val = u.val * v.val;
    if (r.val.empty())
    {
        return EmptyDual32<K>();
    }

    PRAGMA_UNROLL
    for (int i = 0; i < K; ++i)
    {
        r.d[i] = u.d[i] * v.val + u.val * v.d[i];
    }
    return r;
}

template <int K>
__device__ __forceinline__
interval32_ad<K> operator*(const interval32_ad<K>& u, const interval32& c)
{
    interval32_ad<K> r;
    r.val = u.val * c;
    if (r.val.empty())
    {
        return EmptyDual32<K>();
    }

    PRAGMA_UNROLL
    for (int i = 0; i < K; ++i)
    {
        r.d[i] = u.d[i] * c;
    }
    return r;
}

template <int K>
__device__ __forceinline__
interval32_ad<K> operator*(const interval32& c, const interval32_ad<K>& u)
{
    return u * c;
}

template <int K>
__device__ __forceinline__
interval32_ad<K> operator*(const interval32_ad<K>& u, float c)
{
    return u * interval32{ c, c };
}

template <int K>
__device__ __forceinline__
interval32_ad<K> operator*(float c, const interval32_ad<K>& u)
{
    return u * interval32{ c, c };
}

//
// Division
//

template <int K>
__device__ __forceinline__
interval32_ad<K> operator/(const interval32_ad<K>& u, const interval32_ad<K>& v)
{
    interval32_ad<K> r;
    r.val = u.val / v.val;
    if (r.val.empty())
    {
        return EmptyDual32<K>();
    }

    // (u' - (u/v)*v') * (1/v) avoids sqr(v) overflow and preserves [0,0] lanes
    interval32 inv_v = interval32{ 1.0f, 1.0f } / v.val;

    PRAGMA_UNROLL
    for (int i = 0; i < K; ++i)
    {
        r.d[i] = (u.d[i] - r.val * v.d[i]) * inv_v;
    }
    return r;
}

template <int K>
__device__ __forceinline__
interval32_ad<K> operator/(const interval32_ad<K>& u, const interval32& c)
{
    interval32_ad<K> r;
    r.val = u.val / c;
    if (r.val.empty())
    {
        return EmptyDual32<K>();
    }

    interval32 inv_c = interval32{ 1.0f, 1.0f } / c;

    PRAGMA_UNROLL
    for (int i = 0; i < K; ++i)
    {
        r.d[i] = u.d[i] * inv_c;
    }
    return r;
}

template <int K>
__device__ __forceinline__
interval32_ad<K> operator/(const interval32& c, const interval32_ad<K>& v)
{
    interval32_ad<K> r;
    r.val = c / v.val;
    if (r.val.empty())
    {
        return EmptyDual32<K>();
    }

    interval32 scale = -(r.val / v.val);

    PRAGMA_UNROLL
    for (int i = 0; i < K; ++i)
    {
        r.d[i] = scale * v.d[i];
    }
    return r;
}

template <int K>
__device__ __forceinline__
interval32_ad<K> operator/(const interval32_ad<K>& u, float c)
{
    return u / interval32{ c, c };
}

template <int K>
__device__ __forceinline__
interval32_ad<K> operator/(float c, const interval32_ad<K>& v)
{
    return interval32{ c, c } / v;
}

//
// sqr(u)
//

template <int K>
__device__ __forceinline__
interval32_ad<K> sqr(const interval32_ad<K>& u)
{
    interval32_ad<K> r;
    r.val = sqr(u.val);
    if (r.val.empty())
    {
        return EmptyDual32<K>();
    }

    interval32 scale = interval32{ 2.0f, 2.0f } * u.val;

    PRAGMA_UNROLL
    for (int i = 0; i < K; ++i)
    {
        r.d[i] = scale * u.d[i];
    }
    return r;
}

//
// sqrt(u)
//

template <int K>
__device__ __forceinline__
interval32_ad<K> sqrt(const interval32_ad<K>& u)
{
    interval32_ad<K> r;
    r.val = sqrt(u.val);
    if (r.val.empty())
    {
        return EmptyDual32<K>();
    }

    interval32 scale = interval32{ 0.5f, 0.5f } / r.val;

    PRAGMA_UNROLL
    for (int i = 0; i < K; ++i)
    {
        r.d[i] = scale * u.d[i];
    }
    return r;
}

//
// exp(u)
//

template <int K>
__device__ __forceinline__
interval32_ad<K> exp(const interval32_ad<K>& u)
{
    interval32_ad<K> r;
    r.val = exp(u.val);
    if (r.val.empty())
    {
        return EmptyDual32<K>();
    }

    PRAGMA_UNROLL
    for (int i = 0; i < K; ++i)
    {
        r.d[i] = r.val * u.d[i];
    }
    return r;
}

//
// log(u)
//

template <int K>
__device__ __forceinline__
interval32_ad<K> log(const interval32_ad<K>& u)
{
    interval32_ad<K> r;
    r.val = log(u.val);
    if (r.val.empty())
    {
        return EmptyDual32<K>();
    }

    interval32 scale = interval32{ 1.0f, 1.0f } / u.val;

    PRAGMA_UNROLL
    for (int i = 0; i < K; ++i)
    {
        r.d[i] = scale * u.d[i];
    }
    return r;
}

//
// pow(x,n) for integer n
//

template <int K>
__device__ __forceinline__
interval32_ad<K> pow(const interval32_ad<K>& u, int n)
{
    if (u.val.empty()) return EmptyDual32<K>();
    if (n == 0) return interval32_ad<K>(interval32{ 1.0f, 1.0f });
    if (n == 1) return u;

    interval32_ad<K> r;
    r.val = pow(u.val, n);
    if (r.val.empty()) return EmptyDual32<K>();

    interval32 n_iv{ __int2float_rd(n), __int2float_ru(n) };
    interval32 scale = (n == INT32_MIN)
                           ? InfiniteInterval32()
                           : (n_iv * pow(u.val, n - 1));
    PRAGMA_UNROLL
    for (int i = 0; i < K; ++i)
    {
        r.d[i] = scale * u.d[i];
    }
    return r;
}

//
// pow(u, p) for float p
//

template <int K>
__device__ __forceinline__
interval32_ad<K> pow(const interval32_ad<K>& u, float p)
{
    return exp(p * log(u));
}

//
// sin(u)
//

template <int K>
__device__ __forceinline__
interval32_ad<K> sin(const interval32_ad<K>& u)
{
    interval32_ad<K> r;
    r.val = sin(u.val);
    if (r.val.empty())
    {
        return EmptyDual32<K>();
    }

    interval32 scale = cos(u.val);

    PRAGMA_UNROLL
    for (int i = 0; i < K; ++i)
    {
        r.d[i] = scale * u.d[i];
    }
    return r;
}

//
// cos(u)
//

template <int K>
__device__ __forceinline__
interval32_ad<K> cos(const interval32_ad<K>& u)
{
    interval32_ad<K> r;
    r.val = cos(u.val);
    if (r.val.empty())
    {
        return EmptyDual32<K>();
    }

    interval32 scale = -sin(u.val);

    PRAGMA_UNROLL
    for (int i = 0; i < K; ++i)
    {
        r.d[i] = scale * u.d[i];
    }
    return r;
}

} // namespace internal

} // namespace posce

#undef PRAGMA_UNROLL
