#pragma once

#ifndef __CUDACC_RTC__
#include <cstring>
#endif
#include <cstdint>
#include <cuda_runtime.h>

namespace posce
{

namespace internal
{

/** 
 * \brief Convert a float to an order preserving uint32_t representation
 * @param[in] x Float to be converted
 * @return uint32_t representation of x maintaining float_to_uint32(x - u) <= float_to_uint32(x) <= float_to_uint32(x + u) for u >= 0.
 */
__device__ __host__ __forceinline__
uint32_t float_to_uint32(float x)
{
#ifdef __CUDA_ARCH__
    uint32_t y = __float_as_uint(x);
#else
    uint32_t y;
    std::memcpy(&y, &x, sizeof(float));
#endif
    
    return y ^ ((y >> 31) ? 0xFFFFFFFFu : 0x80000000u);
}

/**
 * \brief Recover a float from its order preserving uint32_t representation
 * @param[in] x An order preserving uint32_t float representation
 * @return The float value represented by x
 */
__device__ __host__ __forceinline__
float uint32_to_float(uint32_t x)
{
    uint32_t u = (x & 0x80000000u)
                    ? (x ^ 0x80000000u)
                    : (x ^ 0xFFFFFFFFu);

#ifdef __CUDA_ARCH__
    return __uint_as_float(u);
#else
    float y;
    std::memcpy(&y, &u, sizeof(float));
    return y;
#endif
}

/*
 * Some CUDA functions do not provide alternatives for rounding method; however, they do publish
 * error in ULP. For these functions, we use ulp_up() and ulp_down() to force values towards 
 * +/- infinity to guarantee interval containment.
 */

/**
 * \brief Increase \p x by \p k ulp toward positive infinity
 * @param[in] x Floating point value to be incremented
 * @param[in] k ULP increment to be applied
 * @return \p x + \p k ULP, clamped to [-inf, inf]
 */
__device__ __forceinline__
float ulp_up(float x, int32_t k)
{
    // if x is not finite, return same value
    if (not isfinite(x))
    {
        return x;
    }

    // make sure -0.0 = 0.0...
    if (x == 0.0f)
    {
        x = 0.0f;
    }

    // convert float to int representation;
    // IEEE-754 format is sign-magnitude, so we have sign * 2^31 + m,
    // sign = 1 for negative, 0 for positive
    int32_t u = __float_as_int(x);

    // IEEE-754 magnitudes range from 0 to 0x7f800000 (which is actually inf)
    // if the value is negative, u = 2^31 + m. We want to get it to
    // -m: 2^31 - (2^31 + m) = -m (mod 2^32).
    if (u < 0)
    {
        u = static_cast<int32_t>(0x80000000u - static_cast<uint32_t>(u));
    }

    // add the desired ULP; clamp to +/- inf
    // (numbers outside this range are NaN)
    u = max(-0x7f800000, min(0x7f800000, u + k));

    // if u is negative, we want to get it back to 2^31 + m:
    // 2^31 - (-m) = 2^31 + m
    if (u < 0)
    {
        u = static_cast<int32_t>(0x80000000u - static_cast<uint32_t>(u));
    }

    // convert back to float and return
    return __int_as_float(u);
}

/**
 * \brief Decrease \p x by \p k ulp toward negative infinity
 * @param[in] x Floating point value to be decremented
 * @param[in] k ULP decrement to be applied
 * @return \p x - \p k ULP, clamped to [-inf, inf]
 */
__device__ __forceinline__
float ulp_down(float x, int32_t k)
{
    return ulp_up(x, -k);
}

} // namespace internal

} // namespace posce
