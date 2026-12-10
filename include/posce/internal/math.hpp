#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace posce
{

namespace internal
{

constexpr double TWO_PI      = 6.2831853071795865;      ///< 2 * pi
constexpr double TWO_OVER_PI = 0.63661977236758134308;  ///< 2/pi to required precision for internal functions

/**
 * \brief Compute x^k for non-negative integer k with round up semantics
 * @param[in] x The number to be exponentiated, x >= 0
 * @param[in] k The exponent, >= 0
 * @return x^k, with all internal operations using round up semantics
 */
__device__ __forceinline__
float pow_ru(float x, uint32_t k)
{
    float result = 1.0f;
    float base   = x;
    if (k > 0)
    {
        do
        {
            if (k & 1)
            {
                result = __fmul_ru(result, base);
            }
            base = __fmul_ru(base, base);
            k >>= 1;
        } while(k > 0);
    }
    return result;
}

/**
 * \brief Compute x^k for non-negative integer k with round down semantics
 * @param[in] x The number to be exponentiated, x >= 0
 * @param[in] k The exponent, >= 0
 * @return x^k, with all internal operations using round down semantics
 */
__device__ __forceinline__
float pow_rd(float x, uint32_t k)
{
    float result = 1.0f;
    float base   = x;
    if (k > 0)
    {
        do
        {
            if (k & 1)
            {
                result = __fmul_rd(result, base);
            }
            base = __fmul_rd(base, base);
            k >>= 1;
        } while(k > 0);
    }
    return result;
}

} // namespace internal

} // namespace posce
