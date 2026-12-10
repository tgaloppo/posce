#include <gtest/gtest.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>
#include <vector>

#include <posce/internal/interval_math.hpp>

using namespace posce;
using namespace posce::internal;

#define CUDA_CHECK(call)                                                      \
    do                                                                        \
    {                                                                         \
        cudaError_t err__ = (call);                                           \
        ASSERT_EQ(err__, cudaSuccess) << cudaGetErrorString(err__);           \
    } while (0)

namespace
{

__host__ __device__ __forceinline__
bool is_empty(const interval32& x)
{
    return x.lb > x.ub;
}

__host__ __device__ __forceinline__
bool contains_d(const interval32& x, double v)
{
    if (is_empty(x) || isnan(x.lb) || isnan(x.ub))
    {
        return false;
    }
    return static_cast<double>(x.lb) <= v && v <= static_cast<double>(x.ub);
}

struct FailureRecord
{
    uint32_t count;
    float a_lb;
    float a_ub;
    float b_lb;
    float b_ub;
    float res_lb;
    float res_ub;
    double ref_val;
    int extra;
};

__device__ __forceinline__
void record_failure(FailureRecord* rec,
                    float a_lb, float a_ub,
                    float b_lb, float b_ub,
                    const interval32& res,
                    double ref_val,
                    int extra = 0)
{
    if (atomicAdd(&rec->count, 1u) == 0u)
    {
        rec->a_lb    = a_lb;
        rec->a_ub    = a_ub;
        rec->b_lb    = b_lb;
        rec->b_ub    = b_ub;
        rec->res_lb  = res.lb;
        rec->res_ub  = res.ub;
        rec->ref_val = ref_val;
        rec->extra   = extra;
    }
}

__device__ __forceinline__
uint64_t splitmix64(uint64_t& state)
{
    uint64_t z = (state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

// Uniform double in [0, 1)
__device__ __forceinline__
double rand_u01(uint64_t& state)
{
    return static_cast<double>(splitmix64(state) >> 11) * (1.0 / 9007199254740992.0);
}

__device__ __forceinline__
float rand_float_range(uint64_t& state, float lo, float hi)
{
    return static_cast<float>(static_cast<double>(lo) +
                              rand_u01(state) * (static_cast<double>(hi) - static_cast<double>(lo)));
}

// Generates a mix of narrow, wide, zero-straddling, and trig-boundary intervals
__device__ __forceinline__
interval32 rand_interval(uint64_t& state, float range_min, float range_max)
{
    uint64_t mode = splitmix64(state) % 4ull;
    if (mode == 0ull)
    {
        // Narrow interval (0..16 ULPs wide)
        float a = rand_float_range(state, range_min, range_max);
        int32_t k = static_cast<int32_t>(splitmix64(state) % 17ull);
        float b = ulp_up(a, k);
        if (!isfinite(b))
        {
            b = a;
        }
        return interval32{ a, b };
    }
    else if (mode == 1ull && range_min < 0.0f && range_max > 0.0f)
    {
        // Zero-straddling interval
        float a = -rand_float_range(state, 0.0f, fmaxf(fabsf(range_min), 1.0f));
        float b =  rand_float_range(state, 0.0f, fmaxf(fabsf(range_max), 1.0f));
        return interval32{ a, b };
    }
    else
    {
        float x = rand_float_range(state, range_min, range_max);
        float y = rand_float_range(state, range_min, range_max);
        return (x <= y) ? interval32{ x, y } : interval32{ y, x };
    }
}

// ============================================================================
// 1. Deterministic ULP Stepping & Split Kernels
// ============================================================================

struct UlpCase
{
    float x;
    int32_t k;
    bool up;
};

__global__ void kernel_ulp_cases(const UlpCase* cases, float* out, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        out[i] = cases[i].up ? ulp_up(cases[i].x, cases[i].k)
                             : ulp_down(cases[i].x, cases[i].k);
    }
}

__global__ void kernel_ulp_exhaustive(FailureRecord* rec)
{
    uint64_t tid    = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;

    for (uint64_t bits = tid; bits <= 0xFFFFFFFFull; bits += stride)
    {
        uint32_t b = static_cast<uint32_t>(bits);
        if ((b & 0x7F800000u) == 0x7F800000u)
        {
            continue; // skip Inf and NaN
        }

        float x = __uint_as_float(b);
        float u1 = ulp_up(x, 1);
        float d1 = ulp_down(x, 1);
        float u5 = ulp_up(x, 5);
        float d5 = ulp_down(x, 5);

        bool ok = !isnan(u1) && !isnan(d1) && !isnan(u5) && !isnan(d5) &&
                  (d5 < d1) && (d1 < x) && (x < u1) && (u1 < u5);

        // At +/-FLT_MAX, u1 and u5 both saturate to +INF (or d1/d5 to -INF)
        if (!ok)
        {
            bool at_pos_max = (x == FLT_MAX)  && (u1 == INFINITY)  && (u5 == INFINITY)  && (d5 < d1) && (d1 < x);
            bool at_neg_max = (x == -FLT_MAX) && (d1 == -INFINITY) && (d5 == -INFINITY) && (x < u1) && (u1 < u5);
            // Within 4 ULPs of +/-FLT_MAX, u5 or d5 can saturate while u1/d1 stays finite
            bool near_pos_max = (u5 == INFINITY)  && (u1 <= INFINITY)  && (x < u1) && (d5 < d1) && (d1 < x);
            bool near_neg_max = (d5 == -INFINITY) && (d1 >= -INFINITY) && (d1 < x) && (x < u1) && (u1 < u5);

            if (!(at_pos_max || at_neg_max || near_pos_max || near_neg_max))
            {
                record_failure(rec, x, x, d1, u1, interval32{ d5, u5 }, static_cast<double>(x), static_cast<int>(b));
            }
        }
    }
}

__global__ void kernel_split_cases(const interval32* in, interval32_pair* out, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        out[i] = split(in[i]);
    }
}

// ============================================================================
// 2. Deterministic Edge-Case Kernels
// ============================================================================

enum class UnaryOp : int
{
    Neg = 0,
    Sqr,
    Sqrt,
    Exp,
    Log,
    Sin,
    Cos
};

enum class BinaryOp : int
{
    Add = 0,
    Sub,
    Mul,
    Div
};

__global__ void kernel_unary_batch(const interval32* in, const UnaryOp* ops, interval32* out, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    switch (ops[i])
    {
        case UnaryOp::Neg:  out[i] = -in[i];       break;
        case UnaryOp::Sqr:  out[i] = sqr(in[i]);   break;
        case UnaryOp::Sqrt: out[i] = sqrt(in[i]);  break;
        case UnaryOp::Exp:  out[i] = exp(in[i]);   break;
        case UnaryOp::Log:  out[i] = log(in[i]);   break;
        case UnaryOp::Sin:  out[i] = sin(in[i]);   break;
        case UnaryOp::Cos:  out[i] = cos(in[i]);   break;
    }
}

__global__ void kernel_binary_batch(const interval32* a, const interval32* b, const BinaryOp* ops, interval32* out, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    switch (ops[i])
    {
        case BinaryOp::Add: out[i] = a[i] + b[i]; break;
        case BinaryOp::Sub: out[i] = a[i] - b[i]; break;
        case BinaryOp::Mul: out[i] = a[i] * b[i]; break;
        case BinaryOp::Div: out[i] = a[i] / b[i]; break;
    }
}

__global__ void kernel_pow_int_batch(const interval32* in, const int* exps, interval32* out, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        out[i] = pow(in[i], exps[i]);
    }
}

// ============================================================================
// 3. Exhaustive All-Finite-Float Sweep Kernel (Degenerate Intervals [x, x])
// ============================================================================

__global__ void kernel_exhaustive_unary(UnaryOp op, FailureRecord* rec)
{
    uint64_t tid    = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;

    for (uint64_t bits = tid; bits <= 0xFFFFFFFFull; bits += stride)
    {
        uint32_t b = static_cast<uint32_t>(bits);
        if ((b & 0x7F800000u) == 0x7F800000u)
        {
            continue; // skip Inf and NaN
        }

        float x = __uint_as_float(b);
        double xd = static_cast<double>(x);
        interval32 in{ x, x };
        interval32 res;
        double ref = 0.0;

        switch (op)
        {
            case UnaryOp::Sqrt:
                if (x < 0.0f)
                {
                    res = sqrt(in);
                    if (!is_empty(res))
                    {
                        record_failure(rec, x, x, 0.0f, 0.0f, res, NAN, static_cast<int>(b));
                    }
                    continue;
                }
                res = sqrt(in);
                ref = ::sqrt(xd);
                break;

            case UnaryOp::Exp:
                res = exp(in);
                ref = ::exp(xd);
                break;

            case UnaryOp::Log:
                if (x <= 0.0f)
                {
                    res = log(in);
                    if (!is_empty(res))
                    {
                        record_failure(rec, x, x, 0.0f, 0.0f, res, NAN, static_cast<int>(b));
                    }
                    continue;
                }
                res = log(in);
                ref = ::log(xd);
                break;

            case UnaryOp::Sin:
                res = sin(in);
                ref = ::sin(xd);
                break;

            case UnaryOp::Cos:
                res = cos(in);
                ref = ::cos(xd);
                break;

            default:
                continue;
        }

        if (!contains_d(res, ref))
        {
            record_failure(rec, x, x, 0.0f, 0.0f, res, ref, static_cast<int>(b));
        }
    }
}

// ============================================================================
// 4. Randomized Interval Containment Fuzz Kernels
// ============================================================================

__global__ void kernel_fuzz_binary(BinaryOp op, int trials_per_thread, uint64_t seed, FailureRecord* rec)
{
    uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t rng = seed ^ (tid * 0x9e3779b97f4a7c15ull + 1ull);

    for (int t = 0; t < trials_per_thread; ++t)
    {
        interval32 a = rand_interval(rng, -1e3f, 1e3f);
        interval32 b = rand_interval(rng, -1e3f, 1e3f);
        interval32 res;

        switch (op)
        {
            case BinaryOp::Add: res = a + b; break;
            case BinaryOp::Sub: res = a - b; break;
            case BinaryOp::Mul: res = a * b; break;
            case BinaryOp::Div: res = a / b; break;
        }

        constexpr int kSamples = 32;
        for (int s = 0; s < kSamples; ++s)
        {
            double xa = (s == 0) ? a.lb : (s == 1) ? a.ub :
                        static_cast<double>(a.lb) + rand_u01(rng) * (static_cast<double>(a.ub) - static_cast<double>(a.lb));
            double xb = (s == 0) ? b.lb : (s == 1) ? b.ub :
                        static_cast<double>(b.lb) + rand_u01(rng) * (static_cast<double>(b.ub) - static_cast<double>(b.lb));

            double ref = 0.0;
            if (op == BinaryOp::Add)      ref = xa + xb;
            else if (op == BinaryOp::Sub) ref = xa - xb;
            else if (op == BinaryOp::Mul) ref = xa * xb;
            else
            {
                if (xb == 0.0) continue;
                ref = xa / xb;
            }

            if (!contains_d(res, ref))
            {
                record_failure(rec, a.lb, a.ub, b.lb, b.ub, res, ref, s);
                return;
            }
        }
    }
}

__global__ void kernel_fuzz_unary(UnaryOp op, int trials_per_thread, uint64_t seed, FailureRecord* rec)
{
    uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t rng = seed ^ (tid * 0x9e3779b97f4a7c15ull + 7ull);

    for (int t = 0; t < trials_per_thread; ++t)
    {
        float lo = -50.0f, hi = 50.0f;
        if (op == UnaryOp::Sin || op == UnaryOp::Cos)
        {
            lo = -200.0f;
            hi =  200.0f;
        }

        interval32 a = rand_interval(rng, lo, hi);
        interval32 res;

        switch (op)
        {
            case UnaryOp::Neg:  res = -a;       break;
            case UnaryOp::Sqr:  res = sqr(a);   break;
            case UnaryOp::Sqrt: res = sqrt(a);  break;
            case UnaryOp::Exp:  res = exp(a);   break;
            case UnaryOp::Log:  res = log(a);   break;
            case UnaryOp::Sin:  res = sin(a);   break;
            case UnaryOp::Cos:  res = cos(a);   break;
        }

        // Domain-restricted checks
        if (op == UnaryOp::Sqrt && a.ub < 0.0f)
        {
            if (!is_empty(res)) record_failure(rec, a.lb, a.ub, 0.0f, 0.0f, res, NAN);
            continue;
        }
        if (op == UnaryOp::Log && a.ub <= 0.0f)
        {
            if (!is_empty(res)) record_failure(rec, a.lb, a.ub, 0.0f, 0.0f, res, NAN);
            continue;
        }

        double eff_lb = static_cast<double>(a.lb);
        if (op == UnaryOp::Sqrt && eff_lb < 0.0) eff_lb = 0.0;
        if (op == UnaryOp::Log  && eff_lb <= 0.0) eff_lb = static_cast<double>(FLT_TRUE_MIN);

        constexpr int kSamples = 64;
        for (int s = 0; s < kSamples; ++s)
        {
            double x = (s == 0) ? eff_lb :
                       (s == 1) ? static_cast<double>(a.ub) :
                       eff_lb + rand_u01(rng) * (static_cast<double>(a.ub) - eff_lb);

            double ref = 0.0;
            switch (op)
            {
                case UnaryOp::Neg:  ref = -x;        break;
                case UnaryOp::Sqr:  ref = x * x;     break;
                case UnaryOp::Sqrt: ref = ::sqrt(x); break;
                case UnaryOp::Exp:  ref = ::exp(x);  break;
                case UnaryOp::Log:  ref = ::log(x);  break;
                case UnaryOp::Sin:  ref = ::sin(x);  break;
                case UnaryOp::Cos:  ref = ::cos(x);  break;
            }

            if (!contains_d(res, ref))
            {
                record_failure(rec, a.lb, a.ub, 0.0f, 0.0f, res, ref, s);
                return;
            }
        }
    }
}

__device__ __forceinline__
double pow_int_fp64(double x, int n)
{
    uint32_t k = (n < 0) ? -static_cast<uint32_t>(n) : static_cast<uint32_t>(n);
    double r = 1.0, b = x;
    while (k > 0)
    {
        if (k & 1u) r *= b;
        b *= b;
        k >>= 1;
    }
    return (n < 0) ? (1.0 / r) : r;
}

__global__ void kernel_fuzz_pow_int(int trials_per_thread, uint64_t seed, FailureRecord* rec)
{
    static constexpr int kExps[] = { -13, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 13, 16 };
    constexpr int kNumExps = sizeof(kExps) / sizeof(kExps[0]);

    uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t rng = seed ^ (tid * 0x9e3779b97f4a7c15ull + 19ull);

    for (int t = 0; t < trials_per_thread; ++t)
    {
        interval32 a = rand_interval(rng, -10.0f, 10.0f);
        int n = kExps[splitmix64(rng) % kNumExps];
        interval32 res = pow(a, n);

        if (n < 0 && a.lb == 0.0f && a.ub == 0.0f)
        {
            if (!is_empty(res)) record_failure(rec, a.lb, a.ub, 0.0f, 0.0f, res, NAN, n);
            continue;
        }

        constexpr int kSamples = 32;
        for (int s = 0; s < kSamples; ++s)
        {
            double x = (s == 0) ? static_cast<double>(a.lb) :
                       (s == 1) ? static_cast<double>(a.ub) :
                       static_cast<double>(a.lb) + rand_u01(rng) * (static_cast<double>(a.ub) - static_cast<double>(a.lb));

            if (n < 0 && x == 0.0) continue;

            double ref = pow_int_fp64(x, n);
            if (!contains_d(res, ref))
            {
                record_failure(rec, a.lb, a.ub, 0.0f, 0.0f, res, ref, n);
                return;
            }
        }
    }
}

__global__ void kernel_fuzz_pow_float(int trials_per_thread, uint64_t seed, FailureRecord* rec)
{
    uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t rng = seed ^ (tid * 0x9e3779b97f4a7c15ull + 31ull);

    for (int t = 0; t < trials_per_thread; ++t)
    {
        interval32 a = rand_interval(rng, 0.01f, 20.0f);
        float p = rand_float_range(rng, -4.0f, 4.0f);
        interval32 res = pow(a, p);

        constexpr int kSamples = 32;
        for (int s = 0; s < kSamples; ++s)
        {
            double x = (s == 0) ? static_cast<double>(a.lb) :
                       (s == 1) ? static_cast<double>(a.ub) :
                       static_cast<double>(a.lb) + rand_u01(rng) * (static_cast<double>(a.ub) - static_cast<double>(a.lb));

            double ref = ::pow(x, static_cast<double>(p));
            if (!contains_d(res, ref))
            {
                record_failure(rec, a.lb, a.ub, p, p, res, ref, s);
                return;
            }
        }
    }
}

// Host helper to run a kernel that writes into a FailureRecord
template <typename LaunchFn>
void RunSoundnessCheck(LaunchFn&& launch)
{
    FailureRecord* d_rec = nullptr;
    FailureRecord h_rec{};
    CUDA_CHECK(cudaMalloc(&d_rec, sizeof(FailureRecord)));
    CUDA_CHECK(cudaMemset(d_rec, 0, sizeof(FailureRecord)));

    launch(d_rec);

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(&h_rec, d_rec, sizeof(FailureRecord), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_rec));

    EXPECT_EQ(h_rec.count, 0u)
        << "First failure: a=[" << h_rec.a_lb << ", " << h_rec.a_ub << "]"
        << " b=[" << h_rec.b_lb << ", " << h_rec.b_ub << "]"
        << " res=[" << h_rec.res_lb << ", " << h_rec.res_ub << "]"
        << " ref=" << h_rec.ref_val
        << " extra=" << h_rec.extra;
}

} // namespace

// ============================================================================
// GTest Cases
// ============================================================================

TEST(IntervalMath, UlpEdgeCases)
{
    const std::vector<UlpCase> cases = {
        {  0.0f,          1, true  }, // -> +FLT_TRUE_MIN
        { -0.0f,          1, true  }, // -> +FLT_TRUE_MIN
        {  0.0f,          1, false }, // -> -FLT_TRUE_MIN
        { -0.0f,          1, false }, // -> -FLT_TRUE_MIN
        { -FLT_TRUE_MIN,  1, true  }, // ->  0.0f
        {  FLT_TRUE_MIN,  1, false }, // ->  0.0f
        {  FLT_MAX,       1, true  }, // -> +INF
        {  FLT_MAX,       5, true  }, // -> +INF (no NaN)
        { -FLT_MAX,       1, false }, // -> -INF
        { -FLT_MAX,       5, false }, // -> -INF (no NaN)
        {  INFINITY,      5, true  }, // -> +INF
        { -INFINITY,      5, false }, // -> -INF
        {  NAN,           3, true  }, // -> NaN
        {  NAN,           3, false }, // -> NaN
    };

    const int n = static_cast<int>(cases.size());
    UlpCase* d_in = nullptr;
    float* d_out  = nullptr;
    std::vector<float> out(n);

    CUDA_CHECK(cudaMalloc(&d_in,  n * sizeof(UlpCase)));
    CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, cases.data(), n * sizeof(UlpCase), cudaMemcpyHostToDevice));

    kernel_ulp_cases<<<1, 32>>>(d_in, d_out, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(out.data(), d_out, n * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));

    EXPECT_EQ(out[0],  FLT_TRUE_MIN);
    EXPECT_EQ(out[1],  FLT_TRUE_MIN);
    EXPECT_EQ(out[2], -FLT_TRUE_MIN);
    EXPECT_EQ(out[3], -FLT_TRUE_MIN);
    EXPECT_EQ(out[4],  0.0f);
    EXPECT_EQ(out[5],  0.0f);
    EXPECT_EQ(out[6],  INFINITY);
    EXPECT_EQ(out[7],  INFINITY);
    EXPECT_EQ(out[8], -INFINITY);
    EXPECT_EQ(out[9], -INFINITY);
    EXPECT_EQ(out[10], INFINITY);
    EXPECT_EQ(out[11], -INFINITY);
    EXPECT_TRUE(std::isnan(out[12]));
    EXPECT_TRUE(std::isnan(out[13]));
}

TEST(IntervalMath, SplitBehavior)
{
    const std::vector<interval32> in = {
        EmptyInterval32(),
        interval32{ -4.0f, 6.0f },
        interval32{ FLT_MAX * 0.75f, FLT_MAX },
        interval32{ -FLT_MAX, -FLT_MAX * 0.75f },
        interval32{ 3.0f, 3.0f }
    };

    const int n = static_cast<int>(in.size());
    interval32* d_in = nullptr;
    interval32_pair* d_out = nullptr;
    std::vector<interval32_pair> out(n, interval32_pair{ EmptyInterval32(), EmptyInterval32() });

    CUDA_CHECK(cudaMalloc(&d_in,  n * sizeof(interval32)));
    CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(interval32_pair)));
    CUDA_CHECK(cudaMemcpy(d_in, in.data(), n * sizeof(interval32), cudaMemcpyHostToDevice));

    kernel_split_cases<<<1, 32>>>(d_in, d_out, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(out.data(), d_out, n * sizeof(interval32_pair), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));

    EXPECT_TRUE(is_empty(out[0].left));
    EXPECT_TRUE(is_empty(out[0].right));

    EXPECT_EQ(out[1].left.lb,  -4.0f);
    EXPECT_EQ(out[1].left.ub,   1.0f);
    EXPECT_EQ(out[1].right.lb,  1.0f);
    EXPECT_EQ(out[1].right.ub,  6.0f);

    // Must not overflow to +INF / -INF
    EXPECT_TRUE(std::isfinite(out[2].left.ub));
    EXPECT_EQ(out[2].left.ub, out[2].right.lb);
    EXPECT_GE(out[2].left.ub, in[2].lb);
    EXPECT_LE(out[2].left.ub, in[2].ub);

    EXPECT_TRUE(std::isfinite(out[3].left.ub));
    EXPECT_EQ(out[3].left.ub, out[3].right.lb);

    EXPECT_EQ(out[4].left.lb,  3.0f);
    EXPECT_EQ(out[4].right.ub, 3.0f);
}

TEST(IntervalMath, EmptyPropagation)
{
    const std::vector<UnaryOp> uops = {
        UnaryOp::Neg, UnaryOp::Sqr, UnaryOp::Sqrt,
        UnaryOp::Exp, UnaryOp::Log, UnaryOp::Sin, UnaryOp::Cos
    };
    const int un = static_cast<int>(uops.size());
    std::vector<interval32> uin(un, EmptyInterval32());
    std::vector<interval32> uout(un);

    interval32* d_uin = nullptr;
    UnaryOp* d_uops   = nullptr;
    interval32* d_uout = nullptr;
    CUDA_CHECK(cudaMalloc(&d_uin,  un * sizeof(interval32)));
    CUDA_CHECK(cudaMalloc(&d_uops, un * sizeof(UnaryOp)));
    CUDA_CHECK(cudaMalloc(&d_uout, un * sizeof(interval32)));
    CUDA_CHECK(cudaMemcpy(d_uin,  uin.data(),  un * sizeof(interval32), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_uops, uops.data(), un * sizeof(UnaryOp),    cudaMemcpyHostToDevice));

    kernel_unary_batch<<<1, 32>>>(d_uin, d_uops, d_uout, un);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(uout.data(), d_uout, un * sizeof(interval32), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_uin));
    CUDA_CHECK(cudaFree(d_uops));
    CUDA_CHECK(cudaFree(d_uout));

    for (int i = 0; i < un; ++i)
    {
        EXPECT_TRUE(is_empty(uout[i])) << "UnaryOp index " << i;
    }

    const std::vector<BinaryOp> bops = {
        BinaryOp::Add, BinaryOp::Add,
        BinaryOp::Sub, BinaryOp::Sub,
        BinaryOp::Mul, BinaryOp::Mul,
        BinaryOp::Div, BinaryOp::Div
    };
    const interval32 valid{ 1.0f, 2.0f };
    const std::vector<interval32> ba = { EmptyInterval32(), valid, EmptyInterval32(), valid, EmptyInterval32(), valid, EmptyInterval32(), valid };
    const std::vector<interval32> bb = { valid, EmptyInterval32(), valid, EmptyInterval32(), valid, EmptyInterval32(), valid, EmptyInterval32() };
    const int bn = static_cast<int>(bops.size());
    std::vector<interval32> bout(bn);

    interval32 *d_ba = nullptr, *d_bb = nullptr, *d_bout = nullptr;
    BinaryOp* d_bops = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ba,   bn * sizeof(interval32)));
    CUDA_CHECK(cudaMalloc(&d_bb,   bn * sizeof(interval32)));
    CUDA_CHECK(cudaMalloc(&d_bops, bn * sizeof(BinaryOp)));
    CUDA_CHECK(cudaMalloc(&d_bout, bn * sizeof(interval32)));
    CUDA_CHECK(cudaMemcpy(d_ba,   ba.data(),   bn * sizeof(interval32), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bb,   bb.data(),   bn * sizeof(interval32), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bops, bops.data(), bn * sizeof(BinaryOp),   cudaMemcpyHostToDevice));

    kernel_binary_batch<<<1, 32>>>(d_ba, d_bb, d_bops, d_bout, bn);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(bout.data(), d_bout, bn * sizeof(interval32), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_ba));
    CUDA_CHECK(cudaFree(d_bb));
    CUDA_CHECK(cudaFree(d_bops));
    CUDA_CHECK(cudaFree(d_bout));

    for (int i = 0; i < bn; ++i)
    {
        EXPECT_TRUE(is_empty(bout[i])) << "BinaryOp index " << i;
    }
}

TEST(IntervalMath, ArithmeticAndDomainEdgeCases)
{
    // Binary edge cases
    const std::vector<interval32> ba = {
        { 0.0f, 0.0f },
        { 1.0f, 2.0f },
        { 1.0f, 2.0f },
        { 1.0f, 2.0f },
        { -2.0f, 3.0f }
    };
    const std::vector<interval32> bb = {
        InfiniteInterval32(), // [0,0] * [-inf,inf] -> [0,0]
        { -1.0f, 1.0f },    // div by zero-straddling -> Infinite
        {  0.0f, 1.0f },    // div by zero endpoint -> Infinite
        {  2.0f, 4.0f },    // exact powers of 2 -> [0.25, 1.0]
        { -4.0f, 5.0f }     // [-12, 15]
    };
    const std::vector<BinaryOp> bops = {
        BinaryOp::Mul, BinaryOp::Div, BinaryOp::Div, BinaryOp::Div, BinaryOp::Mul
    };
    const int bn = static_cast<int>(bops.size());
    std::vector<interval32> bout(bn);

    interval32 *d_ba = nullptr, *d_bb = nullptr, *d_bout = nullptr;
    BinaryOp* d_bops = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ba,   bn * sizeof(interval32)));
    CUDA_CHECK(cudaMalloc(&d_bb,   bn * sizeof(interval32)));
    CUDA_CHECK(cudaMalloc(&d_bops, bn * sizeof(BinaryOp)));
    CUDA_CHECK(cudaMalloc(&d_bout, bn * sizeof(interval32)));
    CUDA_CHECK(cudaMemcpy(d_ba,   ba.data(),   bn * sizeof(interval32), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bb,   bb.data(),   bn * sizeof(interval32), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bops, bops.data(), bn * sizeof(BinaryOp),   cudaMemcpyHostToDevice));

    kernel_binary_batch<<<1, 32>>>(d_ba, d_bb, d_bops, d_bout, bn);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(bout.data(), d_bout, bn * sizeof(interval32), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_ba));
    CUDA_CHECK(cudaFree(d_bb));
    CUDA_CHECK(cudaFree(d_bops));
    CUDA_CHECK(cudaFree(d_bout));

    EXPECT_EQ(bout[0].lb, 0.0f);
    EXPECT_EQ(bout[0].ub, 0.0f);
    EXPECT_EQ(bout[1].lb, -INFINITY);
    EXPECT_EQ(bout[1].ub,  INFINITY);
    EXPECT_EQ(bout[2].lb, -INFINITY);
    EXPECT_EQ(bout[2].ub,  INFINITY);
    EXPECT_EQ(bout[3].lb,  0.25f);
    EXPECT_EQ(bout[3].ub,  1.0f);
    EXPECT_EQ(bout[4].lb, -12.0f);
    EXPECT_EQ(bout[4].ub,  15.0f);

    // Unary domain edge cases
    const std::vector<interval32> uin = {
        { -3.0f,  2.0f }, // sqr -> [0, 9]
        { -4.0f, -1.0f }, // sqrt -> empty
        { -4.0f,  9.0f }, // sqrt -> [0, 3]
        { -2.0f,  0.0f }, // log -> empty
        { -2.0f,  1.0f }, // log -> [-inf, >=0]
    };
    const std::vector<UnaryOp> uops = {
        UnaryOp::Sqr, UnaryOp::Sqrt, UnaryOp::Sqrt, UnaryOp::Log, UnaryOp::Log
    };
    const int un = static_cast<int>(uops.size());
    std::vector<interval32> uout(un);

    interval32 *d_uin = nullptr, *d_uout = nullptr;
    UnaryOp* d_uops = nullptr;
    CUDA_CHECK(cudaMalloc(&d_uin,  un * sizeof(interval32)));
    CUDA_CHECK(cudaMalloc(&d_uops, un * sizeof(UnaryOp)));
    CUDA_CHECK(cudaMalloc(&d_uout, un * sizeof(interval32)));
    CUDA_CHECK(cudaMemcpy(d_uin,  uin.data(),  un * sizeof(interval32), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_uops, uops.data(), un * sizeof(UnaryOp),    cudaMemcpyHostToDevice));

    kernel_unary_batch<<<1, 32>>>(d_uin, d_uops, d_uout, un);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(uout.data(), d_uout, un * sizeof(interval32), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_uin));
    CUDA_CHECK(cudaFree(d_uops));
    CUDA_CHECK(cudaFree(d_uout));

    EXPECT_EQ(uout[0].lb, 0.0f);
    EXPECT_EQ(uout[0].ub, 9.0f);
    EXPECT_TRUE(is_empty(uout[1]));
    EXPECT_EQ(uout[2].lb, 0.0f);
    EXPECT_EQ(uout[2].ub, 3.0f);
    EXPECT_TRUE(is_empty(uout[3]));
    EXPECT_EQ(uout[4].lb, -INFINITY);
    EXPECT_GE(uout[4].ub, 0.0f);
}

TEST(IntervalMath, PowEdgeCases)
{
    const std::vector<interval32> in = {
        EmptyInterval32(),
        {  0.0f, 0.0f }, // n = 0  -> [1, 1]
        { -3.0f, 2.0f }, // n = 2  -> [0, 9]
        {  2.0f, 3.0f }, // n = 2  -> [4, 9]
        {  0.0f, 0.0f }, // n = -2 -> empty
        { -2.0f, 2.0f }, // n = -2 -> [0.25, +inf]
        { -2.0f, 3.0f }, // n = 3  -> [-8, 27]
        {  0.0f, 0.0f }, // n = 3  -> [0, 0]
        {  0.0f, 0.0f }, // n = -3 -> empty
        { -2.0f, 2.0f }, // n = -3 -> [-inf, +inf]
        {  2.0f, 4.0f }, // n = -3 -> [1/64, 1/8]
        {  0.0f, 0.0f }, // n = INT_MIN -> empty (no UB)
        {  1.0f, 1.0f }, // n = INT_MIN -> [1, 1]
    };
    const std::vector<int> exps = {
        0, 0, 2, 2, -2, -2, 3, 3, -3, -3, -3, INT_MIN, INT_MIN
    };
    const int n = static_cast<int>(in.size());
    std::vector<interval32> out(n);

    interval32 *d_in = nullptr, *d_out = nullptr;
    int* d_exps = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in,   n * sizeof(interval32)));
    CUDA_CHECK(cudaMalloc(&d_exps, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_out,  n * sizeof(interval32)));
    CUDA_CHECK(cudaMemcpy(d_in,   in.data(),   n * sizeof(interval32), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_exps, exps.data(), n * sizeof(int),        cudaMemcpyHostToDevice));

    kernel_pow_int_batch<<<1, 32>>>(d_in, d_exps, d_out, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(out.data(), d_out, n * sizeof(interval32), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_exps));
    CUDA_CHECK(cudaFree(d_out));

    EXPECT_TRUE(is_empty(out[0]));
    EXPECT_EQ(out[1].lb,  1.0f);  EXPECT_EQ(out[1].ub,  1.0f);
    EXPECT_EQ(out[2].lb,  0.0f);  EXPECT_EQ(out[2].ub,  9.0f);
    EXPECT_EQ(out[3].lb,  4.0f);  EXPECT_EQ(out[3].ub,  9.0f);
    EXPECT_TRUE(is_empty(out[4]));
    EXPECT_EQ(out[5].lb,  0.25f); EXPECT_EQ(out[5].ub,  INFINITY);
    EXPECT_EQ(out[6].lb, -8.0f);  EXPECT_EQ(out[6].ub,  27.0f);
    EXPECT_EQ(out[7].lb,  0.0f);  EXPECT_EQ(out[7].ub,  0.0f);
    EXPECT_TRUE(is_empty(out[8]));
    EXPECT_EQ(out[9].lb, -INFINITY); EXPECT_EQ(out[9].ub, INFINITY);
    EXPECT_EQ(out[10].lb, 1.0f / 64.0f); EXPECT_EQ(out[10].ub, 1.0f / 8.0f);
    EXPECT_TRUE(is_empty(out[11]));
    EXPECT_EQ(out[12].lb, 1.0f);  EXPECT_EQ(out[12].ub, 1.0f);
}

TEST(IntervalMath, TrigQuadrantEdgeCases)
{
    const std::vector<interval32> in = {
        {  1.0f,  2.0f }, // sin straddles +pi/2 -> ub == 1
        {  4.0f,  5.0f }, // sin straddles +3pi/2 -> lb == -1
        { -2.0f, -1.0f }, // sin straddles -pi/2 -> lb == -1
        { -5.0f, -4.0f }, // sin straddles -3pi/2 -> ub == 1
        {  0.0f,  7.0f }, // sin width >= 2pi -> [-1, 1]
        {  2e6f,  2e6f + 0.1f }, // sin |x| > 1e6 -> [-1, 1]
        {  NAN,   1.0f }, // sin NaN guard -> empty

        { -0.5f,  0.5f }, // cos straddles 0 -> ub == 1
        {  0.0f,  0.5f }, // cos endpoint at 0 -> ub == 1
        {  3.0f,  3.5f }, // cos straddles +pi -> lb == -1
        { -3.5f, -3.0f }, // cos straddles -pi -> lb == -1
        {  6.0f,  6.5f }, // cos straddles +2pi -> ub == 1
        { -1e7f, -1e7f + 0.1f }, // cos |x| > 1e6 -> [-1, 1]
        {  1.0f,  NAN  }, // cos NaN guard -> empty
    };
    const std::vector<UnaryOp> ops = {
        UnaryOp::Sin, UnaryOp::Sin, UnaryOp::Sin, UnaryOp::Sin, UnaryOp::Sin, UnaryOp::Sin, UnaryOp::Sin,
        UnaryOp::Cos, UnaryOp::Cos, UnaryOp::Cos, UnaryOp::Cos, UnaryOp::Cos, UnaryOp::Cos, UnaryOp::Cos
    };
    const int n = static_cast<int>(in.size());
    std::vector<interval32> out(n);

    interval32 *d_in = nullptr, *d_out = nullptr;
    UnaryOp* d_ops = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in,  n * sizeof(interval32)));
    CUDA_CHECK(cudaMalloc(&d_ops, n * sizeof(UnaryOp)));
    CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(interval32)));
    CUDA_CHECK(cudaMemcpy(d_in,  in.data(),  n * sizeof(interval32), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ops, ops.data(), n * sizeof(UnaryOp),    cudaMemcpyHostToDevice));

    kernel_unary_batch<<<1, 32>>>(d_in, d_ops, d_out, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(out.data(), d_out, n * sizeof(interval32), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_ops));
    CUDA_CHECK(cudaFree(d_out));

    // sin checks
    EXPECT_EQ(out[0].ub,  1.0f);  EXPECT_LE(out[0].lb, std::sin(1.0));
    EXPECT_EQ(out[1].lb, -1.0f);  EXPECT_GE(out[1].ub, std::sin(4.0));
    EXPECT_EQ(out[2].lb, -1.0f);  EXPECT_GE(out[2].ub, std::sin(-1.0));
    EXPECT_EQ(out[3].ub,  1.0f);  EXPECT_LE(out[3].lb, std::sin(-4.0));
    EXPECT_EQ(out[4].lb, -1.0f);  EXPECT_EQ(out[4].ub,  1.0f);
    EXPECT_EQ(out[5].lb, -1.0f);  EXPECT_EQ(out[5].ub,  1.0f);
    EXPECT_TRUE(out[6].empty());

    // cos checks
    EXPECT_EQ(out[7].ub,  1.0f);  EXPECT_LE(out[7].lb, std::cos(0.5));
    EXPECT_EQ(out[8].ub,  1.0f);  EXPECT_LE(out[8].lb, std::cos(0.5));
    EXPECT_EQ(out[9].lb, -1.0f);  EXPECT_GE(out[9].ub, std::cos(3.5));
    EXPECT_EQ(out[10].lb, -1.0f); EXPECT_GE(out[10].ub, std::cos(-3.5));
    EXPECT_EQ(out[11].ub,  1.0f); EXPECT_LE(out[11].lb, std::cos(6.0));
    EXPECT_EQ(out[12].lb, -1.0f); EXPECT_EQ(out[12].ub,  1.0f);
    EXPECT_TRUE(out[13].empty());
}

// ============================================================================
// Exhaustive Sweeps Across All ~4.28 Billion Finite FP32 Values
// ============================================================================

TEST(IntervalMathExhaustive, UlpMonotonicityAndSaturation)
{
    RunSoundnessCheck([](FailureRecord* d_rec) {
        kernel_ulp_exhaustive<<<4096, 256>>>(d_rec);
    });
}

TEST(IntervalMathExhaustive, SqrtAllFiniteFloats)
{
    RunSoundnessCheck([](FailureRecord* d_rec) {
        kernel_exhaustive_unary<<<4096, 256>>>(UnaryOp::Sqrt, d_rec);
    });
}

TEST(IntervalMathExhaustive, ExpAllFiniteFloats)
{
    RunSoundnessCheck([](FailureRecord* d_rec) {
        kernel_exhaustive_unary<<<4096, 256>>>(UnaryOp::Exp, d_rec);
    });
}

TEST(IntervalMathExhaustive, LogAllFiniteFloats)
{
    RunSoundnessCheck([](FailureRecord* d_rec) {
        kernel_exhaustive_unary<<<4096, 256>>>(UnaryOp::Log, d_rec);
    });
}

TEST(IntervalMathExhaustive, SinAllFiniteFloats)
{
    RunSoundnessCheck([](FailureRecord* d_rec) {
        kernel_exhaustive_unary<<<4096, 256>>>(UnaryOp::Sin, d_rec);
    });
}

TEST(IntervalMathExhaustive, CosAllFiniteFloats)
{
    RunSoundnessCheck([](FailureRecord* d_rec) {
        kernel_exhaustive_unary<<<4096, 256>>>(UnaryOp::Cos, d_rec);
    });
}

// ============================================================================
// Randomized Interval Containment Fuzzing (~1M Intervals per Operation)
// ============================================================================

TEST(IntervalMathFuzz, BinaryOperators)
{
    constexpr int kBlocks = 256;
    constexpr int kThreads = 256;
    constexpr int kTrials = 16; // 1,048,576 intervals per op

    for (BinaryOp op : { BinaryOp::Add, BinaryOp::Sub, BinaryOp::Mul, BinaryOp::Div })
    {
        RunSoundnessCheck([=](FailureRecord* d_rec) {
            kernel_fuzz_binary<<<kBlocks, kThreads>>>(op, kTrials, 0x12345678ull + static_cast<uint64_t>(op), d_rec);
        });
    }
}

TEST(IntervalMathFuzz, UnaryAndTranscendentals)
{
    constexpr int kBlocks = 256;
    constexpr int kThreads = 256;
    constexpr int kTrials = 16;

    for (UnaryOp op : { UnaryOp::Neg, UnaryOp::Sqr, UnaryOp::Sqrt, UnaryOp::Exp, UnaryOp::Log, UnaryOp::Sin, UnaryOp::Cos })
    {
        RunSoundnessCheck([=](FailureRecord* d_rec) {
            kernel_fuzz_unary<<<kBlocks, kThreads>>>(op, kTrials, 0x87654321ull + static_cast<uint64_t>(op), d_rec);
        });
    }
}

TEST(IntervalMathFuzz, PowIntAndFloat)
{
    constexpr int kBlocks = 256;
    constexpr int kThreads = 256;
    constexpr int kTrials = 16;

    RunSoundnessCheck([=](FailureRecord* d_rec) {
        kernel_fuzz_pow_int<<<kBlocks, kThreads>>>(kTrials, 0xabcdef01ull, d_rec);
    });

    RunSoundnessCheck([=](FailureRecord* d_rec) {
        kernel_fuzz_pow_float<<<kBlocks, kThreads>>>(kTrials, 0x0fedcba9ull, d_rec);
    });
}
