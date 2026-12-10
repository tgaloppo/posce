#include <gtest/gtest.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <climits>
#include <cstring>
#include <vector>
#include <posce/internal/interval_ad.hpp>
#include <posce/internal/box_eval.hpp>

using namespace posce;
using namespace posce::internal;

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err__ = (call);                                           \
        ASSERT_EQ(err__, cudaSuccess) << cudaGetErrorString(err__);           \
    } while (0)

namespace {

// ============================================================================
// Device Objectives
// ============================================================================

struct ChunkedObj5D
{
    template <typename Vec>
    __device__ auto operator()(const Vec& x) const
    {
        return sin(x[0] * x[1]) + exp(x[2] * 0.25f) - log(x[3] + 2.0f)
             + sqr(x[4]) / (x[0] + 3.0f) + 1.5f * x[1] - 0.5f;
    }
};

struct FuzzCompositeObj
{
    template <typename Vec>
    __device__ auto operator()(const Vec& x) const
    {
        // Hits +, -, *, /, unary -, scalar-dual mixes, sqr, sqrt, exp, log,
        // pow(int), pow(float), sin, cos.
        auto a = sin(x[0] * 1.3f - 0.2f) + cos(x[1] * x[2]);
        auto b = exp(0.25f * x[0]) / (2.0f + sqr(x[1]));
        auto c = sqrt(x[2] + 3.0f) * log(x[3] + 3.0f);
        auto d = pow(x[0] + 0.5f, 3) - pow(x[3] + 2.5f, 1.5f);
        auto e = 2.0f / (x[1] + 4.0f) + (-x[2]) / 3.0f;
        return a + b + c + d + e;
    }
};

struct SingularitySqrtObj
{
    template <typename Vec>
    __device__ auto operator()(const Vec& x) const
    {
        return sqrt(x[0]) + x[1];
    }
};

struct SingularityLogObj
{
    template <typename Vec>
    __device__ auto operator()(const Vec& x) const
    {
        return log(x[0]) + sin(x[1]);
    }
};

struct SingularityDivObj
{
    template <typename Vec>
    __device__ auto operator()(const Vec& x) const
    {
        return 1.0f / x[0] + 2.0f * x[1];
    }
};

struct MonotonicObj3D
{
    template <typename Vec>
    __device__ auto operator()(const Vec& x) const
    {
        return x[0] - x[1] + sqr(x[2]);
    }
};

struct MultiChunkCoupledObj
{
    template <typename Vec>
    __device__ auto operator()(const Vec& x) const
    {
        return x[0] + x[0] * x[1];
    }
};

struct CenteredFormObj
{
    template <typename Vec>
    __device__ auto operator()(const Vec& x) const
    {
        return sqr(x[0]) - x[0];
    }
};

// ============================================================================
// 1. Chunking Invariance (K = 1, 2, 4, 8 on D = 5)
// ============================================================================

template <int K>
__global__ void eval_chunked_5d_kernel(const interval32* box,
                                       interval32* out_val,
                                       interval32* out_grad)
{
    constexpr int D = 5;
    ChunkedObj5D f;
    for (int base = 0; base < D; base += K)
    {
        interval32_ad_gradient<K> view{ box, base };
        interval32_ad<K> r = f(view);
        if (base == 0) *out_val = r.val;
        for (int j = 0; j < K && base + j < D; ++j)
        {
            out_grad[base + j] = r.d[j];
        }
    }
}

template <int K>
__global__ void eval_prune_5d_kernel(const interval32* box_in,
                                     const interval32* domain,
                                     BoxEvalResult* out_res)
{
    interval32 local_box[5];
    interval32 grad[5];
    float center[5];
    for (int i = 0; i < 5; ++i) local_box[i] = box_in[i];
    *out_res = eval_box_and_prune<K>(ChunkedObj5D{}, local_box, domain, 5, true, center, grad);
}

// ============================================================================
// 2. Fuzzed AD Soundness (FP64 Analytic Reference)
// ============================================================================

__device__ __forceinline__ uint32_t xorshift32(uint32_t& state)
{
    uint32_t x = state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    state = x;
    return x;
}

__device__ __forceinline__ float rand_uniform(uint32_t& state, float lo, float hi)
{
    float u = static_cast<float>(xorshift32(state) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
    return lo + u * (hi - lo);
}

__device__ void eval_fuzz_fp64(const double x[4], double& val, double g[4])
{
    const double x0 = x[0], x1 = x[1], x2 = x[2], x3 = x[3];

    const double u_a0 = x0 * 1.3 - 0.2;
    const double u_a1 = x1 * x2;
    const double a = ::sin(u_a0) + ::cos(u_a1);

    const double exp_t = ::exp(0.25 * x0);
    const double den_b = 2.0 + x1 * x1;
    const double b = exp_t / den_b;

    const double sq_c = ::sqrt(x2 + 3.0);
    const double lg_c = ::log(x3 + 3.0);
    const double c = sq_c * lg_c;

    const double d0 = x0 + 0.5;
    const double d3 = x3 + 2.5;
    const double d = (d0 * d0 * d0) - ::pow(d3, 1.5);

    const double den_e = x1 + 4.0;
    const double e = 2.0 / den_e - x2 / 3.0;

    val = a + b + c + d + e;

    g[0] = 1.3 * ::cos(u_a0) + (0.25 * exp_t) / den_b + 3.0 * d0 * d0;
    g[1] = -::sin(u_a1) * x2 - (exp_t * 2.0 * x1) / (den_b * den_b) - 2.0 / (den_e * den_e);
    g[2] = -::sin(u_a1) * x1 + (0.5 / sq_c) * lg_c - (1.0 / 3.0);
    g[3] = sq_c / (x3 + 3.0) - 1.5 * ::pow(d3, 0.5);
}

template <int K>
__global__ void fuzz_ad_soundness_kernel(int num_boxes,
                                         uint32_t seed_offset,
                                         uint32_t* fail_count)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_boxes) return;

    uint32_t rng = 0x9E3779B9u ^ (static_cast<uint32_t>(tid + 1) * 747796405u) ^ seed_offset;

    interval32 box[4];
    for (int i = 0; i < 4; ++i)
    {
        float lo = rand_uniform(rng, -1.5f, 1.5f);
        float w  = rand_uniform(rng, 0.0f, 0.5f);
        box[i] = interval32{ lo, lo + w };
    }

    FuzzCompositeObj f;
    interval32 f_val;
    interval32 grad[4];

    for (int base = 0; base < 4; base += K)
    {
        interval32_ad_gradient<K> view{ box, base };
        interval32_ad<K> r = f(view);
        if (base == 0) f_val = r.val;
        for (int j = 0; j < K && base + j < 4; ++j)
        {
            grad[base + j] = r.d[j];
        }
    }

    if (isnan(f_val.lb) || isnan(f_val.ub) || f_val.lb > f_val.ub)
    {
        atomicAdd(fail_count, 1u);
        return;
    }
    for (int i = 0; i < 4; ++i)
    {
        if (isnan(grad[i].lb) || isnan(grad[i].ub) || grad[i].lb > grad[i].ub)
        {
            atomicAdd(fail_count, 1u);
            return;
        }
    }

    // Sample midpoint, lower corner, upper corner, and 5 random interior points
    for (int s = 0; s < 8; ++s)
    {
        double pt[4];
        for (int i = 0; i < 4; ++i)
        {
            if (s == 0)      pt[i] = static_cast<double>(box[i].lb);
            else if (s == 1) pt[i] = static_cast<double>(box[i].ub);
            else if (s == 2) pt[i] = 0.5 * (static_cast<double>(box[i].lb) + static_cast<double>(box[i].ub));
            else             pt[i] = static_cast<double>(rand_uniform(rng, box[i].lb, box[i].ub));
        }

        double ref_val = 0.0;
        double ref_g[4];
        eval_fuzz_fp64(pt, ref_val, ref_g);

        if (ref_val < static_cast<double>(f_val.lb) || ref_val > static_cast<double>(f_val.ub))
        {
            atomicAdd(fail_count, 1u);
            return;
        }
        for (int i = 0; i < 4; ++i)
        {
            if (ref_g[i] < static_cast<double>(grad[i].lb) || ref_g[i] > static_cast<double>(grad[i].ub))
            {
                atomicAdd(fail_count, 1u);
                return;
            }
        }
    }
}

// ============================================================================
// 3. Singularity & Zero-Lane Isolation
// ============================================================================

template <typename Obj>
__global__ void eval_2d_kernel(Obj f, interval32 x0, interval32 x1, interval32_ad<2>* out)
{
    interval32 box[2] = { x0, x1 };
    interval32_ad_gradient<2> view{ box, 0 };
    *out = f(view);
}

// ============================================================================
// 4. Integer pow(u, n) Corners
// ============================================================================

__global__ void eval_pow_int_kernel(interval32 x0, interval32 x1, int n, interval32_ad<2>* out)
{
    interval32 box[2] = { x0, x1 };
    interval32_ad_gradient<2> view{ box, 0 };
    *out = pow(view[0], n);
}

// ============================================================================
// 5. Empty Propagation
// ============================================================================

__global__ void eval_empty_cases_kernel(bool* out_flags)
{
    float center[2];
    interval32 grad[2];
    interval32 dom[2] = { interval32{ -10.0f, 10.0f }, interval32{ -10.0f, 10.0f } };

    // Case 0: sqrt of negative box
    {
        interval32 box[2] = { interval32{ -4.0f, -1.0f }, interval32{ 1.0f, 2.0f } };
        auto res = eval_box_and_prune<2>(SingularitySqrtObj{}, box, dom, 2, true, center, grad);
        out_flags[0] = (!res.keep) && (res.f_box.lb > res.f_box.ub);
    }

    // Case 1: log of strictly negative box
    {
        interval32 box[2] = { interval32{ -2.0f, -0.5f }, interval32{ 0.0f, 1.0f } };
        auto res = eval_box_and_prune<2>(SingularityLogObj{}, box, dom, 2, true, center, grad);
        out_flags[1] = (!res.keep) && (res.f_box.lb > res.f_box.ub);
    }

    // Case 2: empty input box
    {
        interval32 box[2] = { EmptyInterval32(), interval32{ 0.0f, 1.0f } };
        auto res = eval_box_and_prune<2>(SingularityDivObj{}, box, dom, 2, true, center, grad);
        out_flags[2] = (!res.keep) && (res.f_box.lb > res.f_box.ub);
    }

    // Case 3: direct dual propagation empties both val and d[]
    {
        interval32 box[2] = { interval32{ -4.0f, -1.0f }, interval32{ 1.0f, 2.0f } };
        interval32_ad_gradient<2> view{ box, 0 };
        auto r = sqrt(view[0]) + view[1];
        out_flags[3] = (r.val.lb > r.val.ub) && (r.d[0].lb > r.d[0].ub) && (r.d[1].lb > r.d[1].ub);
    }
}

// ============================================================================
// 6. Monotonicity Pruning & Multi-Chunk Collapse
// ============================================================================

template <int K, int MaxDim, typename Obj>
__global__ void prune_single_box_kernel(Obj f,
                                        interval32* box_inout,
                                        const interval32* domain,
                                        int dim,
                                        BoxEvalResult* out_res)
{
    float center[MaxDim];
    interval32 grad[MaxDim];
    *out_res = eval_box_and_prune<K>(f, box_inout, domain, dim, true, center, grad);
}

// ============================================================================
// 7. Centered Form Tightening & Non-Finite Safety
// ============================================================================

__global__ void centered_form_kernel(interval32 box_in,
                                     interval32 dom_in,
                                     interval32* out_nat,
                                     BoxEvalResult* out_res)
{
    float      center[1];
    interval32 grad[1];
    interval32 box[1] = { box_in };
    interval32 dom[1] = { dom_in };

    *out_nat = sqr(box_in) - box_in;
    *out_res = eval_box_and_prune<1>(CenteredFormObj{}, box, dom, 1, true, center, grad);
}

} // namespace

// ============================================================================
// GoogleTest Cases
// ============================================================================

TEST(DualIntervalTest, ChunkingInvariance5D)
{
    interval32 h_box[5] = {
        { -0.5f,  0.5f },
        {  0.2f,  0.8f },
        { -1.0f,  1.0f },
        {  0.5f,  2.5f },
        { -0.75f, 0.25f }
    };
    interval32 h_dom[5] = {
        { -2.0f, 2.0f },
        { -2.0f, 2.0f },
        { -2.0f, 2.0f },
        { -1.0f, 5.0f },
        { -2.0f, 2.0f }
    };

    interval32 *d_box = nullptr, *d_dom = nullptr, *d_val = nullptr, *d_grad = nullptr;
    BoxEvalResult* d_res = nullptr;
    CUDA_CHECK(cudaMalloc(&d_box, sizeof(h_box)));
    CUDA_CHECK(cudaMalloc(&d_dom, sizeof(h_dom)));
    CUDA_CHECK(cudaMalloc(&d_val, sizeof(interval32)));
    CUDA_CHECK(cudaMalloc(&d_grad, 5 * sizeof(interval32)));
    CUDA_CHECK(cudaMalloc(&d_res, sizeof(BoxEvalResult)));
    CUDA_CHECK(cudaMemcpy(d_box, h_box, sizeof(h_box), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dom, h_dom, sizeof(h_dom), cudaMemcpyHostToDevice));

    interval32 ref_val;
    interval32 ref_grad[5];
    BoxEvalResult ref_res;

    eval_chunked_5d_kernel<1><<<1, 1>>>(d_box, d_val, d_grad);
    eval_prune_5d_kernel<1><<<1, 1>>>(d_box, d_dom, d_res);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(&ref_val, d_val, sizeof(interval32), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ref_grad, d_grad, sizeof(ref_grad), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&ref_res, d_res, sizeof(BoxEvalResult), cudaMemcpyDeviceToHost));

    auto check_k = [&](auto k_tag) {
        constexpr int K = decltype(k_tag)::value;
        interval32 val;
        interval32 grad[5];
        BoxEvalResult res;

        eval_chunked_5d_kernel<K><<<1, 1>>>(d_box, d_val, d_grad);
        eval_prune_5d_kernel<K><<<1, 1>>>(d_box, d_dom, d_res);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(&val, d_val, sizeof(interval32), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(grad, d_grad, sizeof(grad), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&res, d_res, sizeof(BoxEvalResult), cudaMemcpyDeviceToHost));

        EXPECT_EQ(std::memcmp(&val, &ref_val, sizeof(interval32)), 0) << "K=" << K;
        for (int i = 0; i < 5; ++i)
        {
            EXPECT_EQ(std::memcmp(&grad[i], &ref_grad[i], sizeof(interval32)), 0)
                << "K=" << K << " i=" << i;
        }
        EXPECT_EQ(res.keep, ref_res.keep) << "K=" << K;
        EXPECT_EQ(std::memcmp(&res.f_box, &ref_res.f_box, sizeof(interval32)), 0) << "K=" << K;
        EXPECT_EQ(std::memcmp(&res.f_mid, &ref_res.f_mid, sizeof(interval32)), 0) << "K=" << K;
    };

    check_k(std::integral_constant<int, 2>{});
    check_k(std::integral_constant<int, 4>{});
    check_k(std::integral_constant<int, 8>{});

    cudaFree(d_box);
    cudaFree(d_dom);
    cudaFree(d_val);
    cudaFree(d_grad);
    cudaFree(d_res);
}

TEST(DualIntervalTest, FuzzedADSoundness)
{
    constexpr int kNumBoxes = 65536;
    constexpr int kBlock = 256;
    constexpr int kGrid = (kNumBoxes + kBlock - 1) / kBlock;

    uint32_t* d_fail = nullptr;
    CUDA_CHECK(cudaMalloc(&d_fail, sizeof(uint32_t)));

    auto run_fuzz = [&](auto k_tag, uint32_t seed) {
        constexpr int K = decltype(k_tag)::value;
        uint32_t zero = 0;
        CUDA_CHECK(cudaMemcpy(d_fail, &zero, sizeof(uint32_t), cudaMemcpyHostToDevice));
        fuzz_ad_soundness_kernel<K><<<kGrid, kBlock>>>(kNumBoxes, seed, d_fail);
        CUDA_CHECK(cudaDeviceSynchronize());
        uint32_t h_fail = 0;
        CUDA_CHECK(cudaMemcpy(&h_fail, d_fail, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        EXPECT_EQ(h_fail, 0u) << "AD soundness violation for K=" << K;
    };

    run_fuzz(std::integral_constant<int, 1>{}, 0x11111111u);
    run_fuzz(std::integral_constant<int, 2>{}, 0x22222222u);
    run_fuzz(std::integral_constant<int, 4>{}, 0x44444444u);
    run_fuzz(std::integral_constant<int, 8>{}, 0x88888888u);

    cudaFree(d_fail);
}

TEST(DualIntervalTest, SingularityAndZeroLaneIsolation)
{
    interval32_ad<2>* d_out = nullptr;
    interval32_ad<2> h_out;
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(interval32_ad<2>)));

    // sqrt(x[0]) + x[1] with 0 in x[0]
    eval_2d_kernel<<<1, 1>>>(SingularitySqrtObj{}, interval32{ 0.0f, 1.0f }, interval32{ 1.0f, 2.0f }, d_out);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(&h_out, d_out, sizeof(h_out), cudaMemcpyDeviceToHost));
    EXPECT_TRUE(std::isinf(h_out.d[0].ub) && h_out.d[0].ub > 0.0f);
    EXPECT_FLOAT_EQ(h_out.d[1].lb, 1.0f);
    EXPECT_FLOAT_EQ(h_out.d[1].ub, 1.0f);

    // log(x[0]) + sin(x[1]) with 0 in x[0]
    eval_2d_kernel<<<1, 1>>>(SingularityLogObj{}, interval32{ 0.0f, 2.0f }, interval32{ 0.0f, 0.5f }, d_out);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(&h_out, d_out, sizeof(h_out), cudaMemcpyDeviceToHost));
    EXPECT_TRUE(std::isinf(h_out.d[0].ub) && h_out.d[0].ub > 0.0f);
    EXPECT_TRUE(std::isfinite(h_out.d[1].lb) && std::isfinite(h_out.d[1].ub));
    EXPECT_LE(h_out.d[1].lb, std::cos(0.5));
    EXPECT_GE(h_out.d[1].ub, 1.0);

    // 1/x[0] + 2*x[1] with x[0] straddling 0
    eval_2d_kernel<<<1, 1>>>(SingularityDivObj{}, interval32{ -1.0f, 1.0f }, interval32{ 0.5f, 1.5f }, d_out);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(&h_out, d_out, sizeof(h_out), cudaMemcpyDeviceToHost));
    EXPECT_TRUE(std::isinf(h_out.d[0].lb) && h_out.d[0].lb < 0.0f);
    EXPECT_TRUE(std::isinf(h_out.d[0].ub) && h_out.d[0].ub > 0.0f);
    EXPECT_FLOAT_EQ(h_out.d[1].lb, 2.0f);
    EXPECT_FLOAT_EQ(h_out.d[1].ub, 2.0f);

    cudaFree(d_out);
}

TEST(DualIntervalTest, PowIntCorners)
{
    interval32_ad<2>* d_out = nullptr;
    interval32_ad<2> h_out;
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(interval32_ad<2>)));

    auto run_pow = [&](interval32 x0, int n) {
        eval_pow_int_kernel<<<1, 1>>>(x0, interval32{ 1.0f, 2.0f }, n, d_out);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(&h_out, d_out, sizeof(h_out), cudaMemcpyDeviceToHost));
    };

    // n = 0 on [0, 0]
    run_pow(interval32{ 0.0f, 0.0f }, 0);
    EXPECT_FLOAT_EQ(h_out.val.lb, 1.0f);
    EXPECT_FLOAT_EQ(h_out.val.ub, 1.0f);
    EXPECT_FLOAT_EQ(h_out.d[0].lb, 0.0f);
    EXPECT_FLOAT_EQ(h_out.d[0].ub, 0.0f);

    // n = 1 on [0, 0]
    run_pow(interval32{ 0.0f, 0.0f }, 1);
    EXPECT_FLOAT_EQ(h_out.val.lb, 0.0f);
    EXPECT_FLOAT_EQ(h_out.val.ub, 0.0f);
    EXPECT_FLOAT_EQ(h_out.d[0].lb, 1.0f);
    EXPECT_FLOAT_EQ(h_out.d[0].ub, 1.0f);
    EXPECT_FLOAT_EQ(h_out.d[1].lb, 0.0f);
    EXPECT_FLOAT_EQ(h_out.d[1].ub, 0.0f);

    // n = -2 on [2, 2]: val = 0.25, deriv = -2 * 2^-3 = -0.25
    run_pow(interval32{ 2.0f, 2.0f }, -2);
    EXPECT_LE(h_out.val.lb, 0.25f);
    EXPECT_GE(h_out.val.ub, 0.25f);
    EXPECT_LE(h_out.d[0].lb, -0.25f);
    EXPECT_GE(h_out.d[0].ub, -0.25f);

    // n = INT_MIN: no UB, active lane widens to [-inf, +inf], inactive lane stays [0, 0]
    run_pow(interval32{ 1.5f, 2.0f }, INT_MIN);
    EXPECT_TRUE(std::isinf(h_out.d[0].lb) && h_out.d[0].lb < 0.0f);
    EXPECT_TRUE(std::isinf(h_out.d[0].ub) && h_out.d[0].ub > 0.0f);
    EXPECT_FLOAT_EQ(h_out.d[1].lb, 0.0f);
    EXPECT_FLOAT_EQ(h_out.d[1].ub, 0.0f);

    cudaFree(d_out);
}

TEST(DualIntervalTest, EmptyPropagation)
{
    bool* d_flags = nullptr;
    bool h_flags[4] = {};
    CUDA_CHECK(cudaMalloc(&d_flags, sizeof(h_flags)));

    eval_empty_cases_kernel<<<1, 1>>>(d_flags);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_flags, d_flags, sizeof(h_flags), cudaMemcpyDeviceToHost));

    EXPECT_TRUE(h_flags[0]) << "sqrt([-4, -1]) did not discard cleanly";
    EXPECT_TRUE(h_flags[1]) << "log([-2, -0.5]) did not discard cleanly";
    EXPECT_TRUE(h_flags[2]) << "empty input box did not discard cleanly";
    EXPECT_TRUE(h_flags[3]) << "empty dual did not propagate to d[]";

    cudaFree(d_flags);
}

TEST(DualIntervalTest, MonotonicityPruningAndMultiChunkCollapse)
{
    interval32 *d_box = nullptr, *d_dom = nullptr;
    BoxEvalResult* d_res = nullptr;
    CUDA_CHECK(cudaMalloc(&d_box, 3 * sizeof(interval32)));
    CUDA_CHECK(cudaMalloc(&d_dom, 3 * sizeof(interval32)));
    CUDA_CHECK(cudaMalloc(&d_res, sizeof(BoxEvalResult)));

    auto run_prune3 = [&](interval32 box[3], const interval32 dom[3], BoxEvalResult& res) {
        CUDA_CHECK(cudaMemcpy(d_box, box, 3 * sizeof(interval32), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_dom, dom, 3 * sizeof(interval32), cudaMemcpyHostToDevice));
        prune_single_box_kernel<4,3><<<1, 1>>>(MonotonicObj3D{}, d_box, d_dom, 3, d_res);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(box, d_box, 3 * sizeof(interval32), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&res, d_res, sizeof(BoxEvalResult), cudaMemcpyDeviceToHost));
    };

    interval32 dom3[3] = { { -2.0f, 2.0f }, { -2.0f, 2.0f }, { -2.0f, 2.0f } };

    // g0 = +1 > 0 on interior box -> discard
    {
        interval32 box[3] = { { -1.0f, 1.0f }, { 0.0f, 2.0f }, { -1.0f, 1.0f } };
        BoxEvalResult res;
        run_prune3(box, dom3, res);
        EXPECT_FALSE(res.keep);
    }

    // g1 = -1 < 0 on interior box -> discard
    {
        interval32 box[3] = { { -2.0f, 0.0f }, { -1.0f, 1.0f }, { -1.0f, 1.0f } };
        BoxEvalResult res;
        run_prune3(box, dom3, res);
        EXPECT_FALSE(res.keep);
    }

    // g0 > 0 on lower boundary, g1 < 0 on upper boundary, 0 in g2 -> collapse x0 & x1, keep x2
    {
        interval32 box[3] = { { -2.0f, 0.0f }, { 0.0f, 2.0f }, { -1.0f, 1.0f } };
        BoxEvalResult res;
        run_prune3(box, dom3, res);
        EXPECT_TRUE(res.keep);
        EXPECT_FLOAT_EQ(box[0].lb, -2.0f);
        EXPECT_FLOAT_EQ(box[0].ub, -2.0f);
        EXPECT_FLOAT_EQ(box[1].lb,  2.0f);
        EXPECT_FLOAT_EQ(box[1].ub,  2.0f);
        EXPECT_FLOAT_EQ(box[2].lb, -1.0f);
        EXPECT_FLOAT_EQ(box[2].ub,  1.0f);
    }

    // Multi-chunk interaction (K = 1, D = 2): collapsing x0 in chunk 0 tightens f_nat in chunk 1
    {
        interval32 dom2[2] = { { 1.0f, 3.0f }, { 0.5f, 2.0f } };
        interval32 box2[2] = { { 1.0f, 3.0f }, { 0.5f, 2.0f } };
        BoxEvalResult res;
        CUDA_CHECK(cudaMemcpy(d_box, box2, 2 * sizeof(interval32), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_dom, dom2, 2 * sizeof(interval32), cudaMemcpyHostToDevice));
        prune_single_box_kernel<1,2><<<1, 1>>>(MultiChunkCoupledObj{}, d_box, d_dom, 2, d_res);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(box2, d_box, 2 * sizeof(interval32), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&res, d_res, sizeof(BoxEvalResult), cudaMemcpyDeviceToHost));

        EXPECT_TRUE(res.keep);
        EXPECT_FLOAT_EQ(box2[0].lb, 1.0f);
        EXPECT_FLOAT_EQ(box2[0].ub, 1.0f);
        EXPECT_FLOAT_EQ(box2[1].lb, 0.5f);
        EXPECT_FLOAT_EQ(box2[1].ub, 0.5f);
        // Plain chunk-0 natural upper bound is 3 + 3*2 = 9; post-collapse x0=1 gives <= 3
        EXPECT_LE(res.f_box.ub, 3.0f);
        EXPECT_LE(res.f_box.lb, 1.5f);
        EXPECT_GE(res.f_box.ub, 1.5f);
    }

    cudaFree(d_box);
    cudaFree(d_dom);
    cudaFree(d_res);
}

TEST(DualIntervalTest, CenteredFormTighteningAndNonFiniteSafety)
{
    interval32* d_nat = nullptr;
    BoxEvalResult* d_res = nullptr;
    CUDA_CHECK(cudaMalloc(&d_nat, sizeof(interval32)));
    CUDA_CHECK(cudaMalloc(&d_res, sizeof(BoxEvalResult)));

    // x^2 - x on [0.4, 0.6]: natural width ~0.40, centered form width ~0.04
    {
        interval32 nat;
        BoxEvalResult res;
        centered_form_kernel<<<1, 1>>>(interval32{ 0.4f, 0.6f }, interval32{ -1.0f, 1.0f }, d_nat, d_res);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(&nat, d_nat, sizeof(interval32), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&res, d_res, sizeof(BoxEvalResult), cudaMemcpyDeviceToHost));

        EXPECT_TRUE(res.keep);
        EXPECT_LT(res.f_box.ub - res.f_box.lb, 0.25f * (nat.ub - nat.lb));

        // Verify containment across [0.4, 0.6]
        for (int i = 0; i <= 1000; ++i)
        {
            double x = 0.4 + (0.2 * i) / 1000.0;
            double y = x * x - x;
            EXPECT_LE(static_cast<double>(res.f_box.lb), y);
            EXPECT_GE(static_cast<double>(res.f_box.ub), y);
        }
    }

    // Non-finite box bounds must not inject NaN via mv_delta
    {
        interval32 nat;
        BoxEvalResult res;
        centered_form_kernel<<<1, 1>>>(interval32{ -INFINITY, 1.0f }, interval32{ -INFINITY, INFINITY }, d_nat, d_res);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(&nat, d_nat, sizeof(interval32), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&res, d_res, sizeof(BoxEvalResult), cudaMemcpyDeviceToHost));

        EXPECT_TRUE(res.keep);
        EXPECT_FALSE(std::isnan(res.f_box.lb));
        EXPECT_FALSE(std::isnan(res.f_box.ub));
        EXPECT_LE(res.f_box.lb, res.f_box.ub);
    }

    cudaFree(d_nat);
    cudaFree(d_res);
}
