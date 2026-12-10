#include <cmath>
#include <limits>
#include <vector>
#include <gtest/gtest.h>
#include <posce/posce.hpp>

using namespace posce;

namespace {

constexpr float kPi = 3.14159265358979323846f;

struct Quadratic1D {
    template <typename Vec>
    __host__ __device__ auto operator()(const Vec& x) const {
        auto d = x[0] - 1.25f;
        return d * d + 3.5f;
    }
};

struct Quadratic3D {
    template <typename Vec>
    __host__ __device__ auto operator()(const Vec& x) const {
        auto d0 = x[0] - 1.0f;
        auto d1 = x[1] + 0.5f;
        auto d2 = x[2] - 2.0f;
        return d0 * d0 + 2.0f * d1 * d1 + 0.5f * d2 * d2 - 1.5f;
    }
};

struct Linear2D {
    template <typename Vec>
    __host__ __device__ auto operator()(const Vec& x) const {
        return 2.0f * x[0] + 3.0f * x[1];
    }
};

struct Constant2D {
    template <typename Vec>
    __host__ __device__ auto operator()(const Vec& x) const {
        return (x[0] * 0.0f) + 4.25f;
    }
};

struct Rosenbrock2D {
    template <typename Vec>
    __host__ __device__ auto operator()(const Vec& x) const {
        auto a = 1.0f - x[0];
        auto b = x[1] - x[0] * x[0];
        return a * a + 100.0f * b * b;
    }
};

struct SixHumpCamel2D {
    template <typename Vec>
    __host__ __device__ auto operator()(const Vec& x) const {
        auto x2 = x[0] * x[0];
        auto x4 = x2 * x2;
        auto y2 = x[1] * x[1];
        return (4.0f - 2.1f * x2 + (1.0f / 3.0f) * x4) * x2
             + x[0] * x[1]
             + (-4.0f + 4.0f * y2) * y2;
    }
};

struct Rastrigin2D {
    template <typename Vec>
    __host__ __device__ auto operator()(const Vec& x) const {
        return 20.0f
             + (x[0] * x[0] - 10.0f * cos(2.0f * kPi * x[0]))
             + (x[1] * x[1] - 10.0f * cos(2.0f * kPi * x[1]));
    }
};

struct Sqrt1D {
    template <typename Vec>
    __host__ __device__ auto operator()(const Vec& x) const {
        return sqrt(x[0]);
    }
};

struct CoupledQuadratic5D {
    template <typename Vec>
    __host__ __device__ auto operator()(const Vec& x) const {
        auto u0 = x[0] - 1.0f;
        auto u1 = x[1] + 0.5f;
        auto u2 = x[2] - 0.25f;
        auto u3 = x[3] + 1.0f;
        auto u4 = x[4] - 0.75f;
        return u0 * u0 + u1 * u1 + u2 * u2 + u3 * u3 + u4 * u4
             + 0.5f * u0 * u4 - 2.0f;
    }
};

void expect_certified_enclosure(const SolverResult& res, float f_true, float eps_abs, float eps_rel) {
    EXPECT_LE(res.global_lb, f_true);
    EXPECT_GE(res.f_best, f_true);
    const float tol = std::max(eps_abs, eps_rel * std::fabs(res.f_best));
    EXPECT_LE(res.f_best - res.global_lb, tol * (1.0f + 1e-5f) + 1e-6f);
}

} // namespace

// --- Input Validation ---

TEST(PosceInputValidation, RejectsInvalidDomainsAndOptions) {
    const float nan_val = std::numeric_limits<float>::quiet_NaN();
    const float inf_val = std::numeric_limits<float>::infinity();

    // Empty domain
    {
        auto res = solve<2, 4>(Quadratic1D{}, {});
        EXPECT_EQ(res.status, SolverStatus::InvalidInput);
    }
    // dim > K
    {
        std::vector<interval32> dom = { {0.0f, 1.0f}, {0.0f, 1.0f}, {0.0f, 1.0f}, {0.0f, 1.0f}, {0.0f, 1.0f} };
        auto res = solve<2, 4>(CoupledQuadratic5D{}, dom);
        EXPECT_EQ(res.status, SolverStatus::InvalidInput);
    }
    // lb > ub
    {
        std::vector<interval32> dom = { {2.0f, 1.0f} };
        auto res = solve<1, 4>(Quadratic1D{}, dom);
        EXPECT_EQ(res.status, SolverStatus::InvalidInput);
    }
    // Non-finite bounds
    {
        EXPECT_EQ((solve<1, 4>(Quadratic1D{}, { {nan_val, 1.0f} }).status), SolverStatus::InvalidInput);
        EXPECT_EQ((solve<1, 4>(Quadratic1D{}, { {0.0f, inf_val} }).status), SolverStatus::InvalidInput);
        EXPECT_EQ((solve<1, 4>(Quadratic1D{}, { {-inf_val, 0.0f} }).status), SolverStatus::InvalidInput);
    }
    // Invalid SolverOptions
    {
        std::vector<interval32> dom = { {-1.0f, 1.0f} };
        SolverOptions opts;

        opts = {}; opts.wave_capacity = 0;
        EXPECT_EQ((solve<1, 4>(Quadratic1D{}, dom, opts).status), SolverStatus::InvalidInput);

        opts = {}; opts.block_size = 0;
        EXPECT_EQ((solve<1, 4>(Quadratic1D{}, dom, opts).status), SolverStatus::InvalidInput);

        opts = {}; opts.eps_abs = -1e-4f;
        EXPECT_EQ((solve<1, 4>(Quadratic1D{}, dom, opts).status), SolverStatus::InvalidInput);

        opts = {}; opts.eps_rel = -1e-4f;
        EXPECT_EQ((solve<1, 4>(Quadratic1D{}, dom, opts).status), SolverStatus::InvalidInput);

        opts = {}; opts.eps_rel = 1.1f;
        EXPECT_EQ((solve<1, 4>(Quadratic1D{}, dom, opts).status), SolverStatus::InvalidInput);

        opts = {}; opts.eps_x = -1e-5f;
        EXPECT_EQ((solve<1, 4>(Quadratic1D{}, dom, opts).status), SolverStatus::InvalidInput);
    }
}

// --- Analytic Baselines ---

TEST(PosceAnalytic, Quadratic1DInteriorMinimum) {
    SolverOptions opts;
    opts.eps_abs = 1e-4f;
    opts.eps_rel = 1e-4f;

    auto res = solve<1, 4>(Quadratic1D{}, { {-5.0f, 5.0f} }, opts);

    ASSERT_EQ(res.status, SolverStatus::Converged);
    ASSERT_EQ(res.x_best.size(), 1u);
    expect_certified_enclosure(res, 3.5f, opts.eps_abs, opts.eps_rel);
    EXPECT_NEAR(res.x_best[0], 1.25f, 2e-2f);
    EXPECT_GT(res.boxes_evaluated, 0u);
    EXPECT_GT(res.total_waves, 0u);
}

TEST(PosceAnalytic, Quadratic3DInteriorMinimum) {
    SolverOptions opts;
    opts.eps_abs = 1e-3f;
    opts.eps_rel = 1e-3f;

    std::vector<interval32> dom = { {-4.0f, 4.0f}, {-4.0f, 4.0f}, {-4.0f, 4.0f} };
    auto res = solve<3, 4>(Quadratic3D{}, dom, opts);

    ASSERT_EQ(res.status, SolverStatus::Converged);
    ASSERT_EQ(res.x_best.size(), 3u);
    expect_certified_enclosure(res, -1.5f, opts.eps_abs, opts.eps_rel);
    EXPECT_NEAR(res.x_best[0],  1.0f, 5e-2f);
    EXPECT_NEAR(res.x_best[1], -0.5f, 5e-2f);
    EXPECT_NEAR(res.x_best[2],  2.0f, 5e-2f);
}

TEST(PosceAnalytic, MonotonicBoundaryMinimum) {
    SolverOptions opts;
    std::vector<interval32> dom = { {1.0f, 4.0f}, {-2.0f, 5.0f} };
    auto res = solve<2, 4>(Linear2D{}, dom, opts);

    ASSERT_EQ(res.status, SolverStatus::Converged);
    ASSERT_EQ(res.x_best.size(), 2u);
    expect_certified_enclosure(res, -4.0f, opts.eps_abs, opts.eps_rel);
    EXPECT_NEAR(res.x_best[0],  1.0f, 1e-3f);
    EXPECT_NEAR(res.x_best[1], -2.0f, 1e-3f);
}

TEST(PosceAnalytic, DegeneratePointBoxAndConstantObjective) {
    // Point box: f(3) = (3 - 1.25)^2 + 3.5 = 6.5625
    {
        auto res = solve<1, 4>(Quadratic1D{}, { {3.0f, 3.0f} });
        ASSERT_EQ(res.status, SolverStatus::Converged);
        ASSERT_EQ(res.x_best.size(), 1u);
        EXPECT_LE(res.global_lb, 6.5625f);
        EXPECT_GE(res.f_best, 6.5625f);
        EXPECT_FLOAT_EQ(res.x_best[0], 3.0f);
    }
    // Constant objective
    {
        auto res = solve<2, 4>(Constant2D{}, { {-2.0f, 2.0f}, {-2.0f, 2.0f} });
        ASSERT_EQ(res.status, SolverStatus::Converged);
        EXPECT_LE(res.global_lb, 4.25f);
        EXPECT_GE(res.f_best, 4.25f);
    }
}

// --- Non-Convex Benchmarks ---

TEST(PosceBenchmarks, Rosenbrock2D) {
    SolverOptions opts;
    opts.eps_abs = 1e-3f;
    opts.eps_rel = 1e-3f;

    std::vector<interval32> dom = { {-2.0f, 2.0f}, {-2.0f, 2.0f} };
    auto res = solve<2, 4>(Rosenbrock2D{}, dom, opts);

    ASSERT_EQ(res.status, SolverStatus::Converged);
    ASSERT_EQ(res.x_best.size(), 2u);
    expect_certified_enclosure(res, 0.0f, opts.eps_abs, opts.eps_rel);
    EXPECT_NEAR(res.x_best[0], 1.0f, 5e-2f);
    EXPECT_NEAR(res.x_best[1], 1.0f, 1e-1f);
}

TEST(PosceBenchmarks, SixHumpCamel2D) {
    SolverOptions opts;
    opts.eps_abs = 1e-3f;
    opts.eps_rel = 1e-3f;

    const float f_true = -1.03162845f;
    std::vector<interval32> dom = { {-3.0f, 3.0f}, {-2.0f, 2.0f} };
    auto res = solve<2, 4>(SixHumpCamel2D{}, dom, opts);

    ASSERT_EQ(res.status, SolverStatus::Converged);
    ASSERT_EQ(res.x_best.size(), 2u);
    EXPECT_LE(res.global_lb, f_true + 1e-5f);
    EXPECT_GE(res.f_best, f_true - 1e-5f);
    EXPECT_LE(res.f_best - res.global_lb, std::max(opts.eps_abs, opts.eps_rel * std::fabs(res.f_best)) + 1e-5f);

    // Symmetric global minimizers at +/-(0.089842, -0.712656)
    EXPECT_NEAR(std::fabs(res.x_best[0]), 0.089842f, 5e-2f);
    EXPECT_NEAR(std::fabs(res.x_best[1]), 0.712656f, 5e-2f);
    EXPECT_LT(res.x_best[0] * res.x_best[1], 0.0f);
}

TEST(PosceBenchmarks, Rastrigin2D) {
    SolverOptions opts;
    opts.eps_abs = 1e-3f;
    opts.eps_rel = 1e-3f;

    std::vector<interval32> dom = { {-5.12f, 5.12f}, {-5.12f, 5.12f} };
    auto res = solve<2, 4>(Rastrigin2D{}, dom, opts);

    ASSERT_EQ(res.status, SolverStatus::Converged);
    ASSERT_EQ(res.x_best.size(), 2u);
    expect_certified_enclosure(res, 0.0f, opts.eps_abs, opts.eps_rel);
    EXPECT_NEAR(res.x_best[0], 0.0f, 2e-2f);
    EXPECT_NEAR(res.x_best[1], 0.0f, 2e-2f);
}

// --- Spill / Refill Stress Test ---

TEST(PosceSpillRefill, TinyWaveCapacityMatchesLargeCapacity) {
    const float f_true = -1.03162845f;
    std::vector<interval32> dom = { {-3.0f, 3.0f}, {-2.0f, 2.0f} };

    SolverOptions small_w;
    small_w.wave_capacity = 16u;
    small_w.block_size    = 16u;
    small_w.eps_abs       = 1e-3f;
    small_w.eps_rel       = 1e-3f;

    SolverOptions large_w;
    large_w.wave_capacity = 65536u;
    large_w.eps_abs       = 1e-3f;
    large_w.eps_rel       = 1e-3f;

    auto res_small = solve<2, 4>(SixHumpCamel2D{}, dom, small_w);
    auto res_large = solve<2, 4>(SixHumpCamel2D{}, dom, large_w);

    ASSERT_EQ(res_small.status, SolverStatus::Converged);
    ASSERT_EQ(res_large.status, SolverStatus::Converged);
    EXPECT_LE(res_small.global_lb, f_true + 1e-5f);
    EXPECT_GE(res_small.f_best, f_true - 1e-5f);
    EXPECT_NEAR(res_small.f_best, res_large.f_best, 2e-3f);
}

// --- Special Exit Paths ---

TEST(PosceExitPaths, MaxWavesPreservesValidEnclosure) {
    SolverOptions opts;
    opts.max_waves = 1u;
    opts.eps_abs   = 1e-6f;
    opts.eps_rel   = 1e-6f;

    std::vector<interval32> dom = { {-2.0f, 2.0f}, {-2.0f, 2.0f} };
    auto res = solve<2, 4>(Rosenbrock2D{}, dom, opts);

    EXPECT_EQ(res.status, SolverStatus::MaxWaves);
    EXPECT_EQ(res.total_waves, 1u);
    EXPECT_LE(res.global_lb, 0.0f);
    EXPECT_GE(res.f_best, 0.0f);
}

TEST(PosceExitPaths, EmptyDomainWhenObjectiveUndefinedEverywhere) {
    auto res = solve<1, 4>(Sqrt1D{}, { {-2.0f, -1.0f} });
    EXPECT_EQ(res.status, SolverStatus::EmptyDomain);
}

TEST(PosceExitPaths, FindAllDrivesToEpsX) {
    const float f_true = -1.03162845f;
    std::vector<interval32> dom = { {-3.0f, 3.0f}, {-2.0f, 2.0f} };

    SolverOptions single_opts;
    single_opts.eps_abs  = 1e-2f;
    single_opts.eps_rel  = 1e-2f;
    single_opts.eps_x    = 1e-2f;
    single_opts.find_all = false;

    SolverOptions all_opts = single_opts;
    all_opts.find_all      = true;

    auto res_single = solve<2, 4>(SixHumpCamel2D{}, dom, single_opts);
    auto res_all    = solve<2, 4>(SixHumpCamel2D{}, dom, all_opts);

    ASSERT_EQ(res_single.status, SolverStatus::Converged);
    ASSERT_EQ(res_all.status, SolverStatus::Converged);
    EXPECT_LE(res_all.global_lb, f_true + 1e-5f);
    EXPECT_GE(res_all.f_best, f_true - 1e-5f);
    EXPECT_GE(res_all.boxes_evaluated, res_single.boxes_evaluated);
}

TEST(PosceChunking, FiveDimChunkedMatchesUnchunkedAndRejectsOverMaxDim) {
    std::vector<interval32> dom = {
        {-2.0f, 2.0f}, {-2.0f, 2.0f}, {-2.0f, 2.0f}, {-2.0f, 2.0f}, {-2.0f, 2.0f}
    };

    // dim = 5 > MaxDim = 4 must be rejected
    {
        auto res = solve<2, 4>(CoupledQuadratic5D{}, dom);
        EXPECT_EQ(res.status, SolverStatus::InvalidInput);
    }

    SolverOptions opts;
    opts.eps_abs = 1e-2f;
    opts.eps_rel = 1e-2f;

    // Chunked (K = 2 -> 2 + 2 + 1) vs unchunked (K = 5)
    auto res_chunked   = solve<2, 8>(CoupledQuadratic5D{}, dom, opts);
    auto res_unchunked = solve<5, 8>(CoupledQuadratic5D{}, dom, opts);

    ASSERT_EQ(res_chunked.status, SolverStatus::Converged);
    ASSERT_EQ(res_unchunked.status, SolverStatus::Converged);
    ASSERT_EQ(res_chunked.x_best.size(), 5u);

    expect_certified_enclosure(res_chunked,   -2.0f, opts.eps_abs, opts.eps_rel);
    expect_certified_enclosure(res_unchunked, -2.0f, opts.eps_abs, opts.eps_rel);

    const float expected[5] = { 1.0f, -0.5f, 0.25f, -1.0f, 0.75f };
    for (int d = 0; d < 5; ++d) {
        EXPECT_NEAR(res_chunked.x_best[d], expected[d], 1.5e-1f);
    }
}
