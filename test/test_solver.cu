#include <gtest/gtest.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>
#include <tuple>

#include <posce/internal/box_eval.hpp>
#include <posce/internal/refiner.hpp>
#include <posce/internal/solver.hpp>

using namespace posce;
using namespace posce::internal;

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err__ = (call);                                             \
        ASSERT_EQ(err__, cudaSuccess) << cudaGetErrorString(err__);             \
    } while (0)

namespace {

// ============================================================================
// Test Objectives
// ============================================================================

struct ZeroObj
{
    template <typename Vec>
    __device__ auto operator()(const Vec& x) const
    {
        return x[0] * 0.0f;
    }
};

struct Anisotropic3DObj
{
    template <typename Vec>
    __device__ auto operator()(const Vec& x) const
    {
        return sqr(x[0]) + 100.0f * sqr(x[1]) + sqr(x[2]);
    }
};

struct Monotonic2DObj
{
    template <typename Vec>
    __device__ auto operator()(const Vec& x) const
    {
        return sqr(x[0] - 0.5f) + x[1];
    }
};

struct Linear2DObj
{
    template <typename Vec>
    __device__ auto operator()(const Vec& x) const
    {
        return x[0] + x[1];
    }
};

struct Shifted1DObj
{
    float center;
    float offset;

    template <typename Vec>
    __device__ auto operator()(const Vec& x) const
    {
        return sqr(x[0] - center) + offset;
    }
};

struct Quadratic2DObj
{
    template <typename Vec>
    __device__ auto operator()(const Vec& x) const
    {
        return sqr(x[0] - 0.3f) + sqr(x[1] + 0.7f);
    }
};

// ============================================================================
// Device Test Helpers
// ============================================================================

__global__ void encode_decode_kernel(const float* in,
                                     uint32_t* encoded,
                                     float* decoded,
                                     int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        uint32_t u = float_to_uint32(in[i]);
        encoded[i] = u;
        decoded[i] = uint32_to_float(u);
    }
}

struct DeviceQueueHandle
{
    int         dim      = 0;
    uint32_t    capacity = 0;
    interval32* coords   = nullptr;
    float*      parent_lb = nullptr;
    uint32_t*   count    = nullptr;

    void allocate(int d, uint32_t cap)
    {
        dim      = d;
        capacity = cap;
        CUDA_CHECK(cudaMalloc(&coords, sizeof(interval32) * static_cast<size_t>(dim) * capacity));
        CUDA_CHECK(cudaMalloc(&parent_lb, sizeof(float) * capacity));
        CUDA_CHECK(cudaMalloc(&count, sizeof(uint32_t)));
        reset_count();
    }

    ~DeviceQueueHandle()
    {
        if (coords)    cudaFree(coords);
        if (parent_lb) cudaFree(parent_lb);
        if (count)     cudaFree(count);
    }

    BoxArray view() const
    {
        return BoxArray{ dim, capacity, coords, parent_lb, count };
    }

    void reset_count(uint32_t val = 0u) const
    {
        CUDA_CHECK(cudaMemcpy(count, &val, sizeof(uint32_t), cudaMemcpyHostToDevice));
    }

    uint32_t get_count() const
    {
        uint32_t c = 0u;
        EXPECT_EQ(cudaMemcpy(&c, count, sizeof(uint32_t), cudaMemcpyDeviceToHost), cudaSuccess);
        return c;
    }

    void upload_box(uint32_t idx, const std::vector<interval32>& box, float lb) const
    {
        ASSERT_EQ(static_cast<int>(box.size()), dim);
        for (int d = 0; d < dim; ++d)
        {
            CUDA_CHECK(cudaMemcpy(coords + static_cast<size_t>(d) * capacity + idx,
                                  &box[d], sizeof(interval32), cudaMemcpyHostToDevice));
        }
        CUDA_CHECK(cudaMemcpy(parent_lb + idx, &lb, sizeof(float), cudaMemcpyHostToDevice));
    }

    std::vector<interval32> download_box(uint32_t idx) const
    {
        std::vector<interval32> box(dim);
        for (int d = 0; d < dim; ++d)
        {
            EXPECT_EQ(cudaMemcpy(&box[d],
                                 coords + static_cast<size_t>(d) * capacity + idx,
                                 sizeof(interval32), cudaMemcpyDeviceToHost),
                      cudaSuccess);
        }
        return box;
    }

    float download_lb(uint32_t idx) const
    {
        float lb = 0.0f;
        EXPECT_EQ(cudaMemcpy(&lb, parent_lb + idx, sizeof(float), cudaMemcpyDeviceToHost),
                  cudaSuccess);
        return lb;
    }
};

struct SolverScalars
{
    unsigned long long* d_best_packed    = nullptr;
    uint32_t*           d_min_lb_ordered = nullptr;
    uint32_t*           d_leaf_min_lb    = nullptr;
    interval32*         d_domain         = nullptr;

    void allocate(const std::vector<interval32>& domain)
    {
        CUDA_CHECK(cudaMalloc(&d_best_packed, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMalloc(&d_min_lb_ordered, sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_leaf_min_lb, sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_domain, sizeof(interval32) * domain.size()));
        CUDA_CHECK(cudaMemcpy(d_domain, domain.data(),
                              sizeof(interval32) * domain.size(), cudaMemcpyHostToDevice));
        reset_all();
    }

    ~SolverScalars()
    {
        if (d_best_packed)    cudaFree(d_best_packed);
        if (d_min_lb_ordered) cudaFree(d_min_lb_ordered);
        if (d_leaf_min_lb)    cudaFree(d_leaf_min_lb);
        if (d_domain)         cudaFree(d_domain);
    }

    void reset_all(float init_best = INFINITY) const
    {
        unsigned long long packed = pack_uint64(float_to_uint32(init_best), 0xFFFFFFFFu);
        uint32_t inf_u32 = float_to_uint32(INFINITY);
        CUDA_CHECK(cudaMemcpy(d_best_packed, &packed, sizeof(packed), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_min_lb_ordered, &inf_u32, sizeof(inf_u32), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_leaf_min_lb, &inf_u32, sizeof(inf_u32), cudaMemcpyHostToDevice));
    }

    void reset_wave_min_lb() const
    {
        uint32_t inf_u32 = float_to_uint32(INFINITY);
        CUDA_CHECK(cudaMemcpy(d_min_lb_ordered, &inf_u32, sizeof(inf_u32), cudaMemcpyHostToDevice));
    }

    void read_best(float& f_best, uint32_t& box_id) const
    {
        unsigned long long packed = 0ull;
        EXPECT_EQ(cudaMemcpy(&packed, d_best_packed, sizeof(packed), cudaMemcpyDeviceToHost),
                  cudaSuccess);
        uint32_t best_u32 = 0u;
        unpack_uint64(packed, best_u32, box_id);
        f_best = uint32_to_float(best_u32);
    }

    float read_wave_min_lb() const
    {
        uint32_t u = 0u;
        EXPECT_EQ(cudaMemcpy(&u, d_min_lb_ordered, sizeof(u), cudaMemcpyDeviceToHost), cudaSuccess);
        return uint32_to_float(u);
    }

    float read_leaf_min_lb() const
    {
        uint32_t u = 0u;
        EXPECT_EQ(cudaMemcpy(&u, d_leaf_min_lb, sizeof(u), cudaMemcpyDeviceToHost), cudaSuccess);
        return uint32_to_float(u);
    }
};

} // namespace

// ============================================================================
// 1. Float Ordered Encoding & 64-bit Packing (Host + Device)
// ============================================================================

TEST(SolverTest, FloatOrderedEncoding)
{
    const float denorm = std::numeric_limits<float>::denorm_min();
    const std::vector<float> vals = {
        -INFINITY, -FLT_MAX, -100.5f, -1.0f, -FLT_MIN, -denorm,
        -0.0f, +0.0f,
        +denorm, +FLT_MIN, 1.0f, 100.5f, FLT_MAX, INFINITY
    };

    const int n = static_cast<int>(vals.size());
    std::vector<uint32_t> h_enc(n);

    for (int i = 0; i < n; ++i)
    {
        h_enc[i] = float_to_uint32(vals[i]);
        float dec = uint32_to_float(h_enc[i]);
        EXPECT_EQ(std::memcmp(&vals[i], &dec, sizeof(float)), 0) << "Host round-trip failed at i=" << i;
        if (i > 0)
        {
            EXPECT_LT(h_enc[i - 1], h_enc[i]) << "Host monotonicity failed between " << i - 1 << " and " << i;
        }
    }

    // Verify device matches host bit-for-bit
    float*    d_in  = nullptr;
    uint32_t* d_enc = nullptr;
    float*    d_dec = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, sizeof(float) * n));
    CUDA_CHECK(cudaMalloc(&d_enc, sizeof(uint32_t) * n));
    CUDA_CHECK(cudaMalloc(&d_dec, sizeof(float) * n));
    CUDA_CHECK(cudaMemcpy(d_in, vals.data(), sizeof(float) * n, cudaMemcpyHostToDevice));

    encode_decode_kernel<<<1, 32>>>(d_in, d_enc, d_dec, n);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint32_t> g_enc(n);
    std::vector<float>    g_dec(n);
    CUDA_CHECK(cudaMemcpy(g_enc.data(), d_enc, sizeof(uint32_t) * n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(g_dec.data(), d_dec, sizeof(float) * n, cudaMemcpyDeviceToHost));

    for (int i = 0; i < n; ++i)
    {
        EXPECT_EQ(g_enc[i], h_enc[i]) << "Device/host encode mismatch at i=" << i;
        EXPECT_EQ(std::memcmp(&vals[i], &g_dec[i], sizeof(float)), 0) << "Device decode mismatch at i=" << i;
    }

    cudaFree(d_in);
    cudaFree(d_enc);
    cudaFree(d_dec);

    // 64-bit pack/unpack and lexicographical ordering
    unsigned long long p_low_f_high_id  = pack_uint64(float_to_uint32(-2.0f), 999u);
    unsigned long long p_high_f_low_id  = pack_uint64(float_to_uint32(-1.0f), 0u);
    unsigned long long p_tie_low_id     = pack_uint64(float_to_uint32(3.5f), 4u);
    unsigned long long p_tie_high_id    = pack_uint64(float_to_uint32(3.5f), 5u);

    EXPECT_LT(p_low_f_high_id, p_high_f_low_id);
    EXPECT_LT(p_tie_low_id, p_tie_high_id);

    uint32_t a = 0u, b = 0u;
    unpack_uint64(p_low_f_high_id, a, b);
    EXPECT_EQ(uint32_to_float(a), -2.0f);
    EXPECT_EQ(b, 999u);
}

// ============================================================================
// 2. Pre-Evaluation Stale Cutoff
// ============================================================================

TEST(SolverTest, PreEvalStaleCutoff)
{
    const std::vector<interval32> domain = { { -1.0f, 1.0f } };
    DeviceQueueHandle q_in, q_out;
    q_in.allocate(1, 8);
    q_out.allocate(1, 8);

    // Box 0 is stale (parent_lb = 9.95 > 10.0 - 0.1); Box 1 is active (8.5 <= 9.0)
    q_in.upload_box(0, { { -1.0f, 1.0f } }, 9.95f);
    q_in.upload_box(1, { { -1.0f, 1.0f } }, 8.5f);
    q_in.reset_count(2);

    SolverScalars scalars;
    scalars.allocate(domain);
    scalars.reset_all(10.0f);

    wavefront_step_kernel<1, 4><<<1, 32>>>(
        Shifted1DObj{ 0.5f, 0.0f }, std::tuple<>{}, q_in.view(), q_out.view(),
        scalars.d_domain, scalars.d_best_packed, nullptr, nullptr,
        scalars.d_min_lb_ordered, scalars.d_leaf_min_lb,
        0.1f, 1e-4f);

    CUDA_CHECK(cudaDeviceSynchronize());

    EXPECT_EQ(q_out.get_count(), 0u);

    float    f_best = 0.0f;
    uint32_t best_id = 0u;
    scalars.read_best(f_best, best_id);
    EXPECT_EQ(f_best, 0.0f);
    EXPECT_EQ(best_id, 1u); // Proves Box 0 bypassed evaluation
}

// ============================================================================
// 3. SoA Split Layout & Smear Axis Selection
// ============================================================================

TEST(SolverTest, SoASplitAndSmear)
{
    const std::vector<interval32> domain = { { -2.0f, 2.0f }, { -2.0f, 2.0f }, { -2.0f, 2.0f } };
    DeviceQueueHandle q_in, q_out;
    q_in.allocate(3, 16);  // capacity > 2 to exercise SoA stride
    q_out.allocate(3, 16);
    q_in.upload_box(0, domain, -INFINITY);
    q_in.reset_count(1);

    SolverScalars scalars;
    scalars.allocate(domain);

    wavefront_step_kernel<3, 8><<<1, 32>>>(
        Anisotropic3DObj{}, std::tuple<>{}, q_in.view(), q_out.view(),
        scalars.d_domain, scalars.d_best_packed, nullptr, nullptr,
        scalars.d_min_lb_ordered, scalars.d_leaf_min_lb,
        0.0f, 1e-4f);
    CUDA_CHECK(cudaDeviceSynchronize());

    ASSERT_EQ(q_out.get_count(), 2u);

    auto left  = q_out.download_box(0);
    auto right = q_out.download_box(1);

    // Axis 1 has 100x larger gradient magnitude, so smear must bisect axis 1
    EXPECT_EQ(left[0].lb, -2.0f);  EXPECT_EQ(left[0].ub, 2.0f);
    EXPECT_EQ(right[0].lb, -2.0f); EXPECT_EQ(right[0].ub, 2.0f);

    EXPECT_EQ(left[1].lb, -2.0f);  EXPECT_EQ(left[1].ub, 0.0f);
    EXPECT_EQ(right[1].lb, 0.0f);  EXPECT_EQ(right[1].ub, 2.0f);

    EXPECT_EQ(left[2].lb, -2.0f);  EXPECT_EQ(left[2].ub, 2.0f);
    EXPECT_EQ(right[2].lb, -2.0f); EXPECT_EQ(right[2].ub, 2.0f);

    float lb0 = q_out.download_lb(0);
    float lb1 = q_out.download_lb(1);
    EXPECT_EQ(lb0, lb1);
    EXPECT_EQ(scalars.read_wave_min_lb(), lb0);
    EXPECT_TRUE(std::isinf(scalars.read_leaf_min_lb()) && scalars.read_leaf_min_lb() > 0.0f);

    float    f_best = 0.0f;
    uint32_t best_id = 0u;
    scalars.read_best(f_best, best_id);
    EXPECT_EQ(f_best, 0.0f);
    EXPECT_EQ(best_id, 0u);
}

// ============================================================================
// 4. Incumbent Tracking & Monotonicity-Collapsed Writeback to q_in
// ============================================================================

TEST(SolverTest, IncumbentAndCollapsedWriteback)
{
    const std::vector<interval32> domain = { { 0.0f, 1.0f }, { 0.0f, 4.0f } };
    const uint32_t num_boxes = 64u;

    DeviceQueueHandle q_in, q_out;
    q_in.allocate(2, 128);
    q_out.allocate(2, 128);

    for (uint32_t i = 0; i < num_boxes; ++i)
    {
        float x0_lo = static_cast<float>(i) / static_cast<float>(num_boxes);
        float x0_hi = static_cast<float>(i + 1u) / static_cast<float>(num_boxes);
        q_in.upload_box(i, { { x0_lo, x0_hi }, { 0.0f, 4.0f } }, -INFINITY);
    }
    q_in.reset_count(num_boxes);

    SolverScalars scalars;
    scalars.allocate(domain);

    wavefront_step_kernel<2, 8><<<1, 64>>>(
        Monotonic2DObj{}, std::tuple<>{}, q_in.view(), q_out.view(),
        scalars.d_domain, scalars.d_best_packed, nullptr, nullptr,
        scalars.d_min_lb_ordered, scalars.d_leaf_min_lb,
        1e-5f, 1e-5f);
    CUDA_CHECK(cudaDeviceSynchronize());

    float    f_best = 0.0f;
    uint32_t best_id = 0xFFFFFFFFu;
    scalars.read_best(f_best, best_id);

    ASSERT_LT(best_id, num_boxes);
    // Uncollapsed midpoint has x1 = 2.0 -> f >= 2.0; collapsed x1 = 0.0 -> f ~ 0
    EXPECT_LT(f_best, 1e-3f);

    auto winning_box = q_in.download_box(best_id);
    EXPECT_EQ(winning_box[1].lb, 0.0f);
    EXPECT_EQ(winning_box[1].ub, 0.0f);
    float x0_mid = 0.5f * winning_box[0].lb + 0.5f * winning_box[0].ub;
    EXPECT_NEAR(x0_mid, 0.5f, 1.0f / static_cast<float>(num_boxes));
}

// ============================================================================
// 5. Leaf Retirement Paths (eps_x, Full Collapse, 1-ULP Stagnation)
// ============================================================================

TEST(SolverTest, LeafRetirement)
{
    // (a) Box width <= eps_x
    {
        const std::vector<interval32> domain = { { -1.0f, 1.0f } };
        DeviceQueueHandle q_in, q_out;
        q_in.allocate(1, 8);
        q_out.allocate(1, 8);
        q_in.upload_box(0, { { -0.01f, 0.01f } }, -INFINITY);
        q_in.reset_count(1);

        SolverScalars scalars;
        scalars.allocate(domain);

        wavefront_step_kernel<1, 4><<<1, 32>>>(
        Shifted1DObj{ 0.0f, 0.0f }, std::tuple<>{}, q_in.view(), q_out.view(),
        scalars.d_domain, scalars.d_best_packed, nullptr, nullptr,
        scalars.d_min_lb_ordered, scalars.d_leaf_min_lb,
        0.0f, 0.05f);
        CUDA_CHECK(cudaDeviceSynchronize());

        EXPECT_EQ(q_out.get_count(), 0u);
        EXPECT_TRUE(std::isinf(scalars.read_wave_min_lb()) && scalars.read_wave_min_lb() > 0.0f);
        EXPECT_TRUE(std::isfinite(scalars.read_leaf_min_lb()));
    }

    // (b) All axes collapsed to points by monotonicity (split_dim == -1)
    {
        const std::vector<interval32> domain = { { 0.0f, 2.0f }, { 0.0f, 2.0f } };
        DeviceQueueHandle q_in, q_out;
        q_in.allocate(2, 8);
        q_out.allocate(2, 8);
        q_in.upload_box(0, domain, -INFINITY);
        q_in.reset_count(1);

        SolverScalars scalars;
        scalars.allocate(domain);

        wavefront_step_kernel<2, 4><<<1, 32>>>(
        Linear2DObj{}, std::tuple<>{}, q_in.view(), q_out.view(),
        scalars.d_domain, scalars.d_best_packed, nullptr, nullptr,
        scalars.d_min_lb_ordered, scalars.d_leaf_min_lb,
        0.0f, 1e-6f);
        CUDA_CHECK(cudaDeviceSynchronize());

        EXPECT_EQ(q_out.get_count(), 0u);
        EXPECT_TRUE(std::isinf(scalars.read_wave_min_lb()) && scalars.read_wave_min_lb() > 0.0f);
        EXPECT_EQ(scalars.read_leaf_min_lb(), 0.0f);
    }

    // (c) 1-ULP stagnation where midpoint rounds to an endpoint
    {
        const std::vector<interval32> domain = { { 0.0f, 2.0f } };
        const float hi = std::nextafter(1.0f, 2.0f);
        DeviceQueueHandle q_in, q_out;
        q_in.allocate(1, 8);
        q_out.allocate(1, 8);
        q_in.upload_box(0, { { 1.0f, hi } }, -INFINITY);
        q_in.reset_count(1);

        SolverScalars scalars;
        scalars.allocate(domain);

        wavefront_step_kernel<1, 4><<<1, 32>>>(
        Shifted1DObj{ 1.0f, 0.0f }, std::tuple<>{}, q_in.view(), q_out.view(),
        scalars.d_domain, scalars.d_best_packed, nullptr, nullptr,
        scalars.d_min_lb_ordered, scalars.d_leaf_min_lb,
        0.0f, 0.0f);
        CUDA_CHECK(cudaDeviceSynchronize());

        EXPECT_EQ(q_out.get_count(), 0u);
        EXPECT_TRUE(std::isinf(scalars.read_wave_min_lb()) && scalars.read_wave_min_lb() > 0.0f);
        EXPECT_TRUE(std::isfinite(scalars.read_leaf_min_lb()));
    }
}

// ============================================================================
// 6. Post-Evaluation Cutoff & Multi-Wave Ping-Pong Convergence
// ============================================================================

TEST(SolverTest, PostEvalCutoffAndMultiWave)
{
    // Part A: Post-eval cutoff prunes box without updating wave or leaf lower bounds
    {
        const std::vector<interval32> domain = { { 0.0f, 2.0f } };
        DeviceQueueHandle q_in, q_out;
        q_in.allocate(1, 8);
        q_out.allocate(1, 8);
        q_in.upload_box(0, domain, -INFINITY);
        q_in.reset_count(1);

        SolverScalars scalars;
        scalars.allocate(domain);
        scalars.reset_all(5.0f);

        // f(x) = x^2 + 10 >= 10 > 5.0 - 0.1
        wavefront_step_kernel<1, 4><<<1, 32>>>(
        Shifted1DObj{ 0.0f, 10.0f }, std::tuple<>{}, q_in.view(), q_out.view(),
        scalars.d_domain, scalars.d_best_packed, nullptr, nullptr,
        scalars.d_min_lb_ordered, scalars.d_leaf_min_lb,
        0.1f, 1e-4f);
        CUDA_CHECK(cudaDeviceSynchronize());

        EXPECT_EQ(q_out.get_count(), 0u);
        EXPECT_TRUE(std::isinf(scalars.read_wave_min_lb()) && scalars.read_wave_min_lb() > 0.0f);
        EXPECT_TRUE(std::isinf(scalars.read_leaf_min_lb()) && scalars.read_leaf_min_lb() > 0.0f);
    }

    // Part B: 8-wave ping-pong loop on 2D quadratic (x0 - 0.3)^2 + (x1 + 0.7)^2
    {
        const std::vector<interval32> domain = { { -2.0f, 2.0f }, { -2.0f, 2.0f } };
        const uint32_t capacity = 1024u;

        DeviceQueueHandle q0, q1;
        q0.allocate(2, capacity);
        q1.allocate(2, capacity);
        q0.upload_box(0, domain, -INFINITY);

        SolverScalars scalars;
        scalars.allocate(domain);

        DeviceQueueHandle* cur  = &q0;
        DeviceQueueHandle* next = &q1;
        uint32_t num_in = 1u;
        float prev_best = INFINITY;

        for (int wave = 0; wave < 8 && num_in > 0u; ++wave)
        {
            cur->reset_count(num_in);
            next->reset_count();
            scalars.reset_wave_min_lb();

            uint32_t blocks = (num_in + 63u) / 64u;
            wavefront_step_kernel<2, 8><<<blocks, 64>>>(
                Quadratic2DObj{}, std::tuple<>{}, cur->view(), next->view(),
                scalars.d_domain, scalars.d_best_packed, nullptr, nullptr,
                scalars.d_min_lb_ordered, scalars.d_leaf_min_lb,
                1e-3f, 1e-4f);
            CUDA_CHECK(cudaDeviceSynchronize());

            float    f_best = 0.0f;
            uint32_t best_id = 0u;
            scalars.read_best(f_best, best_id);
            float wave_lb = scalars.read_wave_min_lb();
            float leaf_lb = scalars.read_leaf_min_lb();
            float global_lb = std::min(wave_lb, leaf_lb);

            EXPECT_LE(f_best, prev_best) << "f_best regressed at wave " << wave;
            if (std::isfinite(global_lb))
            {
                EXPECT_LE(global_lb, f_best) << "Global lower bound exceeded f_best at wave " << wave;
            }

            prev_best = f_best;
            num_in = next->get_count();
            std::swap(cur, next);
        }

        EXPECT_LT(prev_best, 0.05f);
        EXPECT_LT(num_in, 256u); // Confirms pruning kept box count well below 2^8
    }
}
