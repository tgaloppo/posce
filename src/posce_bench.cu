#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <unistd.h>
#include <cuda_runtime.h>
#include <posce/posce.hpp>

using namespace posce;

template <int D>
struct Rosenbrock
{
    template <typename Vec>
    __host__ __device__ auto operator()(const Vec& x) const
    {
        auto sum = 100.0f * sqr(x[1] - sqr(x[0])) + sqr(1.0f - x[0]);
        for (int i = 1; i < D - 1; ++i)
        {
            sum = sum + 100.0f * sqr(x[i + 1] - sqr(x[i])) + sqr(1.0f - x[i]);
        }
        return sum;
    }
};

struct Shubert4D
{
    template <typename T>
    __host__ __device__ static T factor(const T& xi)
    {
        return cos(2.0f * xi + 1.0f)
             + 2.0f * cos(3.0f * xi + 2.0f)
             + 3.0f * cos(4.0f * xi + 3.0f)
             + 4.0f * cos(5.0f * xi + 4.0f)
             + 5.0f * cos(6.0f * xi + 5.0f);
    }

    template <typename Vec>
    __host__ __device__ auto operator()(const Vec& x) const
    {
        return factor(x[0]) * factor(x[1]) * factor(x[2]) * factor(x[3]);
    }
};

struct Shubert5D
{
    template <typename T>
    __host__ __device__ static T factor(const T& xi)
    {
        return cos(2.0f * xi + 1.0f)
             + 2.0f * cos(3.0f * xi + 2.0f)
             + 3.0f * cos(4.0f * xi + 3.0f)
             + 4.0f * cos(5.0f * xi + 4.0f)
             + 5.0f * cos(6.0f * xi + 5.0f);
    }

    template <typename Vec>
    __host__ __device__ auto operator()(const Vec& x) const
    {
        return factor(x[0]) * factor(x[1]) * factor(x[2]) * factor(x[3]) * factor(x[4]);
    }
};

struct Shubert6D
{
    template <typename T>
    __host__ __device__ static T factor(const T& xi)
    {
        return cos(2.0f * xi + 1.0f)
             + 2.0f * cos(3.0f * xi + 2.0f)
             + 3.0f * cos(4.0f * xi + 3.0f)
             + 4.0f * cos(5.0f * xi + 4.0f)
             + 5.0f * cos(6.0f * xi + 5.0f);
    }

    template <typename Vec>
    __host__ __device__ auto operator()(const Vec& x) const
    {
        return factor(x[0]) * factor(x[1]) * factor(x[2])
             * factor(x[3]) * factor(x[4]) * factor(x[5]);
    }
};

struct Ackley6D
{
    template <typename Vec>
    __host__ __device__ auto operator()(const Vec& x) const
    {
        constexpr float two_pi = 6.283185307179586f;
        constexpr float offset = 22.718281828459045f; // 20 + e

        auto sum_sq  = sqr(x[0]);
        auto sum_cos = cos(two_pi * x[0]);
        for (int i = 1; i < 6; ++i)
        {
            sum_sq  = sum_sq  + sqr(x[i]);
            sum_cos = sum_cos + cos(two_pi * x[i]);
        }

        return -20.0f * exp(-0.2f * sqrt(sum_sq / 6.0f))
               - exp(sum_cos / 6.0f)
               + offset;
    }
};

struct Griewank8D
{
    template <typename Vec>
    __host__ __device__ auto operator()(const Vec& x) const
    {
        static constexpr float inv_sqrt[8] = {
            1.0f,
            0.7071067811865475f,
            0.5773502691896258f,
            0.5f,
            0.4472135954999579f,
            0.4082482904638630f,
            0.3779644730092272f,
            0.3535533905932738f
        };

        auto sum_sq = sqr(x[0]);
        auto prod   = cos(x[0]);
        for (int i = 1; i < 8; ++i)
        {
            sum_sq = sum_sq + sqr(x[i]);
            prod   = prod * cos(x[i] * inv_sqrt[i]);
        }
        return 1.0f + sum_sq / 4000.0f - prod;
    }
};

struct G09Obj
{
    template <typename Vec>
    __host__ __device__ auto operator()(const Vec& x) const
    {
        return sqr(x[0] - 10.0f)
             + 5.0f * sqr(x[1] - 12.0f)
             + pow(x[2], 4)
             + 3.0f * sqr(x[3] - 11.0f)
             + 10.0f * pow(x[4], 6)
             + 7.0f * sqr(x[5])
             + pow(x[6], 4)
             - 4.0f * x[5] * x[6]
             - 10.0f * x[5]
             - 8.0f * x[6];
    }
};

struct G09C1 { template <typename Vec> __device__ auto operator()(const Vec& x) const { return 2.0f*sqr(x[0]) + 3.0f*pow(x[1], 4) + x[2] + 4.0f*sqr(x[3]) + 5.0f*x[4] - 127.0f; } };
struct G09C2 { template <typename Vec> __device__ auto operator()(const Vec& x) const { return 7.0f*x[0] + 3.0f*x[1] + 10.0f*sqr(x[2]) + x[3] - x[4] - 282.0f; } };
struct G09C3 { template <typename Vec> __device__ auto operator()(const Vec& x) const { return 23.0f*x[0] + sqr(x[1]) + 6.0f*sqr(x[5]) - 8.0f*x[6] - 196.0f; } };
struct G09C4 { template <typename Vec> __device__ auto operator()(const Vec& x) const { return 4.0f*sqr(x[0]) + sqr(x[1]) - 3.0f*x[0]*x[1] + 2.0f*sqr(x[2]) + 5.0f*x[5] - 11.0f*x[6]; } };

struct G07Obj
{
    template <typename Vec>
    __device__ __host__ auto operator()(const Vec& x) const
    {
        auto d2 = x[2] - 10.0f;
        auto d3 = x[3] - 5.0f;
        auto d4 = x[4] - 3.0f;
        auto d5 = x[5] - 1.0f;
        auto d7 = x[7] - 11.0f;
        auto d8 = x[8] - 10.0f;
        auto d9 = x[9] - 7.0f;
        return sqr(x[0]) + sqr(x[1]) + x[0] * x[1] - 14.0f * x[0] - 16.0f * x[1]
             + sqr(d2) + 4.0f * sqr(d3) + sqr(d4) + 2.0f * sqr(d5)
             + 5.0f * sqr(x[6]) + 7.0f * sqr(d7) + 2.0f * sqr(d8) + sqr(d9) + 45.0f;
    }
};

struct G07C1 { template <typename Vec> __device__ __host__ auto operator()(const Vec& x) const { return -105.0f + 4.0f * x[0] + 5.0f * x[1] - 3.0f * x[6] + 9.0f * x[7]; } };
struct G07C2 { template <typename Vec> __device__ __host__ auto operator()(const Vec& x) const { return 10.0f * x[0] - 8.0f * x[1] - 17.0f * x[6] + 2.0f * x[7]; } };
struct G07C3 { template <typename Vec> __device__ __host__ auto operator()(const Vec& x) const { return -8.0f * x[0] + 2.0f * x[1] + 5.0f * x[8] - 2.0f * x[9] - 12.0f; } };

struct G07C4
{
    template <typename Vec>
    __device__ __host__ auto operator()(const Vec& x) const
    {
        auto d0 = x[0] - 2.0f;
        auto d1 = x[1] - 3.0f;
        return 3.0f * sqr(d0) + 4.0f * sqr(d1) + 2.0f * sqr(x[2]) - 7.0f * x[3] - 120.0f;
    }
};

struct G07C5
{
    template <typename Vec>
    __device__ __host__ auto operator()(const Vec& x) const
    {
        auto d2 = x[2] - 6.0f;
        return 5.0f * sqr(x[0]) + 8.0f * x[1] + sqr(d2) - 2.0f * x[3] - 40.0f;
    }
};

struct G07C6
{
    template <typename Vec>
    __device__ __host__ auto operator()(const Vec& x) const
    {
        auto d1 = x[1] - 2.0f;
        return sqr(x[0]) + 2.0f * sqr(d1) - 2.0f * x[0] * x[1] + 14.0f * x[4] - 6.0f * x[5];
    }
};

struct G07C7
{
    template <typename Vec>
    __device__ __host__ auto operator()(const Vec& x) const
    {
        auto d0 = x[0] - 8.0f;
        auto d1 = x[1] - 4.0f;
        return 0.5f * sqr(d0) + 2.0f * sqr(d1) + 3.0f * sqr(x[4]) - x[5] - 30.0f;
    }
};

struct G07C8
{
    template <typename Vec>
    __device__ __host__ auto operator()(const Vec& x) const
    {
        auto d8 = x[8] - 8.0f;
        return -3.0f * x[0] + 6.0f * x[1] + 12.0f * sqr(d8) - 7.0f * x[9];
    }
};

struct G10Obj
{
    template <typename Vec>
    __device__ __host__ auto operator()(const Vec& x) const
    {
        return x[0] + x[1] + x[2];
    }
};

struct G10C1 { template <typename Vec> __device__ __host__ auto operator()(const Vec& x) const { return -1.0f + 0.0025f * (x[3] + x[5]); } };
struct G10C2 { template <typename Vec> __device__ __host__ auto operator()(const Vec& x) const { return -1.0f + 0.0025f * (x[4] + x[6] - x[3]); } };
struct G10C3 { template <typename Vec> __device__ __host__ auto operator()(const Vec& x) const { return -1.0f + 0.01f * (x[7] - x[4]); } };
struct G10C4 { template <typename Vec> __device__ __host__ auto operator()(const Vec& x) const { return x[0] * (100.0f - x[5]) + 833.33252f * x[3] - 83333.333f; } };
struct G10C5 { template <typename Vec> __device__ __host__ auto operator()(const Vec& x) const { return x[1] * (x[3] - x[6]) + 1250.0f * (x[4] - x[3]); } };
struct G10C6 { template <typename Vec> __device__ __host__ auto operator()(const Vec& x) const { return x[2] * (x[4] - x[7]) - 2500.0f * x[4] + 1250000.0f; } };

namespace {

constexpr float kPi = 3.14159265358979323846f;

template <typename T>
__device__ __forceinline__
T abs_smooth(const T& u)
{
    return sqrt(sqr(u) + 1e-12f);
}

// G06 (dim = 2, domain: x0 in [13, 100], x1 in [0, 100])
struct G06Obj
{
    template <typename Vec>
    __device__ auto operator()(const Vec& x) const
    {
        return pow(x[0] - 10.0f, 3) + pow(x[1] - 20.0f, 3);
    }
};

struct G06C0
{
    template <typename Vec>
    __device__ auto operator()(const Vec& x) const
    {
        return -(sqr(x[0] - 5.0f)) - sqr(x[1] - 5.0f) + 100.0f;
    }
};

struct G06C1
{
    template <typename Vec>
    __device__ auto operator()(const Vec& x) const
    {
        return sqr(x[0] - 6.0f) + sqr(x[1] - 5.0f) - 82.81f;
    }
};

// G08 (dim = 2, domain: x0 in [0, 10], x1 in [0, 10])
struct G08Obj
{
    template <typename Vec>
    __device__ auto operator()(const Vec& x) const
    {
        auto s0 = sin(2.0f * kPi * x[0]);
        auto s1 = sin(2.0f * kPi * x[1]);
        auto num = -(pow(s0, 3) * s1);
        auto den = pow(x[0], 3) * (x[0] + x[1]);
        return num / den;
    }
};

struct G08C0
{
    template <typename Vec>
    __device__ auto operator()(const Vec& x) const
    {
        return sqr(x[0]) - x[1] + 1.0f;
    }
};

struct G08C1
{
    template <typename Vec>
    __device__ auto operator()(const Vec& x) const
    {
        return 1.0f - x[0] + sqr(x[1] - 4.0f);
    }
};

// Rastrigin 10D (dim = 10, domain: [-5.12, 5.12]^10)
template <int Dim = 10>
struct RastriginObj
{
    template <typename Vec>
    __device__ auto operator()(const Vec& x) const
    {
        auto acc = x[0] * 0.0f;
        for (int i = 0; i < Dim; ++i)
        {
            acc = acc + (sqr(x[i]) - 10.0f * cos(2.0f * kPi * x[i]));
        }
        return 10.0f * static_cast<float>(Dim) + acc;
    }
};

// Schwefel 5D (dim = 5, domain: [-500, 500]^5)
template <int Dim = 5>
struct SchwefelObj
{
    template <typename Vec>
    __device__ auto operator()(const Vec& x) const
    {
        auto sum_term = x[0] * 0.0f;
        for (int i = 0; i < Dim; ++i)
        {
            auto ax = abs_smooth(x[i]);
            sum_term = sum_term + x[i] * sin(sqrt(ax));
        }
        return 418.9829f * static_cast<float>(Dim) - sum_term;
    }
};

} // namespace

static const char* status_name(SolverStatus s)
{
    switch (s)
    {
        case SolverStatus::Converged:    return "Converged";
        case SolverStatus::MaxWaves:     return "MaxWaves";
        case SolverStatus::EmptyDomain:  return "EmptyDomain";
        case SolverStatus::InvalidInput: return "InvalidInput";
        case SolverStatus::CudaError:    return "CudaError";
    }
    return "Unknown";
}

template <int K, int MaxDim, typename Objective, typename ConstraintTuple>
void run_bench(const char* name, Objective f, ConstraintTuple constraints, const std::vector<interval32>& domain, const SolverOptions& opts)
{
    cudaFree(nullptr); // for device to initialize before we start timing

    auto t0 = std::chrono::steady_clock::now();
    SolverResult res = solve<K, MaxDim>(f, constraints, domain, opts);
    cudaDeviceSynchronize();
    auto t1 = std::chrono::steady_clock::now();

    double sec = std::chrono::duration<double>(t1 - t0).count();
    double bps = (sec > 0.0) ? (static_cast<double>(res.boxes_evaluated) / sec) : 0.0;

    std::printf("%-13s | %-9s | %8.3f s | f_best=%14.6f | lb=%14.6f | waves=%6u | boxes=%11llu (%.2f M/s)\n",
                name, status_name(res.status), sec,
                res.f_best, res.global_lb, res.total_waves,
                static_cast<unsigned long long>(res.boxes_evaluated),
                bps * 1e-6);
    std::fflush(stdout);
}

template <int K, int MaxDim, typename Objective>
void run_bench(const char* name, Objective f, const std::vector<interval32>& domain, const SolverOptions& opts)
{
    cudaFree(nullptr); // for device to initialize before we start timing
    auto t0 = std::chrono::steady_clock::now();
    SolverResult res = solve<K, MaxDim>(f, domain, opts);
    cudaDeviceSynchronize();
    auto t1 = std::chrono::steady_clock::now();

    double sec = std::chrono::duration<double>(t1 - t0).count();
    double bps = (sec > 0.0) ? (static_cast<double>(res.boxes_evaluated) / sec) : 0.0;

    std::printf("%-13s | %-9s | %8.3f s | f_best=%14.6f | lb=%14.6f | waves=%6u | boxes=%11llu (%.2f M/s)\n",
                name, status_name(res.status), sec,
                res.f_best, res.global_lb, res.total_waves,
                static_cast<unsigned long long>(res.boxes_evaluated),
                bps * 1e-6);
    std::fflush(stdout);
}

std::map<const std::string, std::function<void(const SolverOptions&)>> test_map
{
    { "rosenbrock4d", [](const SolverOptions& opts) { run_bench<4,4>("Rosenbrock4D", Rosenbrock<4>{}, std::vector<interval32>(4, interval32{-4.7f, 5.3f}),     opts);  } },
    { "rosenbrock6d", [](const SolverOptions& opts) { run_bench<6,6>("Rosenbrock6D", Rosenbrock<6>{}, std::vector<interval32>(6, interval32{-4.7f, 5.3f}),     opts);  } },
    { "rosenbrock8d", [](const SolverOptions& opts) { run_bench<8,8>("Rosenbrock8D", Rosenbrock<8>{}, std::vector<interval32>(8, interval32{-4.7f, 5.3f}),     opts);  } },
    { "rosenbrock10d",[](const SolverOptions& opts) { run_bench<10,10>("Rosenbrock10D",Rosenbrock<10>{},std::vector<interval32>(10,interval32{-4.7f, 5.3f}),   opts);  } },
    { "ackley6d",     [](const SolverOptions& opts) { run_bench<6,6>("Ackley6D",     Ackley6D{},      std::vector<interval32>(6, interval32{-4.7f, 5.3f}),     opts);  } },
    { "shubert4d",    [](const SolverOptions& opts) { run_bench<4,4>("Shubert4D",    Shubert4D{},     std::vector<interval32>(4, interval32{-9.5f, 10.5f}),    opts); } },
    { "shubert5d",    [](const SolverOptions& opts) { run_bench<5,5>("Shubert5D",    Shubert5D{},     std::vector<interval32>(5, interval32{-9.5f, 10.5f}),    opts); } },
    { "shubert6d",    [](const SolverOptions& opts) { run_bench<6,6>("Shubert6D",    Shubert6D{},     std::vector<interval32>(6, interval32{-9.5f, 10.5f}),    opts); } },
    { "griewank8d",   [](const SolverOptions& opts) { run_bench<8,8>("Griewank8D",   Griewank8D{},    std::vector<interval32>(8, interval32{-590.0f, 610.0f}), opts); } },
    { "g06",          [](const SolverOptions& opts) { run_bench<2,2>("G06",          G06Obj{}, std::make_tuple(G06C0{}, G06C1{}), std::vector<interval32>{ {13.0f, 100.0f}, { 0.0f, 100.0f }}, opts); } },
    { "g07",          [](const SolverOptions& opts) { run_bench<10,10>("G07",        G07Obj{}, std::make_tuple(G07C1{}, G07C2{}, G07C3{}, G07C4{}, G07C5{}, G07C6{}, G07C7{}, G07C8{}), std::vector<interval32>(10, interval32{-10.0f, 10.0f}), opts); } },
    { "g08",          [](const SolverOptions& opts) { run_bench<2,2>("G08",          G08Obj{}, std::make_tuple(G08C0{}, G08C1{}), std::vector<interval32>(2, interval32{0.0f, 10.0f}), opts); } },
    { "g09",          [](const SolverOptions& opts) { run_bench<7,7>("G09",          G09Obj{}, std::make_tuple(G09C1{}, G09C2{}, G09C3{}, G09C4{}), std::vector<interval32>(7, interval32{-10.0f, 10.0f}), opts); } },
    { "g10",          [](const SolverOptions& opts) { run_bench<8,8>("G10",          G10Obj{}, std::make_tuple(G10C1{}, G10C2{}, G10C3{}, G10C4{}, G10C5{}, G10C6{}), std::vector<interval32>{ {100.0f, 10000.0f}, {1000, 10000}, {1000, 10000}, {10, 1000}, {10, 1000}, {10, 1000}, {10, 1000}, {10, 1000} }, opts); } },
    { "rastrigin10d", [](const SolverOptions& opts) { run_bench<10,10>("Rastrigin10D", RastriginObj{}, std::vector<interval32>(10, interval32{-5.12f, 5.12f}), opts); }},
    { "schwefel5d",   [](const SolverOptions& opts) { run_bench<5,5>("Schwefel5D",   SchwefelObj{}, std::vector<interval32>(5, interval32{-500.0f, 500.0f}), opts); } }
};

int main(int argc, char** argv)
{
    if (argc < 2)
    {
        std::stringstream ss;
        ss << "Available Tests: ";
        for (const auto& pair : test_map)
        {
            ss << pair.first << " ";
        }

        std::cout << "USAGE: " << argv[0] << " test_name[,test_name,...] [-t <abs tol>] [-r <rel tol>] [-e <eps x>] [-w <max waves>] [-c <wave capacity>] [-b <block size>]" << std::endl;
        std::cout << ss.str() << std::endl;
        return 0;
    }

    // defaults
    SolverOptions opts;
    opts.eps_abs       = 1e-4f;
    opts.eps_rel       = 1e-4f;
    opts.eps_x         = 1e-6f;
    opts.wave_capacity = 65536u;
    opts.max_waves     = 10000u;
    opts.block_size    = 256;

    int opt;
    while((opt = getopt(argc-1, argv+1, "t:r:e:w:c:b:")) != -1)
    {
        switch(opt)
        {
            case 't':
                opts.eps_abs       = static_cast<float>(atof(optarg));
                break;
            case 'r':
                opts.eps_rel       = static_cast<float>(atof(optarg));
                break;
            case 'e':
                opts.eps_x         = static_cast<float>(atof(optarg));
                break;
            case 'w':
                opts.max_waves     = static_cast<uint32_t>(atoi(optarg));
                break;
            case 'c':
                opts.wave_capacity = static_cast<uint32_t>(atoi(optarg));
                break;
            case 'b':
                opts.block_size    = static_cast<uint32_t>(atoi(optarg));
                break;
            default:
                std::cout << "Ignoring unknown flag: '" << (char)opt << "'" << std::endl;
                break;
        }
    }

    std::vector<std::string> tests_to_run;
    char *test_name = strtok(argv[1], ",");

    if (strcmp(test_name, "all") == 0)
    {
        for (const auto& pair : test_map)
        {
            tests_to_run.push_back(pair.first);
        }        
    }
    else
    {
        while (test_name != NULL)
        {
            tests_to_run.push_back(std::string(test_name));
            test_name = strtok(NULL, ",");
        }
    }


    for (auto test : tests_to_run)
    {
        try
        {
            test_map.at(test)(opts);
        }
        catch(const std::out_of_range&)
        {
            std::cout << "Test name '" << test << "' invalid." << std::endl;
        }
        catch(...)
        {
            std::cout << "An unknown error has occurred" << std::endl;
            break;
        }
    }

    return 0;
}
