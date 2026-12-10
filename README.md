# POSCE: Parallel Optimization Solver using Certified Enclosure

POSCE is a GPU-based global optimization solver for inequality constrained non-convex minimization problems. It uses a branch-and-bound optimization strategy to cull the search space, and interval arithmetic with round-up / round-down semantics providing certified enclosure. POSCE leverages GPU hardware to evaluate candidate boxes in parallel, yielding high throughput on dense problems.

POSCE is written as a header-only library.

## Features

POSCE uses several strategies to reduce the number of candidate boxes evaluated:
* Gradient-based monotonicity pruning and interval collapsing
* Mean-value adjusted evaluation using Baumann point centering
* Jacobian-based candidate refinement
* Lagrangian interval contraction (for constrained problems)

## Limitations

POSCE is a research-grade tool born as a learning exercise, and has a few notable limitations:
* There is no "front end" that can consume a problem definition and produce a result; problems are specified as C++ functors (though the solver code is boilerplate)
* Precision is limited to 32-bit floating point representation. This is a by-product of targeting the GPU, where double-precision arithmetic on consumer GPUs is devastatingly slower.
* Currently supports only inequality constraints (no equality constraints)
* For small problems, the GPU initialization and setup time dominates the solution time.

## Benchmarks

I've used the fantastic [IBEX](https://github.com/ibex-team/ibex-lib) optimization library as a basis for comparison on a suite of well-known problems. While IBEX has far more advanced optimization strategies, results show that GPU parallelism can still have benefit for some problems.

The table below shows benchmark results on a laptop with a 2.4GHz Core i9-9980HK CPU and an NVIDIA GeForce GTX 1650 GPU. Both POSCE and IBEX are configured with absolute tolerance = 1.e-4 and relative tolerance 1.e-4.

|    Problem    | Solver | Seconds |       Result [lb, ub]       | True Value |     
|---------------|--------|---------|-----------------------------|------------|
| ackley6d      | ibex   | 0.0525  | [-7.10543e-15, 3.43015e-11] | 0.0       | 
| ackley6d      | posce  | **0.0320**  | [-6.6e-05, 3.4e-05]         | 0.0       | 
| g06           | ibex   | **0.0052**  | [-6962.24, -6961.54]        | -6961.81387558 | 
| g06           | posce  | 0.0170  | [-6962.48, -6961.78]        | -6961.81387558 | 
| g07           | ibex   | 4.4663  | [24.3046, 24.307]           | 24.3062091 | 
| g07           | posce  | **2.2360**  | [24.3043, 24.3081]          | 24.3062091 | 
| g08           | ibex   | **0.0081**  | [-0.0959195, -0.0958195]    | -0.095825041418 | 
| g08           | posce  | 0.0190  | [-0.095925, -0.095825]      | -0.095825041418 | 
| g09           | ibex   | 2.8378  | [680.592, 680.66]           | 680.6300573 | 
| g09           | posce  | **0.0780**  | [680.565, 680.634]          | 680.6300573 | 
| g10           | ibex   | **0.1575**  | [7049.07, 7049.78]          | 7049.2480207 | 
| g10           | posce  | 0.3270  | [7048.56, 7049.26]          | 7049.2480207 | 
| griewank8d    | ibex   | **0.0328**  | [0, 6.05677e-09]            | 0.0       | 
| griewank8d    | posce  | 0.0400  | [-9.6e-05, 4e-06]           | 0.0       | 
| rastrigin10d  | ibex   | 0.0258  | [0, 8.52651e-14]            | 0.0       | 
| rastrigin10d  | posce  | **0.0170**  | [-4.7e-05, 5.3e-05]         | 0.0       | 
| rosenbrock10d | ibex   | 0.0450  | [0, 7.56795e-05]            | 0.0       | 
| rosenbrock10d | posce  | **0.0300**  | [-9.8e-05, 2e-06]           | 0.0       | 
| schwefel5d    | ibex   | **0.0153**  | [-3.63375e-05, 6.36625e-05] | 0.0       | 
| schwefel5d    | posce  | 0.0380  | [-0.001221, 0.001221]       | 0.0       | 
| shubert5d     | ibex   | 38.6698 | [-570273, -570216]          | -570216.1925 | 
| shubert5d     | posce  | **1.2880**  | [-570272, -570215]          | -570216.1925 |

Instructions for reproducing these results on your own machines are given below.

## Installation

### Requirements

To use POSCE you will need:
* A C++17 compiler
* CMake >= 3.24
* The NVIDIA CUDA Toolkit
* A machine with an NVIDIA GPU
* (GoogleTest will be fetched during the build process)

### Building

While POSCE is a header-only library, the default build includes unit tests and the benchmark suite:

```bash
git clone https://github.com/tgaloppo/posce.git
cd posce
cmake -B build
cmake --build build -j
cmake --install build --prefix /path/to/install/dir
```

You can run the unit tests via:

```bash
ctest --test-dir build
```

### Running Benchmarks

Once built, you can run the full benchmark suite using:

```bash
build/posce_bench all
```

Additionally, if you have IBEX installed (and a Python3 interpreter), you can run the full comparison (as presented above) using:

```bash
bench/run_bench.py
```

If IBEX is not on your path, you can specify where to find it:

```bash
IBEX_BIN=/path/to/ibexopt bench/run_bench.py
```

## Basic Example

The following shows a simple constrained minimization problem (this can be found in the *examples* directory).

```cpp
#include <iostream>
#include <vector>
#include <posce/posce.hpp>

// define a simple function to minimize
struct Foo 
{ 
    template<typename Vec> __host__ __device__ auto operator()(const Vec& x) const 
    {
        return sqr(x[0]) + x[0] * x[1] + sqr(x[1]);
    }
};

// define a constraint: x[0] + x[1] + 1.0 <= 0
struct Foo_C1
{
    template<typename Vec> __host__ __device__ auto operator()(const Vec& x) const
    {
        return x[0] + x[1] + 1.0f;
    } 
};

int main()
{
    // default options
    posce::SolverOptions opts {};

    // define the problem domain
    std::vector<posce::interval32> domain(2, posce::interval32 { -5.0f, 5.0f });

    // call the solver; <2,2> = 2 partial derivatives per pass, 2 total dimensions
    posce::SolverResult result = posce::solve<2,2>(Foo{}, std::make_tuple(Foo_C1{}), domain, opts); 

    if (result.status == posce::SolverStatus::Converged)
    {
        std::cout << "bounds: [" << result.global_lb << ", " << result.f_best << "]" << std::endl;
        std::cout << "best x: { " << result.x_best[0] << ", " << result.x_best[1] << " }" << std::endl;
    }
    else
    {
        std::cout << "Problem failed to converge" << std::endl;
    }

    return 0;
}
```

To build it, use:

```bash
nvcc -std=c++17 --expt-relaxed-constexpr examples/example_1.cu -o example1 -I /path/to/install/dir/include
```

## POSCE?

One of the most challenging parts of any project can be naming it! I am big on acronyms / "backronyms" for my project names. The word "posce", pronounced "PAH-SKAY", is a Latin word meaning "ask!" or "demand!".

## License

[MIT](https://mit-license.org/)

## Acknowledgements

Google Gemini was instrumental in learning and implementing the methods used for contracting and culling the search space. Gemini also generated the Python benchmark runner. Also many thanks to the [IBEX Team](https://github.com/ibex-team) for releasing and maintaining a great software suite.
