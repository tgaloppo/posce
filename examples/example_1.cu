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
