include(FetchContent)

FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG        v1.18.0
    GIT_SHALLOW    TRUE
)

# Skip GMock and install targets to keep the build lean
set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)

FetchContent_MakeAvailable(googletest)

include(GoogleTest)

add_executable(unit_tests
    test_interval_math.cu
    test_dual_interval.cu
    test_solver.cu
    test_posce.cu
)

target_link_libraries(unit_tests PRIVATE
    posce::posce
    GTest::gtest_main
)

target_compile_options(unit_tests PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -Xcompiler=-Wall,-Wextra>
)

gtest_discover_tests(unit_tests)
