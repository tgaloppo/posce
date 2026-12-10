cmake_minimum_required(VERSION 3.24)
project(posce VERSION 0.1.0 LANGUAGES CXX CUDA)

find_package(CUDAToolkit REQUIRED)

if(PROJECT_IS_TOP_LEVEL)
    if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
        set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
    endif()

    set(CMAKE_CXX_STANDARD 17)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_CXX_EXTENSIONS OFF)

    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(CMAKE_CUDA_EXTENSIONS OFF)

    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES native)
    endif()
endif()

add_library(posce INTERFACE)
add_library(posce::posce ALIAS posce)

target_include_directories(posce INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

target_compile_options(posce INTERFACE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
)

target_link_libraries(posce INTERFACE CUDA::cudart)
target_compile_features(posce INTERFACE cxx_std_17 cuda_std_17)

option(POSCE_BUILD_TESTS "Build the GoogleTest suite" ${PROJECT_IS_TOP_LEVEL})
if(POSCE_BUILD_TESTS)
    enable_testing()
    add_subdirectory(test)
endif()

option(POSCE_BUILD_BENCHMARK "Build the benchmark test suite" ${PROJECT_IS_TOP_LEVEL})
if(POSCE_BUILD_BENCHMARK)
    add_executable(posce_bench
        src/posce_bench.cu
    )
    target_link_libraries(posce_bench PRIVATE posce::posce)
endif()

option(POSCE_INSTALL "Generate install targets" ${PROJECT_IS_TOP_LEVEL})
if(POSCE_INSTALL)
    include(GNUInstallDirs)
    include(CMakePackageConfigHelpers)

    set(POSCE_CMAKE_INSTALL_DIR "${CMAKE_INSTALL_DATADIR}/cmake/posce")

    install(TARGETS posce
        EXPORT posceTargets
    )

    install(DIRECTORY include/
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    )

    install(EXPORT posceTargets
        FILE posceTargets.cmake
        NAMESPACE posce::
        DESTINATION ${POSCE_CMAKE_INSTALL_DIR}
    )

    configure_package_config_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake/posceConfig.cmake.in"
        "${CMAKE_CURRENT_BINARY_DIR}/posceConfig.cmake"
        INSTALL_DESTINATION ${POSCE_CMAKE_INSTALL_DIR}
    )

    write_basic_package_version_file(
        "${CMAKE_CURRENT_BINARY_DIR}/posceConfigVersion.cmake"
        VERSION ${PROJECT_VERSION}
        COMPATIBILITY SameMajorVersion
        ARCH_INDEPENDENT
    )

    install(FILES
        "${CMAKE_CURRENT_BINARY_DIR}/posceConfig.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/posceConfigVersion.cmake"
        DESTINATION ${POSCE_CMAKE_INSTALL_DIR}
    )
endif()
