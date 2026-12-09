cmake_minimum_required(VERSION 3.16)
project(lab4_matmul)

set(RUN_MODE "cpu" CACHE STRING "cpu | sim | npu")
set(SOC_VERSION "Ascend910B1" CACHE STRING "Ascend SoC version")
set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/cann-9.2.1" CACHE PATH "CANN install path")

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type" FORCE)
endif()

if(RUN_MODE STREQUAL "cpu")
    find_package(tikicpulib REQUIRED PATHS ${ASCEND_CANN_PACKAGE_PATH}/tools/tikicpulib/cmake)

    add_library(matmul_kernels STATIC matmul_kernels.cpp)
    target_link_libraries(matmul_kernels PUBLIC tikicpulib::${SOC_VERSION})
    target_compile_definitions(matmul_kernels PUBLIC ASCENDC_CPU_DEBUG)
    target_compile_options(matmul_kernels PUBLIC -O2 -std=c++17)

    add_executable(matmul_ascendc main.cpp)
    target_link_libraries(matmul_ascendc PRIVATE matmul_kernels)
else()
    set(CMAKE_MODULE_PATH ${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake)
    include(ascendc)

    ascendc_library(matmul_kernels STATIC matmul_kernels.cpp)

    add_executable(matmul_ascendc main.cpp)
    if(RUN_MODE STREQUAL "sim")
        set(SIM_LIB_DIR "${ASCEND_CANN_PACKAGE_PATH}/tools/simulator/${SOC_VERSION}/lib")
        target_link_directories(matmul_ascendc PRIVATE ${SIM_LIB_DIR})
        target_link_libraries(matmul_ascendc PRIVATE
            matmul_kernels
            host_intf_pub
            ascendcl
            runtime_camodel
            profapi
        )
        target_link_options(matmul_ascendc PRIVATE
            "-Wl,-rpath,${SIM_LIB_DIR}"
            "-Wl,-rpath-link,${SIM_LIB_DIR}"
            "-Wl,--allow-shlib-undefined"
        )
    else()
        target_link_libraries(matmul_ascendc PRIVATE
            matmul_kernels
            host_intf_pub
            ascendcl
            runtime
            profapi
        )
    endif()
endif()
