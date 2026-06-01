cmake_minimum_required(VERSION 3.18)

project(cuda-karman-vortex CUDA CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 14)
set(CMAKE_CUDA_STANDARD_REQUIRED OFF)

option(CUDA_FLUIDS_PROFILE_KERNELS "Write per-kernel timings to kernel_profile.csv" OFF)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 89)
    message(STATUS "default CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")
endif()

find_package(CUDAToolkit REQUIRED)

add_executable(fluid
    src/main.cpp
    src/fluid.cu
)

target_include_directories(fluid PRIVATE
    src
    ${CUDAToolkit_INCLUDE_DIRS}
)

if(CUDA_FLUIDS_PROFILE_KERNELS)
    target_compile_definitions(fluid PRIVATE CUDA_FLUIDS_ENABLE_PROFILING=1)
endif()

target_link_libraries(fluid PRIVATE CUDA::cudart)

set_target_properties(fluid PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)

target_compile_options(fluid PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:
        --use_fast_math
        -lineinfo
    >
)

if(CMAKE_BUILD_TYPE STREQUAL "Release")
    target_compile_options(fluid PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:
            --ptxas-options=-v
        >
    )
endif()

if(UNIX AND NOT APPLE)
    target_link_libraries(fluid PRIVATE dl pthread)
    set_target_properties(fluid PROPERTIES
        INSTALL_RPATH "${CUDAToolkit_LIBRARY_DIR}"
        BUILD_WITH_INSTALL_RPATH TRUE
    )
endif()

message(STATUS "architectures: ${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "CUDA Toolkit root: ${CUDAToolkit_ROOT}")
message(STATUS "CUDA ver: ${CUDAToolkit_VERSION}")
