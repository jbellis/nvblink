cmake_minimum_required(VERSION 3.24)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "80;86;89;90;100;120a" CACHE STRING "CUDA architectures")
endif()
project(nvblink LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_program(CCACHE_PROGRAM ccache)
if(CCACHE_PROGRAM)
    set(CMAKE_CXX_COMPILER_LAUNCHER "${CCACHE_PROGRAM}")
    set(CMAKE_CUDA_COMPILER_LAUNCHER "${CCACHE_PROGRAM}")
endif()

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -march=native -Wall -Wextra -Wno-unused-parameter")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3 --use_fast_math -lineinfo -Xcompiler=-O3,-march=native,-Wall,-Wno-unused-parameter")

add_executable(nvblink_engine
    src/main.cpp
    src/model.cu
    src/kernels_core.cu
    src/kernels_attn.cu
    src/kernels_nvfp4.cu
    src/comm.cu
    src/weights.cu
)
target_include_directories(nvblink_engine PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CUDAToolkit_INCLUDE_DIRS}"
)
target_link_libraries(nvblink_engine PRIVATE
    CUDA::cudart
    CUDA::cublas
    CUDA::cublasLt
    CUDA::cuda_driver
    Threads::Threads
)

add_executable(nvblink_hw_probe
    src/hw_probe.cu
    src/comm.cu
)
target_include_directories(nvblink_hw_probe PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CUDAToolkit_INCLUDE_DIRS}"
)
target_link_libraries(nvblink_hw_probe PRIVATE
    CUDA::cudart
    CUDA::cuda_driver
    Threads::Threads
)
