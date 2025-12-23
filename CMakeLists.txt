cmake_minimum_required(VERSION 3.18)
project(Reduction LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Enable optimizations
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_FLAGS_RELEASE "-O3")
set(CMAKE_CUDA_FLAGS_RELEASE "-O3")

set(CMAKE_CUDA_ARCHITECTURES 75)

include_directories(src)

add_executable(cpu_serial src/cpu_serial.cpp)

find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    add_executable(cpu_openmp src/cpu_openmp.cpp)
    target_link_libraries(cpu_openmp PRIVATE OpenMP::OpenMP_CXX)
endif()

add_executable(gpu_v1 src/gpu_v1.cu)
add_executable(gpu_v2 src/gpu_v2.cu)
add_executable(gpu_v3 src/gpu_v3.cu)
add_executable(gpu_v4 src/gpu_v4.cu)
add_executable(gpu_v5 src/gpu_v5.cu)
add_executable(gpu_v6 src/gpu_v6.cu)
add_executable(gpu_v7 src/gpu_v7.cu)
add_executable(gpu_v8 src/gpu_v8.cu)
add_executable(gpu_cub src/gpu_cub.cu)

