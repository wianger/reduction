# CUDA Parallel Reduction Optimization

This project implements and optimizes a Parallel Reduction algorithm (Sum) using CUDA, progressing from a naive implementation to a highly optimized version that outperforms NVIDIA's CUB library.

## Project Overview

The goal is to compute the sum of a large array of floats on the GPU. The project demonstrates a step-by-step optimization strategy:

1.  **Baseline**: CPU Serial implementation.
2.  **v1 - v8**: Progressive CUDA optimizations.
3.  **CUB**: Comparison against NVIDIA CUB library.

## Environment

- **OS**: Linux
- **GPU**: NVIDIA GeForce RTX 2080 Ti
- **CUDA Version**: 12.x (Compatible with modern toolkits)
- **Compiler**: `nvcc`, `g++`
- **Build System**: CMake

## Project Structure

```
.
├── src/
│   ├── cpu_serial.cpp      # CPU baseline
│   ├── gpu_v1.cu           # Interleaved Addressing
│   ├── gpu_v2.cu           # Shared Memory
│   ├── gpu_v3.cu           # Sequential Addressing (No Bank Conflicts)
│   ├── gpu_v4.cu           # First Add During Load
│   ├── gpu_v5.cu           # Unroll Last Warp
│   ├── gpu_v6.cu           # Complete Unrolling (Templates)
│   ├── gpu_v7.cu           # Grid-Stride Loop
│   ├── gpu_v8.cu           # Warp Shuffle + float4 + Dynamic Occupancy
│   ├── gpu_cub.cu          # CUB Library Baseline
│   └── common.h            # Helper functions
├── scripts
│    ├── benchmark.py                      # Automated benchmarking script
│    ├── plot_benchmark_results.py         # Visualization script
├── CMakeLists.txt          # CMake build configuration
└── README.md
```

## Build Instructions

```bash
mkdir build
cd build
cmake ..
make -j
```

## Usage

### Running Individual Kernels
After building, executables are located in the `build` directory.
```bash
./build/gpu_v8
```

### Running Benchmarks
Use the Python script to compile and benchmark all versions across different data sizes ($N$).
```bash
python3 ./scripts/benchmark.py
```
This will generate `benchmark_results.csv`.

### Visualization
Generate performance plots (Optimization Ladder, Scalability, Roofline) using the results.
```bash
python3 ./scripts/plot_benchmark_results.py
```
Images will be saved in `imgs`.

## Optimization Roadmap

| Version | Technique | Key Improvement |
| :--- | :--- | :--- |
| **v1** | Interleaved Addressing | Basic parallel reduction using global memory. |
| **v2** | Shared Memory | Reduces global memory traffic. |
| **v3** | Sequential Addressing | Eliminates shared memory bank conflicts. |
| **v4** | First Add During Load | Halves the number of blocks; increases instruction throughput. |
| **v5** | Unroll Last Warp | Removes synchronization overhead within the last warp. |
| **v6** | Complete Unrolling | Uses templates to unroll loops entirely. |
| **v7** | Grid-Stride Loop | Decouples grid size from data size; handles arbitrary N. |
| **v8** | **Warp Shuffle + float4** | Uses register shuffles (no shared mem for reduction) and vectorized loads (128-bit). |

## Performance

On an RTX 2080 Ti:
- **CPU**: ~44 GB/s
- **CUB Library**: ~534 GB/s
- **Ours (v8)**: **~584 GB/s** (Approaching theoretical limit of 616 GB/s)
