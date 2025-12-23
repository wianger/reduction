#include "common.h"
#include <cub/cub.cuh>
#include <cuda_runtime.h>
#include <iostream>
#include <random>

int main() {
  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_real_distribution<float> dis(0.0f, 1.0f);
  float *data = new float[N];
  for (int i = 0; i < N; i++)
    data[i] = dis(gen);

  float *d_in, *d_out;
  cudaMalloc(&d_in, N * sizeof(float));
  cudaMalloc(&d_out, sizeof(float));
  cudaMemcpy(d_in, data, N * sizeof(float), cudaMemcpyHostToDevice);

  void *d_temp_storage = NULL;
  size_t temp_storage_bytes = 0;
  cub::DeviceReduce::Sum(d_temp_storage, temp_storage_bytes, d_in, d_out, N);

  cudaMalloc(&d_temp_storage, temp_storage_bytes);

  for (int i = 0; i < WARM_UP; i++)
    cub::DeviceReduce::Sum(d_temp_storage, temp_storage_bytes, d_in, d_out, N);

  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);

  cudaEventRecord(start);
  for (int i = 0; i < ITR; i++)
    cub::DeviceReduce::Sum(d_temp_storage, temp_storage_bytes, d_in, d_out, N);
  cudaEventRecord(stop);
  cudaEventSynchronize(stop);

  float milliseconds = 0;
  cudaEventElapsedTime(&milliseconds, start, stop);
  double seconds = milliseconds / 1000.0;

  float gpu_sum;
  cudaMemcpy(&gpu_sum, d_out, sizeof(float), cudaMemcpyDeviceToHost);

  double gflops = (double)N * ITR / seconds / 1e9;
  double bandwidth = (double)N * ITR * sizeof(float) / seconds / 1e9;

  std::cout << "Time: " << seconds << " s" << std::endl;
  std::cout << "GFLOPs: " << gflops << std::endl;
  std::cout << "Bandwidth: " << bandwidth << " GB/s" << std::endl;
  std::cout << "GPU Sum: " << gpu_sum << std::endl;

  // Cleanup
  cudaFree(d_in);
  cudaFree(d_out);
  cudaFree(d_temp_storage);
  delete[] data;
  cudaEventDestroy(start);
  cudaEventDestroy(stop);

  return 0;
}
