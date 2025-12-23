#include "common.h"
#include <cuda_runtime.h>
#include <iostream>
#include <random>

__global__ void reduce(float *g_idata, float *g_odata) {
  extern __shared__ float sdata[];
  unsigned int tid = threadIdx.x;
  unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
  sdata[tid] = (i < N) ? g_idata[i] : 0.0f;
  __syncthreads();

  for (unsigned int s = 1; s < blockDim.x; s <<= 1) {
    int index = 2 * s * tid;
    if (index < blockDim.x)
      sdata[index] += sdata[index + s];
    __syncthreads();
  }

  if (tid == 0)
    atomicAdd(g_odata, sdata[0]);
}

int main() {
  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_real_distribution<float> dis(0.0f, 1.0f);
  float *data = new float[N];
  for (int i = 0; i < N; i++)
    data[i] = dis(gen);

  float *d_src, *d_odata;
  cudaMalloc(&d_src, N * sizeof(float));
  cudaMalloc(&d_odata, sizeof(float));

  cudaMemcpy(d_src, data, N * sizeof(float), cudaMemcpyHostToDevice);

  for (int i = 0; i < WARM_UP; i++) {
    cudaMemset(d_odata, 0, sizeof(float));
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    reduce<<<blocks, threads, threads * sizeof(float)>>>(d_src, d_odata);
  }

  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);

  cudaEventRecord(start);
  for (int i = 0; i < ITR; i++) {
    cudaMemset(d_odata, 0, sizeof(float));
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    reduce<<<blocks, threads, threads * sizeof(float)>>>(d_src, d_odata);
  }
  cudaEventRecord(stop);
  cudaEventSynchronize(stop);

  float milliseconds = 0;
  cudaEventElapsedTime(&milliseconds, start, stop);
  double seconds = milliseconds / 1000.0;

  float gpu_sum;
  cudaMemcpy(&gpu_sum, d_odata, sizeof(float), cudaMemcpyDeviceToHost);

  double gflops = (double)N * ITR / seconds / 1e9;
  double bandwidth = (double)N * ITR * sizeof(float) / seconds / 1e9;

  std::cout << "Time: " << seconds << " s" << std::endl;
  std::cout << "GFLOPs: " << gflops << std::endl;
  std::cout << "Bandwidth: " << bandwidth << " GB/s" << std::endl;
  std::cout << "GPU Sum: " << gpu_sum << std::endl;

  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  cudaFree(d_src);
  cudaFree(d_odata);
  delete[] data;
  return 0;
}