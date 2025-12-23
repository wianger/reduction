#include "common.h"
#include <cuda_runtime.h>
#include <iostream>
#include <random>

__global__ void reduce(float *g_idata, float *g_odata) {
  extern __shared__ float sdata[];
  unsigned int tid = threadIdx.x;
  unsigned int i = blockIdx.x * (blockDim.x * 2) + threadIdx.x;

  float val = 0.0f;
  if (i < N)
    val += g_idata[i];
  if (i + blockDim.x < N)
    val += g_idata[i + blockDim.x];
  sdata[tid] = val;
  __syncthreads();

  for (unsigned int s = blockDim.x / 2; s > 32; s >>= 1) {
    if (tid < s)
      sdata[tid] += sdata[tid + s];
    __syncthreads();
  }

  if (tid < 32) {
    volatile float *vsdata = sdata;
    vsdata[tid] += vsdata[tid + 32];
    vsdata[tid] += vsdata[tid + 16];
    vsdata[tid] += vsdata[tid + 8];
    vsdata[tid] += vsdata[tid + 4];
    vsdata[tid] += vsdata[tid + 2];
    vsdata[tid] += vsdata[tid + 1];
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
    int blocks = (N + threads * 2 - 1) / (threads * 2);
    reduce<<<blocks, threads, threads * sizeof(float)>>>(d_src, d_odata);
  }

  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);

  cudaEventRecord(start);
  for (int i = 0; i < ITR; i++) {
    cudaMemset(d_odata, 0, sizeof(float));
    int threads = 256;
    int blocks = (N + threads * 2 - 1) / (threads * 2);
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