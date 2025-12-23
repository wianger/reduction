#include "common.h"
#include <cuda_runtime.h>
#include <iostream>
#include <random>

template <unsigned int blockSize>
__global__ void reduce(float *g_idata, float *g_odata) {
  extern __shared__ float sdata[];
  unsigned int tid = threadIdx.x;
  unsigned int i = blockIdx.x * (blockSize * 2) + threadIdx.x;
  unsigned int gridSize = blockSize * 2 * gridDim.x;
  sdata[tid] = 0.0f;
  while (i < N) {
    sdata[tid] += g_idata[i];
    if (i + blockSize < N)
      sdata[tid] += g_idata[i + blockSize];
    i += gridSize;
  }
  __syncthreads();

  if (blockSize >= 512) {
    if (tid < 256)
      sdata[tid] += sdata[tid + 256];
    __syncthreads();
  }
  if (blockSize >= 256) {
    if (tid < 128)
      sdata[tid] += sdata[tid + 128];
    __syncthreads();
  }
  if (blockSize >= 128) {
    if (tid < 64)
      sdata[tid] += sdata[tid + 64];
    __syncthreads();
  }

  if (tid < 32) {
    volatile float *vsmem = sdata;
    if (blockSize >= 64)
      vsmem[tid] += vsmem[tid + 32];
    if (blockSize >= 32)
      vsmem[tid] += vsmem[tid + 16];
    if (blockSize >= 16)
      vsmem[tid] += vsmem[tid + 8];
    if (blockSize >= 8)
      vsmem[tid] += vsmem[tid + 4];
    if (blockSize >= 4)
      vsmem[tid] += vsmem[tid + 2];
    if (blockSize >= 2)
      vsmem[tid] += vsmem[tid + 1];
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
    switch (threads) {
    case 512:
      reduce<512><<<blocks, threads, threads * sizeof(float)>>>(d_src, d_odata);
      break;
    case 256:
      reduce<256><<<blocks, threads, threads * sizeof(float)>>>(d_src, d_odata);
      break;
    case 128:
      reduce<128><<<blocks, threads, threads * sizeof(float)>>>(d_src, d_odata);
      break;
    case 64:
      reduce<64><<<blocks, threads, threads * sizeof(float)>>>(d_src, d_odata);
      break;
    case 32:
      reduce<32><<<blocks, threads, threads * sizeof(float)>>>(d_src, d_odata);
      break;
    case 16:
      reduce<16><<<blocks, threads, threads * sizeof(float)>>>(d_src, d_odata);
      break;
    case 8:
      reduce<8><<<blocks, threads, threads * sizeof(float)>>>(d_src, d_odata);
      break;
    case 4:
      reduce<4><<<blocks, threads, threads * sizeof(float)>>>(d_src, d_odata);
      break;
    case 2:
      reduce<2><<<blocks, threads, threads * sizeof(float)>>>(d_src, d_odata);
      break;
    case 1:
      reduce<1><<<blocks, threads, threads * sizeof(float)>>>(d_src, d_odata);
      break;
    }
  }

  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);

  cudaEventRecord(start);
  for (int i = 0; i < ITR; i++) {
    cudaMemset(d_odata, 0, sizeof(float));
    int threads = 256;
    int blocks = (N + threads * 2 - 1) / (threads * 2);
    switch (threads) {
    case 512:
      reduce<512><<<blocks, threads, threads * sizeof(float)>>>(d_src, d_odata);
      break;
    case 256:
      reduce<256><<<blocks, threads, threads * sizeof(float)>>>(d_src, d_odata);
      break;
    case 128:
      reduce<128><<<blocks, threads, threads * sizeof(float)>>>(d_src, d_odata);
      break;
    case 64:
      reduce<64><<<blocks, threads, threads * sizeof(float)>>>(d_src, d_odata);
      break;
    case 32:
      reduce<32><<<blocks, threads, threads * sizeof(float)>>>(d_src, d_odata);
      break;
    case 16:
      reduce<16><<<blocks, threads, threads * sizeof(float)>>>(d_src, d_odata);
      break;
    case 8:
      reduce<8><<<blocks, threads, threads * sizeof(float)>>>(d_src, d_odata);
      break;
    case 4:
      reduce<4><<<blocks, threads, threads * sizeof(float)>>>(d_src, d_odata);
      break;
    case 2:
      reduce<2><<<blocks, threads, threads * sizeof(float)>>>(d_src, d_odata);
      break;
    case 1:
      reduce<1><<<blocks, threads, threads * sizeof(float)>>>(d_src, d_odata);
      break;
    }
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