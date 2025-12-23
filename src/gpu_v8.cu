#include "common.h"
#include <cuda_runtime.h>
#include <iostream>
#include <random>

#define WARP_SIZE 32

__device__ __forceinline__ float warpReduceSum(float val) {
  unsigned int mask = __activemask();
  for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2)
    val += __shfl_down_sync(mask, val, offset);
  return val;
}

template <unsigned int blockSize>
__global__ void reduce(float *g_idata, float *g_odata) {
  float sum = 0.0f;
  unsigned int tid = threadIdx.x;
  float4 *in4 = reinterpret_cast<float4 *>(g_idata);
  unsigned int i = blockIdx.x * blockSize + threadIdx.x;
  unsigned int gridSize = blockSize * gridDim.x;
  unsigned int n4 = N / 4;
  while (i < n4) {
    float4 v = in4[i];
    sum += v.x + v.y + v.z + v.w;
    i += gridSize;
  }

  if (blockIdx.x == 0 && threadIdx.x == 0)
    for (unsigned int t = n4 * 4; t < N; t++)
      sum += g_idata[t];

  sum = warpReduceSum(sum);

  static __shared__ float shared[32];
  int lane = tid % WARP_SIZE;
  int wid = tid / WARP_SIZE;

  if (lane == 0)
    shared[wid] = sum;

  __syncthreads();

  sum = (tid < (blockSize + WARP_SIZE - 1) / WARP_SIZE) ? shared[lane] : 0.0f;

  if (wid == 0) {
    sum = warpReduceSum(sum);
    if (tid == 0)
      atomicAdd(g_odata, sum);
  }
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

  int dev = 0;
  cudaGetDevice(&dev);
  cudaDeviceProp deviceProp;
  cudaGetDeviceProperties(&deviceProp, dev);

  for (int i = 0; i < WARM_UP; i++) {
    cudaMemset(d_odata, 0, sizeof(float));
    int threads = 256;
    int numSMs = deviceProp.multiProcessorCount;
    int maxBlocksPerSM = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&maxBlocksPerSM, reduce<256>,
                                                  threads, 0);
    int blocks = maxBlocksPerSM * numSMs;

    switch (threads) {
    case 512:
      reduce<512><<<blocks, threads>>>(d_src, d_odata);
      break;
    case 256:
      reduce<256><<<blocks, threads>>>(d_src, d_odata);
      break;
    case 128:
      reduce<128><<<blocks, threads>>>(d_src, d_odata);
      break;
    case 64:
      reduce<64><<<blocks, threads>>>(d_src, d_odata);
      break;
    case 32:
      reduce<32><<<blocks, threads>>>(d_src, d_odata);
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
    int numSMs = deviceProp.multiProcessorCount;
    int maxBlocksPerSM = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&maxBlocksPerSM, reduce<256>,
                                                  threads, 0);
    int blocks = maxBlocksPerSM * numSMs;

    switch (threads) {
    case 512:
      reduce<512><<<blocks, threads>>>(d_src, d_odata);
      break;
    case 256:
      reduce<256><<<blocks, threads>>>(d_src, d_odata);
      break;
    case 128:
      reduce<128><<<blocks, threads>>>(d_src, d_odata);
      break;
    case 64:
      reduce<64><<<blocks, threads>>>(d_src, d_odata);
      break;
    case 32:
      reduce<32><<<blocks, threads>>>(d_src, d_odata);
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
