#include "common.h"
#include <chrono>
#include <iostream>
#include <omp.h>
#include <random>

float reduce(float *data) {
  float s = 0.0f;
#pragma omp parallel for reduction(+ : s)
  for (int i = 0; i < N; i++)
    s += data[i];
  return s;
}

int main() {
  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_real_distribution<float> dis(0.0f, 1.0f);
  float cpu_sum = 0.0f;
  float *data = new float[N];
  for (int i = 0; i < N; i++)
    data[i] = dis(gen);

  for (int i = 0; i < WARM_UP; i++)
    reduce(data);

  auto start = std::chrono::high_resolution_clock::now();
  for (int i = 0; i < ITR; i++)
    cpu_sum = reduce(data);
  auto end = std::chrono::high_resolution_clock::now();
  std::chrono::duration<double> diff = end - start;

  double seconds = diff.count();
  double gflops = (double)N * ITR / seconds / 1e9;
  double bandwidth = (double)N * ITR * sizeof(float) / seconds / 1e9;

  std::cout << "Time: " << seconds << " s" << std::endl;
  std::cout << "GFLOPs: " << gflops << std::endl;
  std::cout << "Bandwidth: " << bandwidth << " GB/s" << std::endl;
  std::cout << "CPU Sum: " << cpu_sum << std::endl;
  delete[] data;
  return 0;
}