// Working-set sweep: copy and triad bandwidth vs working-set size.
// Build: nvcc -O3 -arch=sm_110 -o bandwidth_sweep bandwidth_sweep.cu
// Usage: ./bandwidth_sweep [min_mib=1] [max_mib=4096] [min_samples=100] [min_seconds=5]
// Output CSV (stdout): kernel,ws_bytes,bytes_per_launch,launches_per_sample,samples,
//                      median_gbps,p01_gbps,p99_gbps,t_start,t_end  (p01 = slowest 1%)
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
  fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1);} } while (0)

// Each launch makes `passes` passes over the arrays so that small (L2-resident) working
// sets are not dominated by launch overhead. The asm memory clobber after each pass
// forces the compiler to reload and re-store, so every pass moves real bytes.
__global__ void copy_k(const float4* a, float4* b, size_t n, int passes) {
  for (int p = 0; p < passes; ++p) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
      b[i] = a[i];
    asm volatile("" ::: "memory");
  }
}
__global__ void triad_k(float4* a, const float4* b, const float4* c, float s, size_t n, int passes) {
  for (int p = 0; p < passes; ++p) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
      float4 x = b[i], y = c[i];
      a[i] = make_float4(x.x + s * y.x, x.y + s * y.y, x.z + s * y.z, x.w + s * y.w);
    }
    asm volatile("" ::: "memory");
  }
}

static double now_epoch() {
  return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}

int main(int argc, char** argv) {
  size_t min_mib = argc > 1 ? atol(argv[1]) : 1, max_mib = argc > 2 ? atol(argv[2]) : 4096;
  int min_samples = argc > 3 ? atoi(argv[3]) : 100;
  double min_seconds = argc > 4 ? atof(argv[4]) : 5.0;
  int dev = 0, sms = 0;
  CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  const int threads = 256, blocks = sms * 16;
  size_t max_bytes = max_mib << 20;
  float4 *a, *b, *c;
  CK(cudaMalloc(&a, max_bytes / 2 + 64)); CK(cudaMalloc(&b, max_bytes / 2 + 64)); CK(cudaMalloc(&c, max_bytes / 2 + 64));
  CK(cudaMemset(a, 0, max_bytes / 2)); CK(cudaMemset(b, 0, max_bytes / 2)); CK(cudaMemset(c, 0, max_bytes / 2));
  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  printf("kernel,ws_bytes,bytes_per_launch,launches_per_sample,samples,median_gbps,p01_gbps,p99_gbps,t_start,t_end\n");
  for (int kern = 0; kern < 2; ++kern) {
    int arrays = kern == 0 ? 2 : 3;
    for (size_t mib = min_mib; mib <= max_mib; mib *= 2) {
      size_t ws = mib << 20;
      size_t n = ws / arrays / sizeof(float4);
      if (n * sizeof(float4) > max_bytes / 2) continue;
      size_t pass_bytes = n * sizeof(float4) * arrays;  // read + write per pass
      int passes = (int)std::max<size_t>(1, ((size_t)256 << 20) / pass_bytes);
      size_t bytes = pass_bytes * passes;                // per launch
      auto launch = [&]() {
        if (kern == 0) copy_k<<<blocks, threads>>>(a, b, n, passes);
        else triad_k<<<blocks, threads>>>(a, b, c, 3.0f, n, passes);
      };
      for (int w = 0; w < 5; ++w) launch();           // warm-up, also makes the set resident
      CK(cudaDeviceSynchronize());
      // Calibrate launches per sample so one sample takes about 2 ms.
      CK(cudaEventRecord(e0)); for (int r = 0; r < 10; ++r) launch(); CK(cudaEventRecord(e1));
      CK(cudaEventSynchronize(e1)); float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1));
      int reps = std::max(1, (int)(2.0 / (ms / 10.0)));
      std::vector<double> gbps;
      double t0 = now_epoch();
      while ((int)gbps.size() < min_samples || now_epoch() - t0 < min_seconds) {
        CK(cudaEventRecord(e0)); for (int r = 0; r < reps; ++r) launch(); CK(cudaEventRecord(e1));
        CK(cudaEventSynchronize(e1)); CK(cudaEventElapsedTime(&ms, e0, e1));
        gbps.push_back((double)bytes * reps / (ms * 1e-3) / 1e9);
      }
      double t1 = now_epoch();
      CK(cudaGetLastError());
      std::sort(gbps.begin(), gbps.end());
      size_t m = gbps.size();
      printf("%s,%zu,%zu,%d,%zu,%.2f,%.2f,%.2f,%.4f,%.4f\n", kern == 0 ? "copy" : "triad", ws, bytes, reps, m,
             gbps[m / 2], gbps[m / 100], gbps[(m * 99) / 100], t0, t1);
      fflush(stdout);
    }
  }
  return 0;
}
