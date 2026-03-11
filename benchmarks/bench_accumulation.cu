/*
 * bench_accumulation.cu -- Benchmark: compensated vs naive accumulation
 */

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <chrono>
#include "../include/sigma_primitives.cuh"

using namespace sigma;

__global__ void naive_sum_kernel(const float* vals, int N, float* result) {
    float s = 0.0f;
    for (int i = 0; i < N; i++) s += vals[i];
    *result = s;
}

__global__ void compensated_sum_kernel(const float* vals, int N, float* result_h, float* result_r) {
    SigmaVal res = compensated_sum(vals, N);
    *result_h = res.h;
    *result_r = res.r;
}

int main() {
    const int sizes[] = {256, 1024, 4096, 16384, 65536};
    const int num_sizes = sizeof(sizes) / sizeof(int);

    printf("%-10s  %-14s  %-14s  %-10s  %-10s\n",
           "N", "Naive Error", "Comp Error", "Naive(us)", "Comp(us)");
    printf("-------------------------------------------------------------------\n");

    for (int si = 0; si < num_sizes; si++) {
        int N = sizes[si];
        float fl_third = 1.0f / 3.0f;

        // Allocate
        float* d_vals;
        float* d_naive;
        float* d_comp_h;
        float* d_comp_r;
        cudaMalloc(&d_vals, N * sizeof(float));
        cudaMalloc(&d_naive, sizeof(float));
        cudaMalloc(&d_comp_h, sizeof(float));
        cudaMalloc(&d_comp_r, sizeof(float));

        // Fill with fl(1/3)
        float* h_vals = (float*)malloc(N * sizeof(float));
        for (int i = 0; i < N; i++) h_vals[i] = fl_third;
        cudaMemcpy(d_vals, h_vals, N * sizeof(float), cudaMemcpyHostToDevice);

        // Reference
        double ref = (double)fl_third * N;

        // Warm up
        naive_sum_kernel<<<1,1>>>(d_vals, N, d_naive);
        compensated_sum_kernel<<<1,1>>>(d_vals, N, d_comp_h, d_comp_r);
        cudaDeviceSynchronize();

        // Benchmark naive
        const int ITERS = 100;
        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);

        cudaEventRecord(start);
        for (int i = 0; i < ITERS; i++)
            naive_sum_kernel<<<1,1>>>(d_vals, N, d_naive);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        float naive_ms;
        cudaEventElapsedTime(&naive_ms, start, stop);

        // Benchmark compensated
        cudaEventRecord(start);
        for (int i = 0; i < ITERS; i++)
            compensated_sum_kernel<<<1,1>>>(d_vals, N, d_comp_h, d_comp_r);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        float comp_ms;
        cudaEventElapsedTime(&comp_ms, start, stop);

        // Read results
        float h_naive, h_comp_h, h_comp_r;
        cudaMemcpy(&h_naive, d_naive, sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(&h_comp_h, d_comp_h, sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(&h_comp_r, d_comp_r, sizeof(float), cudaMemcpyDeviceToHost);

        double naive_err = fabs((double)h_naive - ref);
        double comp_err = fabs((double)h_comp_h + (double)h_comp_r - ref);

        printf("%-10d  %-14.6e  %-14.6e  %-10.1f  %-10.1f\n",
               N, naive_err, comp_err,
               (naive_ms / ITERS) * 1000.0f,
               (comp_ms / ITERS) * 1000.0f);

        cudaFree(d_vals);
        cudaFree(d_naive);
        cudaFree(d_comp_h);
        cudaFree(d_comp_r);
        free(h_vals);
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
    }

    return 0;
}
