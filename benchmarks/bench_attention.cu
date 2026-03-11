/*
 * bench_attention.cu -- Benchmark: haversine attention vs naive dot-product attention
 */

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include "../include/sigma_primitives.cuh"

using namespace sigma;

__global__ void dot_attention_kernel(const float* Q, const float* K,
                                     float* scores, int N, int D) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    float dot = 0.0f;
    for (int d = 0; d < D; d++) {
        dot += Q[i * D + d] * K[i * D + d];
    }
    scores[i] = dot;
}

__global__ void haversine_attention_kernel(const float* Q, const float* K,
                                           float* scores, int N, int D) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    scores[i] = haversine_score(&Q[i * D], &K[i * D], D);
}

int main() {
    const int N = 1024;
    const int D_values[] = {16, 64, 128, 256};
    const int num_D = sizeof(D_values) / sizeof(int);

    printf("Haversine vs dot-product attention (N=%d)\n", N);
    printf("%-6s  %-12s  %-12s  %-12s  %-12s  %-12s  %-12s\n",
           "D", "Dot min", "Dot max", "Hav min", "Hav max", "Dot(us)", "Hav(us)");
    printf("------------------------------------------------------------------------"
           "----------\n");

    srand(42);

    for (int di = 0; di < num_D; di++) {
        int D = D_values[di];

        float* h_Q = (float*)malloc(N * D * sizeof(float));
        float* h_K = (float*)malloc(N * D * sizeof(float));
        for (int i = 0; i < N * D; i++) {
            h_Q[i] = (float)rand() / RAND_MAX;
            h_K[i] = (float)rand() / RAND_MAX;
        }

        float *d_Q, *d_K, *d_dot, *d_hav;
        cudaMalloc(&d_Q, N * D * sizeof(float));
        cudaMalloc(&d_K, N * D * sizeof(float));
        cudaMalloc(&d_dot, N * sizeof(float));
        cudaMalloc(&d_hav, N * sizeof(float));
        cudaMemcpy(d_Q, h_Q, N * D * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_K, h_K, N * D * sizeof(float), cudaMemcpyHostToDevice);

        int threads = 256;
        int blocks = (N + threads - 1) / threads;

        // Warm up
        dot_attention_kernel<<<blocks, threads>>>(d_Q, d_K, d_dot, N, D);
        haversine_attention_kernel<<<blocks, threads>>>(d_Q, d_K, d_hav, N, D);
        cudaDeviceSynchronize();

        // Benchmark
        const int ITERS = 100;
        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);

        cudaEventRecord(start);
        for (int i = 0; i < ITERS; i++)
            dot_attention_kernel<<<blocks, threads>>>(d_Q, d_K, d_dot, N, D);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        float dot_ms;
        cudaEventElapsedTime(&dot_ms, start, stop);

        cudaEventRecord(start);
        for (int i = 0; i < ITERS; i++)
            haversine_attention_kernel<<<blocks, threads>>>(d_Q, d_K, d_hav, N, D);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        float hav_ms;
        cudaEventElapsedTime(&hav_ms, start, stop);

        // Read back
        float* h_dot = (float*)malloc(N * sizeof(float));
        float* h_hav = (float*)malloc(N * sizeof(float));
        cudaMemcpy(h_dot, d_dot, N * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_hav, d_hav, N * sizeof(float), cudaMemcpyDeviceToHost);

        float dot_min = h_dot[0], dot_max = h_dot[0];
        float hav_min = h_hav[0], hav_max = h_hav[0];
        for (int i = 1; i < N; i++) {
            if (h_dot[i] < dot_min) dot_min = h_dot[i];
            if (h_dot[i] > dot_max) dot_max = h_dot[i];
            if (h_hav[i] < hav_min) hav_min = h_hav[i];
            if (h_hav[i] > hav_max) hav_max = h_hav[i];
        }

        printf("%-6d  %-12.4f  %-12.4f  %-12.6f  %-12.6f  %-12.1f  %-12.1f\n",
               D, dot_min, dot_max, hav_min, hav_max,
               (dot_ms / ITERS) * 1000.0f,
               (hav_ms / ITERS) * 1000.0f);

        free(h_Q); free(h_K); free(h_dot); free(h_hav);
        cudaFree(d_Q); cudaFree(d_K); cudaFree(d_dot); cudaFree(d_hav);
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
    }

    return 0;
}
