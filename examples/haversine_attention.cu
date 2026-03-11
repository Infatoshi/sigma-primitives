/*
 * haversine_attention.cu -- Haversine attention scores: bounded [0,1] without scaling
 */

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include "../include/sigma_primitives.cuh"

using namespace sigma;

__global__ void attention_kernel(const float* Q, const float* K,
                                 float* dot_scores, float* hav_scores,
                                 int N, int D) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    // Standard dot-product score (unbounded)
    float dot = 0.0f;
    for (int d = 0; d < D; d++)
        dot += Q[i * D + d] * K[i * D + d];
    dot_scores[i] = dot;

    // Haversine score (bounded [0,1], no scaling needed)
    hav_scores[i] = haversine_score(&Q[i * D], &K[i * D], D);
}

int main() {
    const int N = 512;
    const int D = 64;

    printf("=== Haversine Attention Example ===\n");
    printf("N=%d queries, D=%d dimensions\n\n", N, D);

    // Generate random Q, K in [0, 1]
    srand(42);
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
    attention_kernel<<<blocks, threads>>>(d_Q, d_K, d_dot, d_hav, N, D);
    cudaDeviceSynchronize();

    float* h_dot = (float*)malloc(N * sizeof(float));
    float* h_hav = (float*)malloc(N * sizeof(float));
    cudaMemcpy(h_dot, d_dot, N * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_hav, d_hav, N * sizeof(float), cudaMemcpyDeviceToHost);

    // Statistics
    float dot_min = h_dot[0], dot_max = h_dot[0];
    float hav_min = h_hav[0], hav_max = h_hav[0];
    for (int i = 1; i < N; i++) {
        if (h_dot[i] < dot_min) dot_min = h_dot[i];
        if (h_dot[i] > dot_max) dot_max = h_dot[i];
        if (h_hav[i] < hav_min) hav_min = h_hav[i];
        if (h_hav[i] > hav_max) hav_max = h_hav[i];
    }

    printf("Dot-product scores:\n");
    printf("  min = %.4f, max = %.4f  (unbounded, needs scaling)\n\n", dot_min, dot_max);

    printf("Haversine scores:\n");
    printf("  min = %.6f, max = %.6f  (bounded [0,1], no scaling needed)\n\n", hav_min, hav_max);

    // Verify bounds
    bool all_bounded = true;
    for (int i = 0; i < N; i++) {
        if (h_hav[i] < -1e-6f || h_hav[i] > 1.0f + 1e-6f) {
            all_bounded = false;
            break;
        }
    }
    printf("All haversine scores in [0,1]: %s\n", all_bounded ? "YES" : "NO");

    free(h_Q); free(h_K); free(h_dot); free(h_hav);
    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_dot); cudaFree(d_hav);

    return 0;
}
