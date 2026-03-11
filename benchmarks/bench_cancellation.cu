/*
 * bench_cancellation.cu -- Benchmark: catastrophic cancellation recovery
 */

#include <cstdio>
#include <cmath>
#include "../include/sigma_primitives.cuh"

using namespace sigma;

__global__ void cancellation_test_kernel(float* naive_out, float* comp_out) {
    float eps = powf(2.0f, -24.0f);

    // Naive: (1.0 + eps) - 1.0
    float naive = (1.0f + eps) - 1.0f;
    *naive_out = naive;

    // Compensated
    float s, e;
    twoSum(1.0f, eps, &s, &e);
    float s2, e2;
    twoSum(s, -1.0f, &s2, &e2);
    *comp_out = s2 + e2 + e;
}

int main() {
    printf("=== Catastrophic Cancellation Benchmark ===\n\n");

    // Host-side test
    {
        float eps = powf(2.0f, -24.0f);
        float naive = (1.0f + eps) - 1.0f;

        float s, e;
        twoSum(1.0f, eps, &s, &e);
        float s2, e2;
        twoSum(s, -1.0f, &s2, &e2);
        float compensated = s2 + e2 + e;

        printf("Host-side:\n");
        printf("  eps          = %.10e\n", eps);
        printf("  naive result = %.10e  %s\n", naive, naive == 0.0f ? "(TOTAL LOSS)" : "");
        printf("  compensated  = %.10e  %s\n", compensated,
               fabsf(compensated - eps) < 1e-14f ? "(EXACT)" : "(ERROR)");
        printf("  relative err = %.2e\n\n",
               compensated != 0.0f ? fabsf(compensated - eps) / eps : 0.0);
    }

    // Device-side test
    {
        float *d_naive, *d_comp;
        cudaMalloc(&d_naive, sizeof(float));
        cudaMalloc(&d_comp, sizeof(float));

        cancellation_test_kernel<<<1,1>>>(d_naive, d_comp);
        cudaDeviceSynchronize();

        float h_naive, h_comp;
        cudaMemcpy(&h_naive, d_naive, sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(&h_comp, d_comp, sizeof(float), cudaMemcpyDeviceToHost);

        float eps = powf(2.0f, -24.0f);
        printf("Device-side:\n");
        printf("  naive result = %.10e  %s\n", h_naive, h_naive == 0.0f ? "(TOTAL LOSS)" : "");
        printf("  compensated  = %.10e  %s\n", h_comp,
               fabsf(h_comp - eps) < 1e-14f ? "(EXACT)" : "(ERROR)");

        cudaFree(d_naive);
        cudaFree(d_comp);
    }

    // Scaling test: varying epsilon magnitudes
    printf("\nScaling test (eps = 2^-k, k=1..30):\n");
    printf("%-6s  %-14s  %-14s  %-10s\n", "k", "Naive", "Compensated", "Recovery");
    printf("-----------------------------------------------------\n");

    for (int k = 1; k <= 30; k++) {
        float eps = powf(2.0f, -(float)k);
        float naive = (1.0f + eps) - 1.0f;

        float s, e;
        twoSum(1.0f, eps, &s, &e);
        float s2, e2;
        twoSum(s, -1.0f, &s2, &e2);
        float comp = s2 + e2 + e;

        const char* status = "OK";
        if (naive == 0.0f && fabsf(comp - eps) < 1e-30f) status = "RESCUED";
        else if (naive == 0.0f) status = "LOST";

        printf("%-6d  %-14.6e  %-14.6e  %-10s\n", k, naive, comp, status);
    }

    return 0;
}
