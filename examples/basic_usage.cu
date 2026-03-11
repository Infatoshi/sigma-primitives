/*
 * basic_usage.cu -- Getting started with sigma_primitives
 */

#include <cstdio>
#include <cmath>
#include "../include/sigma_primitives.cuh"

using namespace sigma;

int main() {
    printf("=== sigma_primitives basic usage ===\n\n");

    // 1. twoSum: capture the rounding error of addition
    {
        float s, e;
        twoSum(1.0f, powf(2.0f, -24.0f), &s, &e);
        printf("1. twoSum(1.0, 2^-24)\n");
        printf("   s = %.10f, e = %.10e\n", s, e);
        printf("   s + e recovers exact value: %s\n\n",
               (double)s + (double)e == 1.0 + pow(2.0, -24.0) ? "yes" : "no");
    }

    // 2. twoProduct: capture the rounding error of multiplication
    {
        float p, e;
        twoProduct(1.1f, 1.1f, &p, &e);
        printf("2. twoProduct(1.1, 1.1)\n");
        printf("   p = %.10f, e = %.10e\n", p, e);
        printf("   p + e recovers exact value: %s\n\n",
               (double)p + (double)e == (double)1.1f * (double)1.1f ? "yes" : "no");
    }

    // 3. Compensated accumulation: sum 1024 copies of fl(1/3)
    {
        const int N = 1024;
        float vals[N];
        float fl_third = 1.0f / 3.0f;
        for (int i = 0; i < N; i++) vals[i] = fl_third;

        // Naive
        float naive = 0.0f;
        for (int i = 0; i < N; i++) naive += vals[i];

        // Compensated
        SigmaVal comp = compensated_sum(vals, N);

        double ref = (double)fl_third * 1024.0;
        printf("3. Accumulation of 1024 * fl(1/3)\n");
        printf("   Reference (double): %.15f\n", ref);
        printf("   Naive sum:          %.15f  (error: %.6e)\n",
               (double)naive, fabs((double)naive - ref));
        printf("   Compensated sum:    %.15f  (error: %.6e)\n\n",
               sigma_recover_d(comp), fabs(sigma_recover_d(comp) - ref));
    }

    // 4. Catastrophic cancellation prevention
    {
        float eps = powf(2.0f, -24.0f);
        float naive = (1.0f + eps) - 1.0f;

        float s, e;
        twoSum(1.0f, eps, &s, &e);
        float s2, e2;
        twoSum(s, -1.0f, &s2, &e2);
        float compensated = s2 + e2 + e;

        printf("4. Catastrophic cancellation: (1.0 + 2^-24) - 1.0\n");
        printf("   Naive:       %.10e  (total loss!)\n", naive);
        printf("   Compensated: %.10e  (exact recovery)\n\n", compensated);
    }

    // 5. Sigma operations
    {
        printf("5. Sigma haversine operations\n");
        SigmaVal half = {0.5f, 0.0f};

        SigmaVal added = sigma_add(half, half);
        printf("   sigma_add(0.5, 0.5)    = %.6f  (fixed point)\n", sigma_recover(added));

        SigmaVal doubled = sigma_double({0.25f, 0.0f});
        printf("   sigma_double(0.25)      = %.6f  (0.75)\n", sigma_recover(doubled));

        SigmaVal multiplied = sigma_mul(half, half);
        printf("   sigma_mul(0.5, 0.5)    = %.6f  (0.125)\n", sigma_recover(multiplied));
    }

    return 0;
}
