/*
 * test_vectors.cu -- All verified test vectors for sigma_primitives
 *
 * Every test here was verified on RTX 3090 (sm_86, CUDA 12.6).
 * All must pass before any PR is merged.
 */

#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include "../include/sigma_primitives.cuh"

using namespace sigma;

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, name) do { \
    if (cond) { g_pass++; printf("  PASS: %s\n", name); } \
    else { g_fail++; printf("  FAIL: %s\n", name); } \
} while(0)

#define CHECK_FLOAT(got, expected, tol, name) do { \
    float _g = (got), _e = (expected); \
    bool ok = fabsf(_g - _e) <= (tol); \
    if (ok) { g_pass++; printf("  PASS: %s (got %.10g)\n", name, _g); } \
    else { g_fail++; printf("  FAIL: %s (got %.10g, expected %.10g, tol %.2e)\n", name, _g, _e, (float)(tol)); } \
} while(0)

// ---- twoSum tests ----
void test_twoSum() {
    printf("\n--- twoSum ---\n");

    float s, e;
    twoSum(1.0f, powf(2.0f, -24.0f), &s, &e);
    CHECK_FLOAT(s, 1.0f, 0.0f, "twoSum(1.0, 2^-24): s == 1.0");
    CHECK_FLOAT(e, 5.960464e-08f, 1e-14f, "twoSum(1.0, 2^-24): e == 5.96e-08");

    // s + e must recover exact value
    double exact = 1.0 + pow(2.0, -24.0);
    double recovered = (double)s + (double)e;
    CHECK(recovered == exact, "twoSum(1.0, 2^-24): s+e recovers exact value");
}

// ---- twoProduct tests ----
void test_twoProduct() {
    printf("\n--- twoProduct ---\n");

    float p, e;
    twoProduct(1.1f, 1.1f, &p, &e);
    CHECK_FLOAT(p, 1.2100000381f, 1e-7f, "twoProduct(1.1, 1.1): p ~= 1.21");
    CHECK(fabsf(e - 1.430511e-08f) < 1e-12f, "twoProduct(1.1, 1.1): e ~= 1.43e-08");

    // p + e must recover exact value
    double exact = (double)1.1f * (double)1.1f;
    double recovered = (double)p + (double)e;
    CHECK(recovered == exact, "twoProduct(1.1, 1.1): p+e recovers exact value");
}

// ---- sigma_add tests ----
void test_sigma_add() {
    printf("\n--- sigma_add ---\n");

    // Fixed point: sigma_add(0.5, 0.5) = 0.5 + 0.5 - 2*0.5*0.5 = 0.5
    SigmaVal a = {0.5f, 0.0f};
    SigmaVal b = {0.5f, 0.0f};
    SigmaVal res = sigma_add(a, b);
    CHECK_FLOAT(res.h, 0.5f, 1e-7f, "sigma_add(0.5, 0.5): h == 0.5 (fixed point)");
    CHECK(fabsf(res.r) < 1e-7f, "sigma_add(0.5, 0.5): r ~= 0.0");

    // Identity: sigma_add(0.0, 1.0) = 0 + 1 - 0 = 1.0
    SigmaVal z = {0.0f, 0.0f};
    SigmaVal one = {1.0f, 0.0f};
    res = sigma_add(z, one);
    CHECK_FLOAT(res.h, 1.0f, 1e-7f, "sigma_add(0.0, 1.0): h == 1.0 (identity)");
    CHECK(fabsf(res.r) < 1e-7f, "sigma_add(0.0, 1.0): r ~= 0.0");
}

// ---- sigma_double tests ----
void test_sigma_double() {
    printf("\n--- sigma_double ---\n");

    // sigma_double(0.25) = 4*0.25*0.75 = 0.75
    SigmaVal a = {0.25f, 0.0f};
    SigmaVal res = sigma_double(a);
    CHECK_FLOAT(res.h, 0.75f, 1e-6f, "sigma_double(0.25): h == 0.75");
    CHECK(fabsf(res.r) < 1e-6f, "sigma_double(0.25): r ~= 0.0");

    // sigma_double(0.5) = 4*0.5*0.5 = 1.0
    a = {0.5f, 0.0f};
    res = sigma_double(a);
    CHECK_FLOAT(res.h, 1.0f, 1e-7f, "sigma_double(0.5): h == 1.0");
    CHECK(fabsf(res.r) < 1e-7f, "sigma_double(0.5): r ~= 0.0");

    // sigma_double(0.0) = 0.0 (fixed point)
    a = {0.0f, 0.0f};
    res = sigma_double(a);
    CHECK_FLOAT(res.h, 0.0f, 0.0f, "sigma_double(0.0): h == 0.0 (fixed point)");
    CHECK(res.r == 0.0f, "sigma_double(0.0): r == 0.0");
}

// ---- sigma_mul tests ----
void test_sigma_mul() {
    printf("\n--- sigma_mul ---\n");

    // sigma_mul(0.5, 0.5) = 2*(0.5)^2*(0.5)^2 = 2*0.0625 = 0.125
    SigmaVal a = {0.5f, 0.0f};
    SigmaVal b = {0.5f, 0.0f};
    SigmaVal res = sigma_mul(a, b);
    CHECK_FLOAT(res.h, 0.125f, 1e-7f, "sigma_mul(0.5, 0.5): h == 0.125");
    CHECK(fabsf(res.r) < 1e-7f, "sigma_mul(0.5, 0.5): r ~= 0.0");
}

// ---- Catastrophic cancellation test ----
void test_cancellation() {
    printf("\n--- Catastrophic Cancellation ---\n");

    float eps = powf(2.0f, -24.0f);

    // Naive: (1.0 + eps) - 1.0 = 0.0 (catastrophic cancellation)
    float naive = (1.0f + eps) - 1.0f;
    CHECK(naive == 0.0f, "naive (1+2^-24)-1 == 0.0 (cancellation occurs)");

    // Compensated: recover the eps
    float s, e;
    twoSum(1.0f, eps, &s, &e);
    // s = 1.0, e = eps. Now subtract 1.0:
    float s2, e2;
    twoSum(s, -1.0f, &s2, &e2);
    float compensated = s2 + e2 + e;
    CHECK_FLOAT(compensated, eps, 1e-14f, "compensated recovers 5.96e-08");
}

// ---- Compensated accumulation test ----
void test_accumulation() {
    printf("\n--- Compensated Accumulation ---\n");

    const int N = 1024;
    float vals[N];
    float fl_third = 1.0f / 3.0f;
    for (int i = 0; i < N; i++) vals[i] = fl_third;

    // Naive sum
    float naive = 0.0f;
    for (int i = 0; i < N; i++) naive += vals[i];

    // Compensated sum
    SigmaVal comp = compensated_sum(vals, N);
    double comp_val = sigma_recover_d(comp);

    // Reference: 1024 * fl(1/3) computed in double
    double ref = (double)fl_third * 1024.0;

    double naive_err = fabs((double)naive - ref);
    double comp_err = fabs(comp_val - ref);

    printf("  naive_err = %.6e, comp_err = %.6e\n", naive_err, comp_err);
    CHECK(comp_err < 1e-6, "compensated accumulation error ~= 0");
    CHECK(naive_err > 1e-4, "naive accumulation error ~= 1e-3");
    CHECK(comp_err < naive_err * 0.01, "compensated >> naive accuracy");
}

// ---- Haversine bounds test ----
void test_haversine_bounds() {
    printf("\n--- Haversine Bounds ---\n");

    // Test many random-ish values
    float test_vals[] = {0.0f, 0.1f, 0.25f, 0.5f, 0.75f, 0.9f, 1.0f,
                         -0.5f, 1.5f, 100.0f, -100.0f};  // out-of-range values too
    int n = sizeof(test_vals) / sizeof(float);

    bool all_bounded = true;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            float d = haversine_dist(test_vals[i], test_vals[j]);
            if (d < -1e-7f || d > 1.0f + 1e-7f) {
                printf("  OUT OF BOUNDS: haversine_dist(%g, %g) = %g\n",
                       test_vals[i], test_vals[j], d);
                all_bounded = false;
            }
        }
    }
    CHECK(all_bounded, "all haversine_dist outputs in [0, 1]");

    // Multi-dim test
    float q[] = {0.1f, 0.5f, 0.9f, 0.3f};
    float k[] = {0.4f, 0.2f, 0.7f, 0.8f};
    float score = haversine_score(q, k, 4);
    CHECK(score >= 0.0f && score <= 1.0f, "haversine_score in [0, 1]");
    printf("  haversine_score = %g\n", score);
}

// ---- Determinism test ----
void test_determinism() {
    printf("\n--- Determinism ---\n");

    const int RUNS = 5;
    const int ITERS = 16;
    float results_h[RUNS];
    float results_r[RUNS];

    for (int run = 0; run < RUNS; run++) {
        SigmaVal v = {0.3f, 0.0f};
        for (int i = 0; i < ITERS; i++) {
            v = sigma_double(v);
        }
        results_h[run] = v.h;
        results_r[run] = v.r;
    }

    bool all_identical = true;
    unsigned int ref_h, ref_r;
    memcpy(&ref_h, &results_h[0], sizeof(float));
    memcpy(&ref_r, &results_r[0], sizeof(float));

    for (int run = 1; run < RUNS; run++) {
        unsigned int cur_h, cur_r;
        memcpy(&cur_h, &results_h[run], sizeof(float));
        memcpy(&cur_r, &results_r[run], sizeof(float));
        if (cur_h != ref_h || cur_r != ref_r) {
            all_identical = false;
            printf("  Run %d differs: h=0x%08x r=0x%08x vs h=0x%08x r=0x%08x\n",
                   run, cur_h, cur_r, ref_h, ref_r);
        }
    }
    CHECK(all_identical, "5 runs of 16 chained sigma_double from h=0.3: bit-identical");
}

// ---- sigma_check utility test ----
void test_sigma_check() {
    printf("\n--- sigma_check ---\n");

    SigmaVal good = {1.0f, 0.0f};
    CHECK(sigma_check(good), "sigma_check({1.0, 0.0}) passes");

    SigmaVal zero = {0.0f, 0.0f};
    CHECK(sigma_check(zero), "sigma_check({0.0, 0.0}) passes");

    // After a valid 2Sum the invariant should hold
    float s, e;
    twoSum(1.0f, powf(2.0f, -24.0f), &s, &e);
    SigmaVal from_twosum = {s, e};
    CHECK(sigma_check(from_twosum), "sigma_check on twoSum result passes");
}

int main() {
    printf("=== sigma_primitives test vectors ===\n");

    test_twoSum();
    test_twoProduct();
    test_sigma_add();
    test_sigma_double();
    test_sigma_mul();
    test_cancellation();
    test_accumulation();
    test_haversine_bounds();
    test_determinism();
    test_sigma_check();

    printf("\n=== Results: %d passed, %d failed ===\n", g_pass, g_fail);

    return g_fail > 0 ? 1 : 0;
}
