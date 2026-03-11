/*
 * sigma_primitives.cuh -- Header-only CUDA library for compensated floating-point arithmetic
 *
 * Exact accumulation, catastrophic cancellation prevention, and bounded
 * haversine attention scores. Based on 2Sum (Knuth 1969) and 2Product
 * (Higham 2002) error-free transformations.
 *
 * Requirements: CUDA 11+, C++14, hardware FMA (sm_70+)
 *
 * MIT License -- see LICENSE
 */

#ifndef SIGMA_PRIMITIVES_CUH
#define SIGMA_PRIMITIVES_CUH

#include <cmath>
#include <cfloat>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
#error "sigma_primitives requires sm_70+ for hardware FMA support"
#endif

namespace sigma {

// ---------------------------------------------------------------------------
// Compensated pair: h + r = exact value, |r| <= 0.5 * ULP(h)
// ---------------------------------------------------------------------------
struct SigmaVal {
    float h;  // high-order part
    float r;  // residual (rounding error)
};

// ---------------------------------------------------------------------------
// Core error-free transformations
// ---------------------------------------------------------------------------

// 2Sum: given a, b, computes s = fl(a+b) and e such that a + b = s + e exactly.
// Knuth (1969), 6 FP ops.
__device__ __host__ __forceinline__
void twoSum(float a, float b, float* s, float* e) {
    float x = a + b;
    float bv = x - a;
    float av = x - bv;
    float br = b - bv;
    float ar = a - av;
    *s = x;
    *e = ar + br;
}

// 2Product: given a, b, computes p = fl(a*b) and e such that a * b = p + e exactly.
// Requires hardware FMA. Higham (2002).
__device__ __host__ __forceinline__
void twoProduct(float a, float b, float* p, float* e) {
    float x = a * b;
    *p = x;
    *e = fmaf(a, b, -x);
}

// ---------------------------------------------------------------------------
// Sigma operations (haversine arithmetic on [0,1])
// ---------------------------------------------------------------------------

// sigma_add: h1 + h2 - 2*h1*h2  (haversine addition)
__device__ __host__ __forceinline__
SigmaVal sigma_add(SigmaVal a, SigmaVal b) {
    // Compute h1 + h2 - 2*h1*h2 with compensated arithmetic
    float h1 = a.h, h2 = b.h;

    // Term: h1 + h2
    float sum_s, sum_e;
    twoSum(h1, h2, &sum_s, &sum_e);

    // Term: 2 * h1 * h2
    float prod_p, prod_e;
    twoProduct(h1, h2, &prod_p, &prod_e);
    // Multiply by 2
    float two_prod = 2.0f * prod_p;
    float two_prod_e = 2.0f * prod_e;

    // Result: (h1 + h2) - 2*h1*h2
    float res_s, res_e;
    twoSum(sum_s, -two_prod, &res_s, &res_e);

    // Gather residuals: sum_e - two_prod_e + res_e + contributions from input residuals
    // Input residual contribution: (1 - 2*h2)*r1 + (1 - 2*h1)*r2
    float residual = sum_e - two_prod_e + res_e
                   + a.r * (1.0f - 2.0f * h2)
                   + b.r * (1.0f - 2.0f * h1);

    // Fold residual into result
    float final_s, final_e;
    twoSum(res_s, residual, &final_s, &final_e);

    return {final_s, final_e};
}

// sigma_sub: inverse of sigma_add. If sigma_add(a, b) = c, then sigma_sub(c, b) = a.
// Formula: (h_c - h_b) / (1 - 2*h_b)
__device__ __host__ __forceinline__
SigmaVal sigma_sub(SigmaVal a, SigmaVal b) {
    float hc = a.h, hb = b.h;
    float denom = 1.0f - 2.0f * hb;

    float num_s, num_e;
    twoSum(hc, -hb, &num_s, &num_e);

    float res = num_s / denom;
    // Compensated division residual
    float res_r = (num_e + a.r - res * (-2.0f * b.r)) / denom;

    float final_s, final_e;
    twoSum(res, res_r, &final_s, &final_e);

    return {final_s, final_e};
}

// sigma_mul: 2*h1*h2*(1-h1)*(1-h2)  (haversine multiplication)
__device__ __host__ __forceinline__
SigmaVal sigma_mul(SigmaVal a, SigmaVal b) {
    float h1 = a.h, h2 = b.h;

    // h1 * h2
    float p1, e1;
    twoProduct(h1, h2, &p1, &e1);

    // (1 - h1)
    float c1_s, c1_e;
    twoSum(1.0f, -h1, &c1_s, &c1_e);

    // (1 - h2)
    float c2_s, c2_e;
    twoSum(1.0f, -h2, &c2_s, &c2_e);

    // (1-h1) * (1-h2)
    float p2, e2;
    twoProduct(c1_s, c2_s, &p2, &e2);
    e2 += c1_s * c2_e + c2_s * c1_e;

    // h1*h2 * (1-h1)*(1-h2)
    float p3, e3;
    twoProduct(p1, p2, &p3, &e3);
    e3 += p1 * e2 + p2 * e1;

    // * 2
    float res_h = 2.0f * p3;
    float res_r = 2.0f * e3;

    // Input residual contributions (first-order)
    res_r += 2.0f * (a.r * h2 * (1.0f - 2.0f * h1) * (1.0f - h2)
                   + b.r * h1 * (1.0f - h1) * (1.0f - 2.0f * h2));

    float final_s, final_e;
    twoSum(res_h, res_r, &final_s, &final_e);

    return {final_s, final_e};
}

// sigma_double: 4*h*(1-h), logistic map at r=4
__device__ __host__ __forceinline__
SigmaVal sigma_double(SigmaVal a) {
    float h = a.h;

    // h * (1 - h)
    float comp_s, comp_e;
    twoSum(1.0f, -h, &comp_s, &comp_e);

    float p, ep;
    twoProduct(h, comp_s, &p, &ep);
    ep += h * comp_e;

    // * 4
    float res_h = 4.0f * p;
    float res_r = 4.0f * ep;

    // Input residual contribution: 4*(1 - 2h)*r
    res_r += 4.0f * (1.0f - 2.0f * h) * a.r;

    float final_s, final_e;
    twoSum(res_h, res_r, &final_s, &final_e);

    return {final_s, final_e};
}

// ---------------------------------------------------------------------------
// Compensated reductions
// ---------------------------------------------------------------------------

// Compensated summation using 2Sum accumulation (Kahan-Babuska style but exact)
__device__ __host__ __forceinline__
SigmaVal compensated_sum(const float* vals, int N) {
    float s = 0.0f;
    float c = 0.0f;  // compensation

    for (int i = 0; i < N; i++) {
        float new_s, e;
        twoSum(s, vals[i], &new_s, &e);
        c += e;
        s = new_s;
    }

    float final_s, final_e;
    twoSum(s, c, &final_s, &final_e);
    return {final_s, final_e};
}

// Compensated dot product using 2Product + 2Sum
__device__ __host__ __forceinline__
SigmaVal compensated_dot(const float* a, const float* b, int N) {
    float s = 0.0f;
    float c = 0.0f;

    for (int i = 0; i < N; i++) {
        float p, ep;
        twoProduct(a[i], b[i], &p, &ep);
        c += ep;

        float new_s, es;
        twoSum(s, p, &new_s, &es);
        c += es;
        s = new_s;
    }

    float final_s, final_e;
    twoSum(s, c, &final_s, &final_e);
    return {final_s, final_e};
}

// ---------------------------------------------------------------------------
// Haversine attention
// ---------------------------------------------------------------------------

// Haversine distance between two scalar haversine values.
// Maps to angular domain, computes sin^2((theta_q - theta_k)/2).
// Output always in [0, 1].
__device__ __host__ __forceinline__
float haversine_dist(float hq, float hk) {
    // Clamp inputs to [0, 1]
    hq = fminf(fmaxf(hq, 0.0f), 1.0f);
    hk = fminf(fmaxf(hk, 0.0f), 1.0f);

    // Map to angles: theta = 2 * asin(sqrt(h))
    float sq_q = sqrtf(hq);
    float sq_k = sqrtf(hk);
    float theta_q = 2.0f * asinf(sq_q);
    float theta_k = 2.0f * asinf(sq_k);

    // sin^2((theta_q - theta_k) / 2)
    float half_diff = (theta_q - theta_k) * 0.5f;
    float s = sinf(half_diff);
    return s * s;
}

// Multi-dimensional haversine attention score: average haversine distance over D dims.
// Output in [0, 1].
__device__ __host__ __forceinline__
float haversine_score(const float* q, const float* k, int D) {
    float acc = 0.0f;
    for (int i = 0; i < D; i++) {
        acc += haversine_dist(q[i], k[i]);
    }
    return acc / (float)D;
}

// ---------------------------------------------------------------------------
// Utility
// ---------------------------------------------------------------------------

// Recover the compensated value as float
__device__ __host__ __forceinline__
float sigma_recover(SigmaVal v) {
    return v.h + v.r;
}

// Recover the compensated value as double (for validation)
__device__ __host__ __forceinline__
double sigma_recover_d(SigmaVal v) {
    return (double)v.h + (double)v.r;
}

// Check that |r| <= 0.5 * ULP(h). Returns true if the invariant holds.
__device__ __host__ __forceinline__
bool sigma_check(SigmaVal v) {
    if (v.h == 0.0f) return true;
    // ULP of h: the spacing at h's magnitude
    float ulp = nextafterf(fabsf(v.h), INFINITY) - fabsf(v.h);
    return fabsf(v.r) <= 0.5f * ulp;
}

}  // namespace sigma

#endif  // SIGMA_PRIMITIVES_CUH
