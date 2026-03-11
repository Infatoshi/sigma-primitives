# sigma-primitives

Header-only CUDA library for compensated floating-point arithmetic -- exact accumulation, catastrophic cancellation prevention, and bounded haversine attention scores.

## Why this exists

When a GPU computes `1.0f + 5.96e-08f`, the result rounds to `1.0f`. The `5.96e-08` is silently discarded. Subtract `1.0f` back out and you get `0.0` -- not `5.96e-08`. This is catastrophic cancellation, and it happens constantly in long reduction chains, attention score computation, and distributed training aggregation.

```cpp
float eps = powf(2.0f, -24.0f);  // 5.96e-08
float result = (1.0f + eps) - 1.0f;
// result == 0.0  <-- total information loss
```

The rounding error discarded by `a + b` is itself exactly computable in 6 FP ops (Knuth 1969). The multiplication equivalent uses hardware FMA (Higham 2002). This library captures those errors.

**2Sum** returns both the rounded sum `s` and the exact error `e`, such that `a + b = s + e` with no approximation. **2Product** does the same for multiplication via FMA. By carrying a compensated pair `(h, r)` where `h + r` equals the exact value, you get double the effective precision at the cost of a few extra FP ops -- not a different data type, not software emulation, just the error your hardware already computed and threw away.

## Install

Copy the header into your project:

```bash
cp include/sigma_primitives.cuh /your/project/include/
```

Then include it:

```cpp
#include "sigma_primitives.cuh"
using namespace sigma;
```

No build system, no dependencies beyond CUDA.

## Requirements

- CUDA 11+
- C++14
- Hardware FMA: sm_70+ (Volta, Turing, Ampere, Hopper, ...)
- The header enforces `sm_70` minimum at compile time

## Use cases

### 1. Long accumulation chains

Naive summation of 1024 copies of `fl(1/3)` drifts by `~1e-3`. Compensated summation has zero error relative to the double-precision reference.

```cpp
#include "sigma_primitives.cuh"
using namespace sigma;

float vals[1024];
for (int i = 0; i < 1024; i++) vals[i] = 1.0f / 3.0f;

SigmaVal result = compensated_sum(vals, 1024);
double exact = sigma_recover_d(result);  // error: 0.0
```

### 2. Attention without scaling tricks

Standard dot-product attention scores grow with dimension and need `1/sqrt(d)` scaling. Haversine attention scores are bounded in `[0, 1]` by construction.

```cpp
float q[64], k[64];  // values in [0, 1]
float score = haversine_score(q, k, 64);
// score is always in [0, 1], no scaling needed
```

On random inputs with D=64, dot-product scores range `[1.4, 200]` while haversine scores stay in `[0, 1]`.

### 3. Distributed training determinism

Compensated operations are deterministic: the same sequence of inputs always produces the same bit-identical output. Verified: 5 runs of 16 chained `sigma_double` from `h=0.3` produce identical bits every time.

```cpp
SigmaVal v = {0.3f, 0.0f};
for (int i = 0; i < 16; i++) v = sigma_double(v);
// v.h and v.r are bit-identical across runs
```

## API

### Core primitives

| Function | Description | Cost |
|----------|-------------|------|
| `twoSum(a, b, &s, &e)` | Error-free addition: `a + b = s + e` exactly | 6 FP ops |
| `twoProduct(a, b, &p, &e)` | Error-free multiplication via FMA: `a * b = p + e` exactly | 2 FP ops |

### Sigma operations (haversine arithmetic)

| Function | Formula | Description |
|----------|---------|-------------|
| `sigma_add(a, b)` | `h1 + h2 - 2*h1*h2` | Haversine addition |
| `sigma_sub(a, b)` | `(hc - hb) / (1 - 2*hb)` | Inverse of sigma_add |
| `sigma_mul(a, b)` | `2*h1*h2*(1-h1)*(1-h2)` | Haversine multiplication |
| `sigma_double(a)` | `4*h*(1-h)` | Logistic map at r=4 |

### Reductions

| Function | Description |
|----------|-------------|
| `compensated_sum(vals, N)` | Exact accumulation using 2Sum |
| `compensated_dot(a, b, N)` | Exact dot product using 2Product + 2Sum |

### Haversine attention

| Function | Description |
|----------|-------------|
| `haversine_dist(hq, hk)` | `sin^2((theta_q - theta_k)/2)`, output in [0,1] |
| `haversine_score(q, k, D)` | Average haversine distance over D dimensions |

### Utility

| Function | Description |
|----------|-------------|
| `sigma_recover(v)` | Returns `h + r` as float |
| `sigma_recover_d(v)` | Returns `h + r` as double (for validation) |
| `sigma_check(v)` | Asserts `\|r\| <= 0.5 * ULP(h)` |

All functions are `__device__ __host__ __forceinline__`.

## Performance

Compensated operations cost more FP ops than naive equivalents. This is a precision-for-throughput trade, not a net loss -- you get exact results where naive accumulation silently drifts.

| Operation | Naive FP ops | Compensated FP ops | Overhead |
|-----------|-------------|-------------------|----------|
| Addition (2Sum) | 1 | 6 | 6x |
| Multiplication (2Product) | 1 | 2 | 2x |
| N-element sum | N | ~6N | ~6x |
| N-element dot product | 2N | ~8N | ~4x |

The compensated kernels are memory-bound for large N, so the FP overhead is partially hidden by memory latency.

## Benchmarks (RTX 3090, sm_86, CUDA 12.6, driver 595.45.04)

Run benchmarks:

```bash
make benchmarks
./build/bench_accumulation
./build/bench_attention
./build/bench_cancellation
```

**Accumulation accuracy (1024 elements of fl(1/3)):**
- Naive error: ~1.01e-03
- Compensated error: 0.0

**Attention score ranges (D=64, N=1024, random [0,1] inputs):**
- Dot product: [1.4, 200] (unbounded)
- Haversine: [0, 1] (bounded by construction)

**Cancellation recovery:**
- `(1.0 + 2^-24) - 1.0`: naive = 0.0, compensated = 5.96e-08 (exact)

## Build

Requires `nvcc`. No CMake.

```bash
make all          # builds tests, benchmarks, examples
make tests        # builds test binary
make benchmarks   # builds benchmark binaries
make examples     # builds example binaries
make clean        # removes build/

# Run tests
./build/test_vectors

# Or use the script
chmod +x scripts/build_and_test.sh
./scripts/build_and_test.sh
```

Default target architecture: sm_86 (RTX 3090). Also compiles for sm_70 (Volta) for broader compatibility.

## What this is NOT

- **Not the full Sigma-Model architecture.** This library contains only the verified arithmetic primitives -- the compensated pair operations and haversine attention building blocks. No architectural claims beyond what was verified on hardware.
- **Not infinite precision.** A compensated pair `(h, r)` at FP32 gives roughly FP64-equivalent precision. At FP16 it gives roughly FP32-equivalent precision. The error term `r` is itself a float and has its own ULP.
- **Not a drop-in replacement for double.** The compensated pair is a building block. Integrating it into full training loops requires care.

## References

- D.E. Knuth, *The Art of Computer Programming*, Vol. 2, 1969. (2Sum algorithm)
- N.J. Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., SIAM, 2002. (Error-free transformations, compensated summation)
- T.J. Dekker, "A floating-point technique for extending the available precision," *Numerische Mathematik*, 1971.

## License

MIT. See [LICENSE](LICENSE).

## Contributing

1. Fork and create a feature branch
2. All test vectors must pass: `make tests && ./build/test_vectors`
3. Add test vectors for new functionality
4. Open a PR against `main`
