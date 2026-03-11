NVCC       := nvcc
CXXFLAGS   := -std=c++14 -O2
ARCH_FLAGS := -gencode arch=compute_70,code=sm_70 \
              -gencode arch=compute_86,code=sm_86
INCLUDES   := -Iinclude

BUILD_DIR  := build

# ---------- Targets ----------

.PHONY: all tests benchmarks examples clean

all: tests benchmarks examples

# Tests
tests: $(BUILD_DIR)/test_vectors

$(BUILD_DIR)/test_vectors: tests/test_vectors.cu include/sigma_primitives.cuh | $(BUILD_DIR)
	$(NVCC) $(CXXFLAGS) $(ARCH_FLAGS) $(INCLUDES) -o $@ $<

# Benchmarks
benchmarks: $(BUILD_DIR)/bench_accumulation $(BUILD_DIR)/bench_attention $(BUILD_DIR)/bench_cancellation

$(BUILD_DIR)/bench_accumulation: benchmarks/bench_accumulation.cu include/sigma_primitives.cuh | $(BUILD_DIR)
	$(NVCC) $(CXXFLAGS) $(ARCH_FLAGS) $(INCLUDES) -o $@ $<

$(BUILD_DIR)/bench_attention: benchmarks/bench_attention.cu include/sigma_primitives.cuh | $(BUILD_DIR)
	$(NVCC) $(CXXFLAGS) $(ARCH_FLAGS) $(INCLUDES) -o $@ $<

$(BUILD_DIR)/bench_cancellation: benchmarks/bench_cancellation.cu include/sigma_primitives.cuh | $(BUILD_DIR)
	$(NVCC) $(CXXFLAGS) $(ARCH_FLAGS) $(INCLUDES) -o $@ $<

# Examples
examples: $(BUILD_DIR)/basic_usage $(BUILD_DIR)/haversine_attention

$(BUILD_DIR)/basic_usage: examples/basic_usage.cu include/sigma_primitives.cuh | $(BUILD_DIR)
	$(NVCC) $(CXXFLAGS) $(ARCH_FLAGS) $(INCLUDES) -o $@ $<

$(BUILD_DIR)/haversine_attention: examples/haversine_attention.cu include/sigma_primitives.cuh | $(BUILD_DIR)
	$(NVCC) $(CXXFLAGS) $(ARCH_FLAGS) $(INCLUDES) -o $@ $<

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

clean:
	rm -rf $(BUILD_DIR)
