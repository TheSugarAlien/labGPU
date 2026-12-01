# Budowanie:  make            → build/vector_add, build/hello
#             make bench      → pełny benchmark + wykresy (results/)
#             make demo       → interaktywne demo na prezentację
#             make ARCH=sm_89 → kompilacja pod konkretną architekturę zamiast native

NVCC  ?= nvcc
CXX   ?= g++
ARCH  ?= native
BUILD := build

# CPU: -O3 -march=native → wektoryzacja AVX; -ffp-contract=fast → FMA jak na GPU
CXXFLAGS  := -O3 -march=native -ffp-contract=fast -fopenmp -std=c++17 -Wall -Wextra
NVCCFLAGS := -O3 -arch=$(ARCH) -std=c++17
LDLIBS    := -Xcompiler -fopenmp -lgomp

all: $(BUILD)/vector_add $(BUILD)/hello

$(BUILD)/cpu.o: src/cpu.cpp src/cpu.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD)/vector_add: src/vector_add.cu src/cpu.h $(BUILD)/cpu.o | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $< $(BUILD)/cpu.o -o $@ $(LDLIBS)

$(BUILD)/hello: src/hello.cu | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $< -o $@

$(BUILD):
	mkdir -p $@

bench: all
	./scripts/run_bench.sh

demo: all
	./scripts/demo.sh

clean:
	rm -rf $(BUILD)

.PHONY: all bench demo clean
