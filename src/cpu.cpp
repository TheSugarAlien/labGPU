// cpu.cpp — implementacje CPU.
//
// Żeby porównanie z GPU było uczciwe, wersje CPU są kompilowane z -O3 -march=native
// (kompilator używa instrukcji wektorowych AVX), a wersje *_omp korzystają
// ze wszystkich rdzeni przez OpenMP.
#include "cpu.h"

#include <algorithm>
#ifdef _OPENMP
#include <omp.h>
#endif

using std::size_t;

void cpu_fill(float* a, float* b, size_t n) {
#pragma omp parallel for schedule(static)
    for (long long i = 0; i < (long long)n; ++i) {
        a[i] = (float)(i % 1000) * 0.001f;          // 0.000 … 0.999
        b[i] = (float)((i * 7) % 1000) * 0.002f;    // 0.000 … 1.998
    }
}

// ---------------------------------------------------------------- dodawanie
void cpu_add(const float* __restrict a, const float* __restrict b, float* __restrict c, size_t n) {
    for (size_t i = 0; i < n; ++i) c[i] = a[i] + b[i];
}

void cpu_add_omp(const float* __restrict a, const float* __restrict b, float* __restrict c, size_t n) {
#pragma omp parallel for schedule(static)
    for (long long i = 0; i < (long long)n; ++i) c[i] = a[i] + b[i];
}

// ---------------------------------------------------------------- łańcuch FMA
namespace {

// Liczymy w kawałkach po 256 elementów (1 KB, mieści się w L1).
// Pętla wewnętrzna idzie po elementach, więc kompilator ją wektoryzuje:
// wiele niezależnych łańcuchów FMA naraz zamiast jednego, który czeka na poprzedni wynik.
constexpr size_t CHUNK = 256;

inline void fma_chunk(const float* a, const float* b, float* c, size_t len, int k) {
    float x[CHUNK], y[CHUNK];
    for (size_t j = 0; j < len; ++j) { x[j] = a[j]; y[j] = b[j]; }
    for (int r = 0; r < k; ++r)
        for (size_t j = 0; j < len; ++j)
            x[j] = x[j] * FMA_COEF + y[j];
    for (size_t j = 0; j < len; ++j) c[j] = x[j];
}

}  // namespace

void cpu_fma(const float* a, const float* b, float* c, size_t n, int k) {
    for (size_t i = 0; i < n; i += CHUNK)
        fma_chunk(a + i, b + i, c + i, std::min(CHUNK, n - i), k);
}

void cpu_fma_omp(const float* a, const float* b, float* c, size_t n, int k) {
    const long long chunks = (long long)((n + CHUNK - 1) / CHUNK);
#pragma omp parallel for schedule(static)
    for (long long ch = 0; ch < chunks; ++ch) {
        const size_t i = (size_t)ch * CHUNK;
        fma_chunk(a + i, b + i, c + i, std::min(CHUNK, n - i), k);
    }
}

int cpu_threads() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}
