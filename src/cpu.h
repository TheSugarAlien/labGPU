// cpu.h — wersje CPU (punkt odniesienia dla GPU)
#pragma once
#include <cstddef>

// Łańcuch FMA w sweepie intensywności: x = x * FMA_COEF + y (powtórzone K razy).
// Współczynnik < 1, żeby wartości się nie rozbiegały. Ta sama stała na CPU i GPU.
#define FMA_COEF 0.999f

// Wypełnia tablice wejściowe deterministycznymi danymi (wielowątkowo).
void cpu_fill(float* a, float* b, std::size_t n);

// c[i] = a[i] + b[i]
void cpu_add(const float* a, const float* b, float* c, std::size_t n);      // 1 wątek (SIMD)
void cpu_add_omp(const float* a, const float* b, float* c, std::size_t n);  // wszystkie rdzenie (OpenMP)

// c[i] = wynik K operacji FMA na elemencie i (sterujemy liczbą obliczeń na bajt)
void cpu_fma(const float* a, const float* b, float* c, std::size_t n, int k);
void cpu_fma_omp(const float* a, const float* b, float* c, std::size_t n, int k);

int cpu_threads();  // liczba wątków OpenMP (1, jeśli bez OpenMP)
