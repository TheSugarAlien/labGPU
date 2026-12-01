// =============================================================================
// vector_add.cu — Wprowadzenie do CUDA: dodawanie wektorów, CPU vs GPU
//
// Użycie:
//   vector_add info                          parametry karty
//   vector_add run [N]                       jeden pomiar, czytelny wynik (demo)
//   vector_add sweep-n     [--max N]         czas dla rosnącego N          → CSV
//   vector_add sweep-k     [--n N]           więcej obliczeń na element    → CSV
//   vector_add sweep-block [--n N]           wpływ rozmiaru bloku           → CSV
//   opcje wspólne: --reps R  --block B  --out plik.csv
//   N można podać jako 1000000, 1e6, 1M, 500k
//
// Jak mierzymy:
//   * CPU: std::chrono::steady_clock, GPU: zdarzenia CUDA (cudaEvent)
//   * kernel startuje asynchronicznie, więc czekamy na zdarzenie (cudaEventSynchronize)
//   * rozgrzewka przed pomiarem (inicjalizacja kontekstu, podbicie taktowania)
//   * mediana z R powtórzeń
//   * wynik GPU zawsze porównujemy z CPU
// =============================================================================
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <new>
#include <string>
#include <vector>

#include "cpu.h"

#define CUDA_CHECK(call)                                                            \
    do {                                                                            \
        cudaError_t err_ = (call);                                                  \
        if (err_ != cudaSuccess) {                                                  \
            std::fprintf(stderr, "Błąd CUDA (%s:%d): %s\n  w wywołaniu: %s\n",       \
                         __FILE__, __LINE__, cudaGetErrorString(err_), #call);       \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

// =============================================================================
// KERNELE
// =============================================================================

// Każdy wątek liczy JEDEN element wyniku.
__global__ void vec_add(const float* __restrict__ a, const float* __restrict__ b,
                        float* __restrict__ c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;  // globalny indeks wątku
    if (i < n)                                      // ostatni blok może wystawać poza tablicę
        c[i] = a[i] + b[i];
}

// To samo, ale z K operacjami FMA na element: 2K FLOP na 12 bajtów danych.
// Sterujemy w ten sposób intensywnością arytmetyczną zadania.
__global__ void vec_fma(const float* __restrict__ a, const float* __restrict__ b,
                        float* __restrict__ c, int n, int k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float x = a[i];
        const float y = b[i];
        for (int r = 0; r < k; ++r) x = x * FMA_COEF + y;
        c[i] = x;
    }
}

// k == 0 → zwykłe dodawanie, k > 0 → łańcuch FMA
static void launch(int k, int n, int block, const float* a, const float* b, float* c) {
    const int grid = (n + block - 1) / block;  // liczba bloków zaokrąglona w górę
    if (k == 0)
        vec_add<<<grid, block>>>(a, b, c, n);
    else
        vec_fma<<<grid, block>>>(a, b, c, n, k);
    CUDA_CHECK(cudaGetLastError());  // np. zła konfiguracja uruchomienia
}

// =============================================================================
// NARZĘDZIA
// =============================================================================

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t m = v.size() / 2;
    return v.size() % 2 ? v[m] : 0.5 * (v[m - 1] + v[m]);
}

template <class F>
static double cpu_ms(F&& f) {
    const auto t0 = std::chrono::steady_clock::now();
    f();
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

static std::string fmt_int(long long v) {  // 50000000 → "50 000 000"
    std::string s = std::to_string(v), out;
    for (size_t i = 0; i < s.size(); ++i) {
        if (i > 0 && (s.size() - i) % 3 == 0) out += ' ';
        out += s[i];
    }
    return out;
}

static std::string fmt_bytes(double b) {
    char buf[32];
    if (b >= 1e9)      std::snprintf(buf, sizeof buf, "%.1f GB", b / 1e9);
    else if (b >= 1e6) std::snprintf(buf, sizeof buf, "%.0f MB", b / 1e6);
    else if (b >= 1e3) std::snprintf(buf, sizeof buf, "%.0f KB", b / 1e3);
    else               std::snprintf(buf, sizeof buf, "%.0f B", b);
    return buf;
}

// printf("%-20s") liczy bajty, a polskie znaki w UTF-8 mają po 2 bajty
static void print_padded(const char* s, int width) {
    int w = 0;
    for (const char* p = s; *p; ++p)
        if ((*p & 0xC0) != 0x80) ++w;
    std::fputs(s, stdout);
    for (; w < width; ++w) std::putchar(' ');
}

static void print_right(const char* s, int width) {
    int w = 0;
    for (const char* p = s; *p; ++p)
        if ((*p & 0xC0) != 0x80) ++w;
    for (; w < width; ++w) std::putchar(' ');
    std::fputs(s, stdout);
}

static std::string threads_pl(int n) {  // 1 wątek, 2 wątki, 5 wątków, 24 wątki
    const char* w = "wątków";
    if (n == 1) w = "wątek";
    else if (n % 10 >= 2 && n % 10 <= 4 && (n % 100 < 12 || n % 100 > 14)) w = "wątki";
    return std::to_string(n) + " " + w;
}

static long long mem_available_bytes() {  // z /proc/meminfo, -1 jeśli nie wiadomo
    std::ifstream f("/proc/meminfo");
    std::string key;
    long long kb;
    std::string unit;
    while (f >> key >> kb >> unit)
        if (key == "MemAvailable:") return kb * 1024;
    return -1;
}

static std::string cpu_model() {
    std::ifstream f("/proc/cpuinfo");
    std::string line;
    while (std::getline(f, line))
        if (line.rfind("model name", 0) == 0) {
            const size_t p = line.find(':');
            if (p != std::string::npos && p + 2 <= line.size()) return line.substr(p + 2);
        }
    return "nieznany";
}

static std::string gpu_name() {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp p;
    CUDA_CHECK(cudaGetDeviceProperties(&p, dev));
    return p.name;
}

// Teoretyczna przepustowość pamięci karty [GB/s]; 0, jeśli sterownik nie podaje danych.
// (W CUDA 13 pola memoryClockRate nie ma już w cudaDeviceProp — pytamy przez atrybuty.)
static double peak_bandwidth_gbs() {
    int dev = 0, clk_khz = 0, bus_bits = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&clk_khz, cudaDevAttrMemoryClockRate, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, dev));
    return 2.0 * clk_khz * 1e3 * (bus_bits / 8.0) / 1e9;  // ×2: dwie transmisje na takt
}

// =============================================================================
// BUFORY
// =============================================================================
// Trzy rodzaje pamięci:
//   pageable — zwykła pamięć z new/malloc; sterownik kopiuje ją przez bufor pośredni
//   pinned   — zablokowana w RAM (cudaMallocHost); karta czyta ją bezpośrednio (DMA)
//   device   — pamięć karty graficznej (cudaMalloc)
struct Buffers {
    size_t cap;
    std::vector<float> a, b, ref, out;  // pageable; ref = wynik CPU (wzorzec)
    float *pa = nullptr, *pb = nullptr, *pc = nullptr;  // pinned
    float *da = nullptr, *db = nullptr, *dc = nullptr;  // device

    explicit Buffers(size_t n) : cap(n) {
        const size_t bytes = n * sizeof(float);

        size_t free_b = 0, total_b = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        if (3.0 * bytes > 0.9 * free_b) {
            std::fprintf(stderr,
                         "Za mało pamięci na karcie: potrzeba %s, wolne %s. Zmniejsz N.\n",
                         fmt_bytes(3.0 * bytes).c_str(), fmt_bytes((double)free_b).c_str());
            std::exit(1);
        }
        const long long avail = mem_available_bytes();
        if (avail > 0 && 7.0 * bytes > 0.8 * avail) {
            std::fprintf(stderr,
                         "Za mało RAM: potrzeba ok. %s, dostępne %s. Zmniejsz N.\n",
                         fmt_bytes(7.0 * bytes).c_str(), fmt_bytes((double)avail).c_str());
            std::exit(1);
        }

        a.resize(n);
        b.resize(n);
        ref.resize(n);
        out.resize(n);
        cpu_fill(a.data(), b.data(), n);

        CUDA_CHECK(cudaMallocHost((void**)&pa, bytes));
        CUDA_CHECK(cudaMallocHost((void**)&pb, bytes));
        CUDA_CHECK(cudaMallocHost((void**)&pc, bytes));
        std::memcpy(pa, a.data(), bytes);
        std::memcpy(pb, b.data(), bytes);

        CUDA_CHECK(cudaMalloc((void**)&da, bytes));
        CUDA_CHECK(cudaMalloc((void**)&db, bytes));
        CUDA_CHECK(cudaMalloc((void**)&dc, bytes));
    }
    ~Buffers() {
        cudaFreeHost(pa); cudaFreeHost(pb); cudaFreeHost(pc);
        cudaFree(da); cudaFree(db); cudaFree(dc);
    }
    Buffers(const Buffers&) = delete;
    Buffers& operator=(const Buffers&) = delete;
};

// =============================================================================
// POMIARY
// =============================================================================

struct Events {  // 4 znaczniki czasu: start | po kopiowaniu H2D | po kernelu | po D2H
    cudaEvent_t e[4];
    Events() { for (auto& x : e) CUDA_CHECK(cudaEventCreate(&x)); }
    ~Events() { for (auto& x : e) cudaEventDestroy(x); }
    float ms(int from, int to) const {
        float t = 0;
        CUDA_CHECK(cudaEventElapsedTime(&t, e[from], e[to]));
        return t;
    }
    Events(const Events&) = delete;
    Events& operator=(const Events&) = delete;
};

struct GpuTimes {
    double h2d = 0, kernel = 0, d2h = 0, total = 0;
};

// Pełny cykl: kopiowanie na kartę → kernel → kopiowanie wyniku z powrotem
static GpuTimes gpu_round(const float* ha, const float* hb, float* hc, Buffers& B,
                          int n, int k, int block, Events& ev) {
    const size_t bytes = (size_t)n * sizeof(float);
    CUDA_CHECK(cudaEventRecord(ev.e[0]));
    CUDA_CHECK(cudaMemcpy(B.da, ha, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(B.db, hb, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(ev.e[1]));
    launch(k, n, block, B.da, B.db, B.dc);
    CUDA_CHECK(cudaEventRecord(ev.e[2]));
    CUDA_CHECK(cudaMemcpy(hc, B.dc, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(ev.e[3]));
    CUDA_CHECK(cudaEventSynchronize(ev.e[3]));  // czekamy, aż GPU skończy wszystko
    GpuTimes t;
    t.h2d = ev.ms(0, 1);
    t.kernel = ev.ms(1, 2);
    t.d2h = ev.ms(2, 3);
    t.total = ev.ms(0, 3);
    return t;
}

static GpuTimes gpu_measure(const float* ha, const float* hb, float* hc, Buffers& B,
                            int n, int k, int block, int reps) {
    Events ev;
    for (int w = 0; w < 2; ++w) gpu_round(ha, hb, hc, B, n, k, block, ev);  // rozgrzewka
    std::vector<double> h2d, ker, d2h, tot;
    for (int r = 0; r < reps; ++r) {
        const GpuTimes t = gpu_round(ha, hb, hc, B, n, k, block, ev);
        h2d.push_back(t.h2d);
        ker.push_back(t.kernel);
        d2h.push_back(t.d2h);
        tot.push_back(t.total);
    }
    GpuTimes m;
    m.h2d = median(h2d);
    m.kernel = median(ker);
    m.d2h = median(d2h);
    m.total = median(tot);
    return m;
}

static double cpu_measure(bool omp, const float* a, const float* b, float* c, size_t n,
                          int k, int reps) {
    auto run = [&] {
        if (k == 0) (omp ? cpu_add_omp : cpu_add)(a, b, c, n);
        else        (omp ? cpu_fma_omp : cpu_fma)(a, b, c, n, k);
    };
    run();  // rozgrzewka
    std::vector<double> t;
    for (int r = 0; r < reps; ++r) t.push_back(cpu_ms(run));
    return median(t);
}

struct Check {
    double max_rel_err = 0;
    long long bad = 0;
};

static Check compare(const float* ref, const float* out, size_t n, double tol) {
    Check c;
    for (size_t i = 0; i < n; ++i) {
        const double r = ref[i], o = out[i];
        double e = std::fabs(o - r) / std::max(std::fabs(r), 1e-6);
        if (std::isnan(e)) e = INFINITY;  // NaN = brak wyniku
        if (e > tol) ++c.bad;
        c.max_rel_err = std::max(c.max_rel_err, e);
    }
    return c;
}

struct Point {
    int n = 0, k = 0;
    double cpu1 = 0, omp = 0;
    GpuTimes pageable, pinned;
    double max_rel_err = 0;
    long long bad = 0;
};

// Jeden punkt pomiarowy: CPU (1 wątek, OpenMP), GPU z pamięcią pageable i pinned.
static Point measure_point(Buffers& B, int n, int k, int block, int reps) {
    Point p;
    p.n = n;
    p.k = k;
    const double tol = (k == 0) ? 1e-6 : 1e-4;
    auto check = [&](const float* out) {
        const Check c = compare(B.ref.data(), out, n, tol);
        p.max_rel_err = std::max(p.max_rel_err, c.max_rel_err);
        p.bad += c.bad;
    };

    p.cpu1 = cpu_measure(false, B.a.data(), B.b.data(), B.ref.data(), n, k, reps);  // wzorzec
    p.omp = cpu_measure(true, B.a.data(), B.b.data(), B.out.data(), n, k, reps);
    check(B.out.data());

    // Czyścimy bufory wyniku (NaN), żeby weryfikacja nie przepuściła starych danych.
    std::fill(B.out.begin(), B.out.begin() + n, NAN);
    p.pageable = gpu_measure(B.a.data(), B.b.data(), B.out.data(), B, n, k, block, reps);
    check(B.out.data());

    std::fill(B.pc, B.pc + n, NAN);
    p.pinned = gpu_measure(B.pa, B.pb, B.pc, B, n, k, block, reps);
    check(B.pc);
    return p;
}

// =============================================================================
// CSV
// =============================================================================

static FILE* open_out(const std::string& path) {
    if (path.empty()) return stdout;
    FILE* f = std::fopen(path.c_str(), "w");
    if (!f) {
        std::perror(path.c_str());
        std::exit(1);
    }
    return f;
}

static void csv_header(FILE* f) {
    std::fprintf(f,
                 "n,k,flops_per_elem,cpu_threads,cpu1_ms,cpu_omp_ms,"
                 "pageable_h2d_ms,pageable_kernel_ms,pageable_d2h_ms,pageable_total_ms,"
                 "pinned_h2d_ms,pinned_kernel_ms,pinned_d2h_ms,pinned_total_ms,"
                 "max_rel_err,ok\n");
}

static void csv_row(FILE* f, const Point& p) {
    std::fprintf(f, "%d,%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.3e,%d\n",
                 p.n, p.k, p.k == 0 ? 1 : 2 * p.k, cpu_threads(), p.cpu1, p.omp,
                 p.pageable.h2d, p.pageable.kernel, p.pageable.d2h, p.pageable.total,
                 p.pinned.h2d, p.pinned.kernel, p.pinned.d2h, p.pinned.total,
                 p.max_rel_err, p.bad == 0 ? 1 : 0);
    std::fflush(f);
}

// =============================================================================
// TRYBY
// =============================================================================

static int cmd_info() {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp p;
    CUDA_CHECK(cudaGetDeviceProperties(&p, dev));
    int clk_khz = 0, bus_bits = 0, rt = 0, drv = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&clk_khz, cudaDevAttrMemoryClockRate, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, dev));
    CUDA_CHECK(cudaRuntimeGetVersion(&rt));
    CUDA_CHECK(cudaDriverGetVersion(&drv));

    std::printf("GPU %d: %s\n", dev, p.name);
    std::printf("  compute capability:            %d.%d\n", p.major, p.minor);
    std::printf("  multiprocesory (SM):           %d\n", p.multiProcessorCount);
    std::printf("  rozmiar warpu:                 %s\n", threads_pl(p.warpSize).c_str());
    std::printf("  maks. wątków na blok:          %d\n", p.maxThreadsPerBlock);
    std::printf("  maks. wątków na SM:            %d\n", p.maxThreadsPerMultiProcessor);
    std::printf("  maks. wątków naraz na karcie:  %s\n",
                fmt_int((long long)p.multiProcessorCount * p.maxThreadsPerMultiProcessor).c_str());
    std::printf("  pamięć globalna:               %.1f GiB\n", p.totalGlobalMem / 1073741824.0);
    std::printf("  szyna pamięci:                 %d bit\n", bus_bits);
    if (clk_khz > 0) {
        std::printf("  zegar pamięci:                 %d MHz\n", clk_khz / 1000);
        std::printf("  teoretyczna przepustowość pamięci: %.1f GB/s\n", peak_bandwidth_gbs());
    }
    std::printf("  cache L2:                      %.0f MiB\n", p.l2CacheSize / 1048576.0);
    std::printf("CUDA runtime %d.%d | sterownik obsługuje CUDA do %d.%d\n",
                rt / 1000, (rt % 1000) / 10, drv / 1000, (drv % 1000) / 10);
    std::printf("CPU: %s | wątki OpenMP: %d\n", cpu_model().c_str(), cpu_threads());
    return 0;
}

static void bar_row(const char* label, double ms, double max_ms) {
    std::printf("  ");
    print_padded(label, 26);
    std::printf("%10.3f ms  ", ms);
    const int width = (int)std::lround(40.0 * ms / max_ms);
    if (width == 0 && ms > 0) std::fputs("▏", stdout);
    for (int i = 0; i < width; ++i) std::fputs("█", stdout);
    std::putchar('\n');
}

static void speed_cell(double cpu, double gpu) {
    const double s = cpu / gpu;
    char buf[32];
    if (s >= 10) std::snprintf(buf, sizeof buf, "%.0f×", s);
    else         std::snprintf(buf, sizeof buf, "%.1f×", s);
    print_right(buf, 12);
}

static void speed_row(const char* label, double cpu1, double omp, double gpu) {
    std::printf("  ");
    print_padded(label, 30);
    speed_cell(cpu1, gpu);
    speed_cell(omp, gpu);
    std::putchar('\n');
}

static int cmd_run(int n, int reps, int block) {
    const double bytes = 3.0 * n * sizeof(float);
    std::printf("\nDodawanie wektorów  c[i] = a[i] + b[i]\n");
    std::printf("  N = %s elementów (3 tablice float, razem %s)\n", fmt_int(n).c_str(),
                fmt_bytes(bytes).c_str());
    std::printf("  GPU: %s | CPU: %s | blok: %s | mediana z %d powtórzeń\n",
                gpu_name().c_str(), threads_pl(cpu_threads()).c_str(), threads_pl(block).c_str(), reps);
    std::fflush(stdout);

    Buffers B((size_t)n);
    const Point p = measure_point(B, n, 0, block, reps);

    const double mx = std::max({p.cpu1, p.omp, p.pageable.total, p.pinned.total});
    char omp_label[64];
    std::snprintf(omp_label, sizeof omp_label, "OpenMP (%s)", threads_pl(cpu_threads()).c_str());

    std::printf("\nCPU\n");
    bar_row("1 wątek", p.cpu1, mx);
    bar_row(omp_label, p.omp, mx);
    std::printf("GPU – zwykła pamięć (malloc)\n");
    bar_row("kopiowanie CPU → GPU", p.pageable.h2d, mx);
    bar_row("kernel", p.pageable.kernel, mx);
    bar_row("kopiowanie GPU → CPU", p.pageable.d2h, mx);
    bar_row("RAZEM", p.pageable.total, mx);
    std::printf("GPU – pamięć pinned (cudaMallocHost)\n");
    bar_row("kopiowanie CPU → GPU", p.pinned.h2d, mx);
    bar_row("kernel", p.pinned.kernel, mx);
    bar_row("kopiowanie GPU → CPU", p.pinned.d2h, mx);
    bar_row("RAZEM", p.pinned.total, mx);

    const double kernel_ms = std::min(p.pageable.kernel, p.pinned.kernel);
    const double gbs = bytes / (kernel_ms * 1e-3) / 1e9;
    const double peak = peak_bandwidth_gbs();
    std::printf("\nPrzepustowość kernela: %.0f GB/s", gbs);
    if (peak > 0) std::printf("  (teoretyczne maksimum karty: %.0f GB/s → %.0f%%)", peak, 100 * gbs / peak);
    std::printf("\n\n");
    print_padded("Przyspieszenie GPU względem CPU", 32);
    print_right("vs 1 wątek", 12);
    print_right("vs OpenMP", 12);
    std::putchar('\n');
    speed_row("sam kernel", p.cpu1, p.omp, kernel_ms);
    speed_row("razem z kopiowaniem (malloc)", p.cpu1, p.omp, p.pageable.total);
    speed_row("razem z kopiowaniem (pinned)", p.cpu1, p.omp, p.pinned.total);
    std::printf("  (powyżej 1× GPU szybsze, poniżej 1× wolniejsze)\n\n");

    if (p.bad == 0)
        std::printf("Weryfikacja: OK ✓ – wyniki GPU i CPU zgodne (maks. błąd względny %.1e)\n\n",
                    p.max_rel_err);
    else
        std::printf("Weryfikacja: BŁĄD ✗ – %s niezgodnych elementów!\n\n", fmt_int(p.bad).c_str());
    return p.bad == 0 ? 0 : 1;
}

static int cmd_sweep_n(long long max_n, int reps, int block, const std::string& out) {
    std::vector<int> ns;
    for (double base = 1e3; base <= 1e9; base *= 10)
        for (double m : {1.0, 3.0})
            if (base * m <= (double)max_n) ns.push_back((int)(base * m));
    if (ns.empty()) {
        std::fprintf(stderr, "--max musi być co najmniej 1000\n");
        return 2;
    }

    std::fprintf(stderr, "sweep-n: %zu punktów, N do %s, powtórzeń: %d\n", ns.size(),
                 fmt_int(ns.back()).c_str(), reps);
    Buffers B((size_t)ns.back());
    FILE* f = open_out(out);
    csv_header(f);
    long long bad = 0;
    for (int n : ns) {
        const Point p = measure_point(B, n, 0, block, reps);
        csv_row(f, p);
        bad += p.bad;
        std::fprintf(stderr, "  N = %13s   CPU 1 wątek %9.3f ms | GPU kernel %8.3f ms | GPU razem %9.3f ms   %s\n",
                     fmt_int(n).c_str(), p.cpu1, p.pinned.kernel, p.pinned.total,
                     p.bad == 0 ? "OK" : "BŁĄD");
    }
    if (f != stdout) std::fclose(f);
    return bad == 0 ? 0 : 1;
}

static int cmd_sweep_k(int n, int max_k, int reps, int block, const std::string& out) {
    std::fprintf(stderr, "sweep-k: N = %s, K = 1 … %d, powtórzeń: %d\n", fmt_int(n).c_str(),
                 max_k, reps);
    Buffers B((size_t)n);
    FILE* f = open_out(out);
    csv_header(f);
    long long bad = 0;
    for (int k = 1; k <= max_k; k *= 2) {
        const Point p = measure_point(B, n, k, block, reps);
        csv_row(f, p);
        bad += p.bad;
        std::fprintf(stderr, "  K = %5d   CPU OpenMP %9.3f ms | GPU razem (pinned) %9.3f ms → %6.2f×   %s\n",
                     k, p.omp, p.pinned.total, p.omp / p.pinned.total, p.bad == 0 ? "OK" : "BŁĄD");
    }
    if (f != stdout) std::fclose(f);
    return bad == 0 ? 0 : 1;
}

// Tylko kernel (dane już na karcie) — jak rozmiar bloku wpływa na przepustowość.
static int cmd_sweep_block(int n, int reps, const std::string& out) {
    const size_t bytes = (size_t)n * sizeof(float);
    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    if (3.0 * bytes > 0.9 * free_b) {
        std::fprintf(stderr, "Za mało pamięci na karcie. Zmniejsz --n.\n");
        return 1;
    }
    std::fprintf(stderr, "sweep-block: N = %s, powtórzeń: %d\n", fmt_int(n).c_str(), reps);

    std::vector<float> a(n), b(n), ref(n), res(n);
    cpu_fill(a.data(), b.data(), n);
    cpu_add_omp(a.data(), b.data(), ref.data(), n);

    float *da, *db, *dc;
    CUDA_CHECK(cudaMalloc((void**)&da, bytes));
    CUDA_CHECK(cudaMalloc((void**)&db, bytes));
    CUDA_CHECK(cudaMalloc((void**)&dc, bytes));
    CUDA_CHECK(cudaMemcpy(da, a.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(db, b.data(), bytes, cudaMemcpyHostToDevice));

    Events ev;
    FILE* f = open_out(out);
    std::fprintf(f, "block,n,kernel_ms,bandwidth_gbs,ok\n");
    long long bad = 0;
    for (int block : {32, 64, 128, 256, 512, 1024}) {
        CUDA_CHECK(cudaMemset(dc, 0, bytes));
        for (int w = 0; w < 3; ++w) launch(0, n, block, da, db, dc);  // rozgrzewka
        std::vector<double> t;
        for (int r = 0; r < reps; ++r) {
            CUDA_CHECK(cudaEventRecord(ev.e[0]));
            launch(0, n, block, da, db, dc);
            CUDA_CHECK(cudaEventRecord(ev.e[1]));
            CUDA_CHECK(cudaEventSynchronize(ev.e[1]));
            t.push_back(ev.ms(0, 1));
        }
        const double ms = median(t);
        const double gbs = 3.0 * bytes / (ms * 1e-3) / 1e9;
        CUDA_CHECK(cudaMemcpy(res.data(), dc, bytes, cudaMemcpyDeviceToHost));
        const Check c = compare(ref.data(), res.data(), n, 1e-6);
        bad += c.bad;
        std::fprintf(f, "%d,%d,%.6f,%.2f,%d\n", block, n, ms, gbs, c.bad == 0 ? 1 : 0);
        std::fprintf(stderr, "  blok = %4d   kernel %8.3f ms   %6.1f GB/s   %s\n", block, ms, gbs,
                     c.bad == 0 ? "OK" : "BŁĄD");
    }
    if (f != stdout) std::fclose(f);
    cudaFree(da); cudaFree(db); cudaFree(dc);
    return bad == 0 ? 0 : 1;
}

// =============================================================================
// MAIN
// =============================================================================

static void usage() {
    std::fprintf(stderr,
                 "Użycie:\n"
                 "  vector_add info\n"
                 "  vector_add run [N]               (domyślnie N = 50M)\n"
                 "  vector_add sweep-n     [--max N] (domyślnie 100M)\n"
                 "  vector_add sweep-k     [--n N] [--max-k K]   (domyślnie 4M, 4096)\n"
                 "  vector_add sweep-block [--n N]   (domyślnie 64M)\n"
                 "Opcje: --reps R  --block B  --out plik.csv\n"
                 "N: 1000000, 1e6, 1M, 500k\n");
}

static bool parse_count(const char* s, long long& out) {
    char* end = nullptr;
    double v = std::strtod(s, &end);
    if (end == s) return false;
    if (*end == 'k' || *end == 'K')      { v *= 1e3; ++end; }
    else if (*end == 'm' || *end == 'M') { v *= 1e6; ++end; }
    else if (*end == 'g' || *end == 'G') { v *= 1e9; ++end; }
    if (*end != '\0' || !(v >= 1) || v > INT_MAX) return false;
    out = std::llround(v);
    return true;
}

int main(int argc, char** argv) {
    std::string mode = "run", out;
    long long n = -1, max_n = 100000000, max_k = 4096, reps = -1, block = 256;

    int i = 1;
    if (i < argc && argv[i][0] != '-') mode = argv[i++];
    if (mode == "run" && i < argc && argv[i][0] != '-') {
        if (!parse_count(argv[i++], n)) {
            std::fprintf(stderr, "Niepoprawne N: %s\n", argv[i - 1]);
            return 2;
        }
    }
    for (; i < argc; ++i) {
        const std::string opt = argv[i];
        if (i + 1 >= argc) { usage(); return 2; }
        const char* val = argv[++i];
        bool ok = true;
        if (opt == "--n")          ok = parse_count(val, n);
        else if (opt == "--max")   ok = parse_count(val, max_n);
        else if (opt == "--max-k") ok = parse_count(val, max_k);
        else if (opt == "--reps")  ok = parse_count(val, reps);
        else if (opt == "--block") ok = parse_count(val, block);
        else if (opt == "--out")   out = val;
        else { usage(); return 2; }
        if (!ok) {
            std::fprintf(stderr, "Niepoprawna wartość %s: %s\n", opt.c_str(), val);
            return 2;
        }
    }
    if (block % 32 != 0 || block > 1024) {
        std::fprintf(stderr, "--block musi być wielokrotnością 32 i ≤ 1024\n");
        return 2;
    }

    CUDA_CHECK(cudaFree(0));  // inicjalizacja kontekstu CUDA (to trwa) — poza pomiarami

    try {
        if (mode == "info") return cmd_info();
        if (mode == "run") return cmd_run(n > 0 ? (int)n : 50000000, reps > 0 ? (int)reps : 10, (int)block);
        if (mode == "sweep-n") return cmd_sweep_n(max_n, reps > 0 ? (int)reps : 10, (int)block, out);
        if (mode == "sweep-k")
            return cmd_sweep_k(n > 0 ? (int)n : 4000000, (int)max_k, reps > 0 ? (int)reps : 5, (int)block, out);
        if (mode == "sweep-block") return cmd_sweep_block(n > 0 ? (int)n : 64000000, reps > 0 ? (int)reps : 20, out);
    } catch (const std::bad_alloc&) {
        std::fprintf(stderr, "Za mało pamięci RAM. Zmniejsz N.\n");
        return 1;
    }
    usage();
    return 2;
}
