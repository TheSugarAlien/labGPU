# Wprowadzenie do CUDA – pierwsze kroki

Dodawanie dwóch wektorów na CPU i GPU, z dokładnym pomiarem czasu każdego etapu.
Pokazuje, że **sam kernel GPU jest wielokrotnie szybszy od CPU, ale przy prostym dodawaniu
większość czasu zajmuje kopiowanie danych przez PCIe**, i sprawdza, od ilu obliczeń
na element GPU zaczyna się opłacać.

## Wymagania

- karta NVIDIA (testowane na RTX 4060 Laptop, compute capability 8.9)
- CUDA Toolkit (`nvcc`), `g++` z OpenMP, `make`
- Python 3 + matplotlib do wykresów (`sudo dnf install python3-matplotlib`)

## Uruchomienie

```bash
make                          # build/vector_add, build/hello
./build/hello                 # pierwszy kernel
./build/vector_add info       # parametry karty
./build/vector_add run 50M    # jeden pomiar, czytelny wynik
./scripts/run_bench.sh        # pełny benchmark → results/*.csv + results/*.png
./scripts/demo.sh             # demo krok po kroku (na prezentację)
```

Tryby programu `vector_add`:

| tryb | co robi |
|---|---|
| `info` | parametry GPU (SM, warp, pamięć, teoretyczna przepustowość) |
| `run [N]` | CPU (1 wątek, OpenMP) vs GPU (pamięć zwykła i pinned), rozbicie czasu, weryfikacja |
| `sweep-n` | N od 1 tys. do 100 mln → CSV |
| `sweep-k` | K operacji FMA na element (1…4096) → CSV, kiedy GPU wygrywa |
| `sweep-block` | rozmiar bloku 32…1024 → przepustowość kernela |

Opcje: `--reps R`, `--block B`, `--out plik.csv`, `--n N`, `--max N`, `--max-k K`.

## Metodologia

- CPU: `std::chrono::steady_clock`; GPU: zdarzenia CUDA (`cudaEventRecord`, `cudaEventElapsedTime`)
- kernel uruchamia się asynchronicznie, więc przed odczytem czasu czekamy na zdarzenie (`cudaEventSynchronize`)
- inicjalizacja kontekstu CUDA (`cudaFree(0)`) i alokacje są poza pomiarem
- rozgrzewka przed każdym pomiarem, wynik = mediana z R powtórzeń
- wersja CPU kompilowana z `-O3 -march=native` (wektoryzacja AVX), wersja OpenMP na wszystkich rdzeniach
- wynik GPU jest zawsze porównywany z CPU (bufor wyniku wcześniej wypełniany NaN)

## Struktura

```
src/vector_add.cu    kernele, pomiary, tryby programu
src/cpu.cpp, cpu.h   wersje CPU (1 wątek i OpenMP)
src/hello.cu         pierwszy kernel
scripts/run_bench.sh pełny benchmark + wykresy
scripts/demo.sh      demo na prezentację
scripts/plot.py      wykresy z plików CSV
results/             wyniki pomiarów i wykresy
```

## Wyniki

_(do uzupełnienia po uruchomieniu `./scripts/run_bench.sh`)_
