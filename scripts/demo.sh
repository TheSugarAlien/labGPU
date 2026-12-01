#!/usr/bin/env bash
# Live demo na prezentację (~4–5 min). Każdy krok czeka na Enter.
# Użycie: ./scripts/demo.sh
set -uo pipefail   # celowo bez -e: błąd w jednym kroku nie przerywa całego demo
cd "$(dirname "$0")/.."

BIN=build/vector_add
OUT=results/demo
mkdir -p "$OUT"

B=$(tput bold 2>/dev/null || true)
R=$(tput sgr0 2>/dev/null || true)
step()  { clear; echo "${B}▶ $*${R}"; echo; }
pause() { echo; read -rp "[Enter] dalej " _; }
show()  { xdg-open "$1" >/dev/null 2>&1 & }

make -s || { echo "Kompilacja nie powiodła się."; exit 1; }

step "1/5  Nasza karta graficzna"
nvidia-smi --query-gpu=name,driver_version,memory.total,temperature.gpu --format=csv
echo
$BIN info | tee "$OUT/gpu_info.txt"
pause

step "2/5  Dodajemy dwie tablice po 50 mln liczb"
$BIN run 50M
pause

step "3/5  Wasza kolej – jaki rozmiar tablicy?"
read -rp "N (np. 1000, 1M, 200M): " N
$BIN run "${N:-1M}"
pause

step "4/5  Jak czas zależy od rozmiaru danych?"
$BIN sweep-n --reps 5 --out "$OUT/sweep_n.csv" \
    && python3 scripts/plot.py "$OUT" >/dev/null \
    && show "$OUT/breakdown.png" && show "$OUT/time_vs_n.png"
pause

step "5/5  Kiedy GPU wygrywa? Więcej obliczeń na każdy element"
$BIN sweep-k --reps 3 --out "$OUT/sweep_k.csv" \
    && python3 scripts/plot.py "$OUT" >/dev/null \
    && show "$OUT/speedup_vs_k.png"
pause

clear
echo "${B}Wnioski${R}"
echo "  • sam kernel jest wielokrotnie szybszy niż CPU,"
echo "  • ale przy prostym dodawaniu większość czasu zjada kopiowanie przez PCIe,"
echo "  • GPU opłaca się, gdy na każdy przesłany bajt przypada dużo obliczeń"
echo "    albo gdy dane zostają na karcie między kolejnymi operacjami."
echo
