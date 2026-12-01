#!/usr/bin/env bash
# Pełny benchmark → results/*.csv + results/*.png (wyniki do slajdów i README)
# Użycie: ./scripts/run_bench.sh [katalog_wyników]
set -euo pipefail
cd "$(dirname "$0")/.."

OUT=${1:-results}
BIN=build/vector_add

# Laptop na baterii zbija taktowanie CPU i GPU → wyniki zaniżone i niestabilne
on_battery() {
    local has_battery=0 s
    for s in /sys/class/power_supply/*; do
        [[ -r $s/type ]] || continue
        case $(cat "$s/type") in
            Battery) has_battery=1 ;;
            Mains) [[ $(cat "$s/online" 2>/dev/null) == 1 ]] && return 1 ;;
        esac
    done
    [[ $has_battery == 1 ]]
}
if on_battery; then
    echo "UWAGA: laptop działa na baterii. Podłącz ładowarkę i włącz profil wydajności."
    read -rp "Kontynuować mimo to? [t/N] " ans
    [[ $ans == [tT] ]] || exit 1
fi

make -s
mkdir -p "$OUT"

{
    echo "data: $(date '+%Y-%m-%d %H:%M')"
    echo "CPU: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | sed 's/^ //')"
    echo "RAM: $(free -h | awk '/^Mem:/ {print $2}')"
    echo "system: $(cat /etc/fedora-release 2>/dev/null || uname -sr)"
    echo "nvcc: $(nvcc --version | tail -1)"
    echo "g++: $(g++ --version | head -1)"
    echo
    nvidia-smi --query-gpu=name,driver_version,memory.total,pcie.link.gen.max,pcie.link.width.max --format=csv
} > "$OUT/system.txt"

$BIN info | tee "$OUT/gpu_info.txt"
echo

echo "[1/3] czas w zależności od N"
$BIN sweep-n --out "$OUT/sweep_n.csv"
echo
echo "[2/3] więcej obliczeń na element (K)"
$BIN sweep-k --out "$OUT/sweep_k.csv"
echo
echo "[3/3] rozmiar bloku"
$BIN sweep-block --out "$OUT/sweep_block.csv"
echo

python3 scripts/plot.py "$OUT"
echo
echo "Gotowe. Wyniki i wykresy: $OUT/"
