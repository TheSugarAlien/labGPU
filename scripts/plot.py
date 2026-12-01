#!/usr/bin/env python3
"""Wykresy z wyników benchmarku.

Użycie:
    python3 scripts/plot.py [KATALOG]          # domyślnie results/
    python3 scripts/plot.py results --show     # dodatkowo otwórz okna z wykresami

Czyta (jeśli istnieją): sweep_n.csv, sweep_k.csv, sweep_block.csv, gpu_info.txt
Zapisuje pliki PNG do tego samego katalogu.
Wymaga: matplotlib  (Fedora: sudo dnf install python3-matplotlib)
"""
import argparse
import csv
import re
import sys
from pathlib import Path

parser = argparse.ArgumentParser(description="Wykresy CPU vs GPU z plików CSV")
parser.add_argument("dir", nargs="?", default="results", help="katalog z wynikami (domyślnie results)")
parser.add_argument("--show", action="store_true", help="pokaż wykresy w oknach")
ARGS = parser.parse_args()

import matplotlib  # noqa: E402

if not ARGS.show:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter  # noqa: E402

# ---------------------------------------------------------------- styl
TEXT, TEXT2 = "#191919", "#666666"
AXIS, GRID, SURFACE = "#bdbdbd", "#e8e8e8", "#ffffff"

# Kolor należy do „rzeczy” i jest taki sam na wszystkich wykresach.
COLOR = {
    "kernel": "#ee7fac",    # GPU – sam kernel
    "pinned": "#f2a600",    # GPU – razem, pamięć pinned
    "pageable": "#00b894",  # GPU – razem, zwykła pamięć (malloc)
    "cpu1": "#257de0",      # CPU – 1 wątek
    "omp": "#f47230",       # CPU – OpenMP
    "pcie": "#008a17",      # kopiowanie przez PCIe
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": TEXT2,
    "axes.labelsize": 12,
    "xtick.color": TEXT2,
    "ytick.color": TEXT2,
    "legend.frameon": False,
    "legend.fontsize": 11,
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.25,
})


# ---------------------------------------------------------------- pomocnicze
def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    bad = [r for r in rows if r.get("ok", 1) != 1]
    if bad:
        print(f"UWAGA: {path.name}: {len(bad)} wierszy z błędną weryfikacją wyników!", file=sys.stderr)
    return rows


def fmt_count(v):
    for div, unit in ((1e9, "mld"), (1e6, "mln"), (1e3, "tys.")):
        if v >= div:
            return f"{v / div:.3g} {unit}"
    return f"{v:g}"


def fmt_bytes(b):
    for div, unit in ((1e9, "GB"), (1e6, "MB"), (1e3, "KB")):
        if b >= div:
            return f"{b / div:.3g} {unit}"
    return f"{b:.0f} B"


def fmt_val(v):
    if v >= 100:
        return f"{v:.0f}"
    if v >= 10:
        return f"{v:.1f}"
    if v >= 1:
        return f"{v:.2f}"
    return f"{v:.3g}"


def threads_pl(n):
    n = int(n)
    if n == 1:
        return "1 wątek"
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return f"{n} wątki"
    return f"{n} wątków"


def new_axes(title, subtitle, size=(10, 5.6)):
    fig, ax = plt.subplots(figsize=size)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, labelsize=11)
    ax.set_title(title, loc="left", color=TEXT, fontsize=16, fontweight="bold", pad=30)
    ax.text(0, 1.025, subtitle, transform=ax.transAxes, color=TEXT2, fontsize=11, va="bottom")
    return fig, ax


def line(ax, x, y, key, label):
    ax.plot(x, y, color=COLOR[key], lw=2, marker="o", ms=6, mec=SURFACE, mew=1.2,
            label=label, zorder=3)


def log_axes(ax, x, xbase=10):
    ax.set_xscale("log", base=xbase)
    ax.set_yscale("log")
    if xbase == 2:
        ax.xaxis.set_major_locator(FixedLocator(x))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    else:
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt_count(v)))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())


def direct_labels(ax, x_end, items, fontsize=10.5):
    """Etykiety przy końcach linii; rozsuwane w pionie, żeby na siebie nie nachodziły."""
    fig = ax.figure
    fig.canvas.draw()
    to_px, to_data = ax.transData, ax.transData.inverted()
    gap = fontsize * fig.dpi / 72 * 1.25
    pts = sorted((to_px.transform((x_end, y))[1], text) for y, text in items)
    placed = []
    for py, text in pts:
        if placed and py - placed[-1][0] < gap:
            py = placed[-1][0] + gap
        placed.append((py, text))
    x_px = to_px.transform((x_end, 1))[0]
    for py, text in placed:
        y = to_data.transform((x_px, py))[1]
        ax.annotate(text, (x_end, y), xytext=(10, 0), textcoords="offset points",
                    va="center", color=TEXT, fontsize=fontsize, annotation_clip=False)


def save(fig, path):
    fig.savefig(path, facecolor=SURFACE)
    print(f"  {path}")
    if not ARGS.show:
        plt.close(fig)


def gbs(nbytes, ms):
    return nbytes / (ms * 1e-3) / 1e9


# ---------------------------------------------------------------- sweep po N
def plot_time_vs_n(rows, out):
    rows = sorted(rows, key=lambda r: r["n"])
    n = [r["n"] for r in rows]
    t = rows[0]["cpu_threads"]
    fig, ax = new_axes("Czas dodawania dwóch wektorów",
                       "mediana pomiarów · obie osie w skali logarytmicznej")
    for key, col, label in (
        ("kernel", "pinned_kernel_ms", "GPU – sam kernel"),
        ("pinned", "pinned_total_ms", "GPU – razem z kopiowaniem (pinned)"),
        ("pageable", "pageable_total_ms", "GPU – razem z kopiowaniem (malloc)"),
        ("cpu1", "cpu1_ms", "CPU – 1 wątek"),
        ("omp", "cpu_omp_ms", f"CPU – OpenMP ({threads_pl(t)})"),
    ):
        line(ax, n, [r[col] for r in rows], key, label)
    log_axes(ax, n)
    ax.set_xlabel("N – liczba elementów w wektorze")
    ax.set_ylabel("czas [ms]")
    ax.legend(loc="upper left")
    save(fig, out / "time_vs_n.png")


def plot_breakdown(rows, out):
    r = max(rows, key=lambda r: r["n"])
    n, t = r["n"], r["cpu_threads"]
    bars = [  # od góry
        ("GPU – malloc", [("pcie", r["pageable_h2d_ms"]), ("kernel", r["pageable_kernel_ms"]),
                          ("pcie", r["pageable_d2h_ms"])]),
        ("GPU – pinned", [("pcie", r["pinned_h2d_ms"]), ("kernel", r["pinned_kernel_ms"]),
                          ("pcie", r["pinned_d2h_ms"])]),
        ("CPU – 1 wątek", [("cpu1", r["cpu1_ms"])]),
        (f"CPU – OpenMP\n({threads_pl(t)})", [("omp", r["cpu_omp_ms"])]),
    ]
    copy_share = (r["pinned_h2d_ms"] + r["pinned_d2h_ms"]) / r["pinned_total_ms"]
    fig, ax = new_axes(f"Gdzie idzie czas? N = {fmt_count(n)} elementów",
                       f"{fmt_bytes(12 * n)} danych · kopiowanie przez PCIe to "
                       f"{copy_share:.0%} czasu GPU (pinned)")
    for i, (_, segs) in enumerate(bars):
        left = 0.0
        for key, val in segs:
            ax.barh(i, val, left=left, height=0.62, color=COLOR[key], edgecolor=SURFACE,
                    linewidth=2, zorder=3)
            left += val
        ax.annotate(f"{fmt_val(left)} ms", (left, i), xytext=(6, 0), textcoords="offset points",
                    va="center", color=TEXT, fontsize=11)
    ax.set_yticks(range(len(bars)), [b[0] for b in bars])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("czas [ms]")
    ax.legend(handles=[Patch(color=COLOR["pcie"], label="kopiowanie przez PCIe (CPU → GPU i z powrotem)"),
                       Patch(color=COLOR["kernel"], label="obliczenia na GPU (kernel)")],
              loc="upper left", bbox_to_anchor=(0, -0.13), ncol=2)
    save(fig, out / "breakdown.png")


def plot_bandwidth(rows, out, peak):
    r = max(rows, key=lambda r: r["n"])
    n, t = r["n"], r["cpu_threads"]
    items = [  # od góry
        ("PCIe: CPU → GPU (malloc)", gbs(8 * n, r["pageable_h2d_ms"]), "pcie"),
        ("PCIe: CPU → GPU (pinned)", gbs(8 * n, r["pinned_h2d_ms"]), "pcie"),
        ("GPU: kernel ↔ pamięć karty", gbs(12 * n, r["pinned_kernel_ms"]), "kernel"),
        ("CPU: 1 wątek ↔ RAM", gbs(12 * n, r["cpu1_ms"]), "cpu1"),
        (f"CPU: {threads_pl(t)} ↔ RAM", gbs(12 * n, r["cpu_omp_ms"]), "omp"),
    ]
    fig, ax = new_axes("Wąskie gardło to transfer danych, nie liczenie",
                       f"efektywna przepustowość przy N = {fmt_count(n)} · "
                       "dodawanie to 1 operacja na 12 bajtów")
    for i, (_, v, key) in enumerate(items):
        ax.barh(i, v, height=0.62, color=COLOR[key], zorder=3)
        ax.annotate(f"{v:.0f} GB/s", (v, i), xytext=(6, 0), textcoords="offset points",
                    va="center", color=TEXT, fontsize=11, zorder=5,
                    bbox=dict(boxstyle="square,pad=0.15", fc=SURFACE, ec="none"))
    ax.set_yticks(range(len(items)), [it[0] for it in items])
    ax.set_ylim(len(items) - 0.5, -1.1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("GB/s")
    xmax = max(v for _, v, _ in items)
    if peak:
        ax.axvline(peak, color=TEXT2, lw=1.2, ls=(0, (4, 3)), zorder=2)
        ax.annotate(f"teoretyczne maksimum karty: {peak:.0f} GB/s", (peak, -0.8), xytext=(-6, 0),
                    textcoords="offset points", ha="right", va="center", color=TEXT2, fontsize=10.5)
        xmax = max(xmax, peak)
    ax.set_xlim(0, xmax * 1.15)
    save(fig, out / "bandwidth.png")


# ---------------------------------------------------------------- sweep po K
def plot_k_time(rows, out):
    rows = sorted(rows, key=lambda r: r["k"])
    k = [r["k"] for r in rows]
    n, t = rows[0]["n"], rows[0]["cpu_threads"]
    fig, ax = new_axes("Więcej obliczeń na element – GPU zaczyna wygrywać",
                       f"N = {fmt_count(n)} elementów · GPU z pamięcią pinned · mediana pomiarów")
    series = (
        ("kernel", "pinned_kernel_ms", "GPU – sam kernel"),
        ("pinned", "pinned_total_ms", "GPU – razem z kopiowaniem"),
        ("cpu1", "cpu1_ms", "CPU – 1 wątek"),
        ("omp", "cpu_omp_ms", f"CPU – OpenMP ({threads_pl(t)})"),
    )
    for key, col, label in series:
        line(ax, k, [r[col] for r in rows], key, label)
    log_axes(ax, k, xbase=2)
    ax.set_xlabel("K – operacje FMA na element (2K FLOP na 12 bajtów danych)")
    ax.set_ylabel("czas [ms]")
    ax.legend(loc="upper left")
    direct_labels(ax, k[-1], [(rows[-1][col], label.split(" (")[0]) for _, col, label in series])
    save(fig, out / "k_time.png")


def crossover(xs, ys):
    """Pierwsze x, przy którym y przekracza 1 (interpolacja w skali log)."""
    import math
    for (x0, y0), (x1, y1) in zip(zip(xs, ys), zip(xs[1:], ys[1:])):
        if y0 < 1 <= y1:
            f = (0 - math.log(y0)) / (math.log(y1) - math.log(y0))
            return math.exp(math.log(x0) + f * (math.log(x1) - math.log(x0)))
    return None


def plot_k_speedup(rows, out):
    rows = sorted(rows, key=lambda r: r["k"])
    k = [r["k"] for r in rows]
    t = rows[0]["cpu_threads"]
    fig, ax = new_axes("Przyspieszenie GPU (razem z kopiowaniem) względem CPU",
                       "powyżej 1× GPU wygrywa mimo kosztu przesłania danych przez PCIe")
    series = (
        ("cpu1", "cpu1_ms", "względem CPU – 1 wątek"),
        ("omp", "cpu_omp_ms", f"względem CPU – OpenMP ({threads_pl(t)})"),
    )
    curves = []
    for key, col, label in series:
        s = [r[col] / r["pinned_total_ms"] for r in rows]
        curves.append((key, s, label))
        line(ax, k, s, key, label)
    log_axes(ax, k, xbase=2)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}×"))
    ax.axhline(1, color=TEXT2, lw=1.2, ls=(0, (4, 3)), zorder=2)
    box = dict(boxstyle="square,pad=0.15", fc=SURFACE, ec="none")
    ax.annotate("↑ GPU szybsze", (k[-1], 1), xytext=(0, 8), textcoords="offset points",
                color=TEXT2, fontsize=10.5, va="bottom", ha="right", bbox=box, zorder=5)
    ax.annotate("↓ CPU szybsze", (k[-1], 1), xytext=(0, -8), textcoords="offset points",
                color=TEXT2, fontsize=10.5, va="top", ha="right", bbox=box, zorder=5)
    for key, s, _ in curves:
        kx = crossover(k, s)
        if kx:
            ax.plot([kx], [1], marker="o", ms=9, mfc=SURFACE, mec=COLOR[key], mew=2, zorder=4)
            ax.annotate(f"K ≈ {kx:.0f}", (kx, 1), xytext=(6, -14), textcoords="offset points",
                        color=TEXT, fontsize=10.5)
    ax.set_xlabel("K – operacje FMA na element")
    ax.set_ylabel("przyspieszenie")
    ax.legend(loc="upper left")
    direct_labels(ax, k[-1], [(s[-1], f"{s[-1]:.1f}×") for _, s, _ in curves])
    save(fig, out / "speedup_vs_k.png")


# ---------------------------------------------------------------- sweep po bloku
def plot_block(rows, out, peak):
    rows = sorted(rows, key=lambda r: r["block"])
    n = rows[0]["n"]
    x = range(len(rows))
    v = [r["bandwidth_gbs"] for r in rows]
    fig, ax = new_axes("Rozmiar bloku a szybkość kernela",
                       f"N = {fmt_count(n)} · sam kernel, dane już na karcie · efektywna przepustowość")
    ax.bar(x, v, width=0.62, color=COLOR["kernel"], zorder=3)
    for xi, vi in zip(x, v):
        ax.annotate(f"{vi:.0f}", (xi, vi), xytext=(0, 4), textcoords="offset points",
                    ha="center", color=TEXT, fontsize=11)
    ax.set_xticks(list(x), [f"{r['block']:g}" for r in rows])
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("wątków w bloku")
    ax.set_ylabel("GB/s")
    ymax = max(v)
    if peak:
        ax.axhline(peak, color=TEXT2, lw=1.2, ls=(0, (4, 3)), zorder=2)
        ax.annotate(f"teoretyczne maksimum karty: {peak:.0f} GB/s", (len(rows) - 0.6, peak),
                    xytext=(0, 4), textcoords="offset points", ha="right", color=TEXT2, fontsize=10.5)
        ymax = max(ymax, peak)
    ax.set_ylim(0, ymax * 1.15)
    save(fig, out / "block_size.png")


# ---------------------------------------------------------------- main
def read_peak(d):
    f = d / "gpu_info.txt"
    if f.exists():
        m = re.search(r"przepustowość pamięci:\s*([\d.]+)\s*GB/s", f.read_text(encoding="utf-8"))
        if m:
            return float(m.group(1))
    return None


def main():
    d = Path(ARGS.dir)
    if not d.is_dir():
        sys.exit(f"Nie ma katalogu {d}")
    peak = read_peak(d)
    made = 0
    print(f"Wykresy w {d}/:")
    if (d / "sweep_n.csv").exists():
        rows = load(d / "sweep_n.csv")
        plot_time_vs_n(rows, d)
        plot_breakdown(rows, d)
        plot_bandwidth(rows, d, peak)
        made += 3
    if (d / "sweep_k.csv").exists():
        rows = load(d / "sweep_k.csv")
        plot_k_time(rows, d)
        plot_k_speedup(rows, d)
        made += 2
    if (d / "sweep_block.csv").exists():
        plot_block(load(d / "sweep_block.csv"), d, peak)
        made += 1
    if not made:
        sys.exit(f"Brak plików sweep_*.csv w {d}")
    if ARGS.show:
        plt.show()


if __name__ == "__main__":
    main()
