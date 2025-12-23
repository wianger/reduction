"""
Generate IEEE-paper-ready performance comparison figures from benchmark_results.csv.

Outputs:
  1) Bandwidth vs N (GPU panel + CPU panel)
  2) Bandwidth at max N (sorted horizontal bars)

Default output is double-column sized PDF (vector, fonts embedded) + 600dpi PNG.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib as mpl

# Headless-friendly backend (safe on CI / servers)
mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


SINGLE_COL_IN = 3.5   # IEEE single-column width (~88.9mm)
DOUBLE_COL_IN = 7.16  # IEEE double-column width (~181.9mm)

# Resolve defaults relative to this script (robust to different working directories)
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT_CSV = SCRIPT_DIR / "benchmark_results.csv"
DEFAULT_OUT_DIR = SCRIPT_DIR / "imgs"


def _format_n_short(n: int) -> str:
    if n >= 1_000_000 and n % 1_000_000 == 0:
        return f"{n // 1_000_000}M"
    if n >= 1_000 and n % 1_000 == 0:
        return f"{n // 1_000}K"
    return str(n)


def _setup_ieee_rc(font_size: int = 8) -> None:
    # IEEE-friendly, compact, print-safe defaults (no LaTeX dependency).
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": [
                "Times New Roman",
                "Times",
                "Nimbus Roman",
                "STIXGeneral",
                "DejaVu Serif",
            ],
            "mathtext.fontset": "stix",
            "font.size": font_size,
            "axes.labelsize": font_size,
            "axes.titlesize": font_size,
            "legend.fontsize": max(font_size - 1, 6),
            "xtick.labelsize": max(font_size - 1, 6),
            "ytick.labelsize": max(font_size - 1, 6),
            "axes.linewidth": 0.8,
            "lines.linewidth": 1.0,
            "lines.markersize": 3.8,
            "grid.linewidth": 0.45,
            "grid.alpha": 0.28,
            "axes.grid": False,
            "axes.axisbelow": True,
            "legend.frameon": False,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
            # Ensure fonts are embedded (TrueType) for PDF/EPS workflows.
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _read_results_csv(path: Path) -> Tuple[List[int], List[str], Dict[str, List[float]]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"CSV header missing: {path}")
        fieldnames = [h.strip() for h in reader.fieldnames]
        if "N" not in fieldnames:
            raise ValueError(f"CSV must contain 'N' column. Got: {fieldnames}")

        methods = [h for h in fieldnames if h != "N"]
        rows = list(reader)
        if not rows:
            raise ValueError(f"CSV contains no data rows: {path}")

    n_values: List[int] = []
    data: Dict[str, List[float]] = {m: [] for m in methods}

    for r in rows:
        n_raw = (r.get("N") or "").strip()
        if not n_raw:
            raise ValueError("Found empty N value in CSV.")
        n_values.append(int(float(n_raw)))
        for m in methods:
            v_raw = (r.get(m) or "").strip()
            if not v_raw:
                data[m].append(float("nan"))
            else:
                data[m].append(float(v_raw))

    return n_values, methods, data


def _pretty_label(method: str) -> str:
    if method == "cpu_serial":
        return "CPU-Serial"
    if method == "cpu_openmp":
        return "CPU-OpenMP"
    if method.startswith("gpu_v"):
        return "GPU v" + method.split("gpu_v", 1)[1]
    if method == "gpu_cub":
        return "GPU CUB"
    return method


def _gpu_legend_label(method: str, compact: bool) -> str:
    if not compact:
        return _pretty_label(method)
    if method.startswith("gpu_v"):
        return "v" + method.split("gpu_v", 1)[1]
    if method == "gpu_cub":
        return "CUB"
    return _pretty_label(method)


def _cpu_legend_label(method: str, compact: bool) -> str:
    if not compact:
        return _pretty_label(method)
    if method == "cpu_serial":
        return "Serial"
    if method == "cpu_openmp":
        return "OpenMP"
    return _pretty_label(method)


def _method_order(methods: List[str]) -> List[str]:
    # Keep a stable, intuitive order for legends (CPU first, then GPU v1..v8, then CUB).
    def key(m: str) -> Tuple[int, int, str]:
        if m.startswith("cpu_"):
            return (0, 0, m)
        if m.startswith("gpu_v"):
            try:
                v = int(m.split("gpu_v", 1)[1])
            except Exception:
                v = 999
            return (1, v, m)
        if m == "gpu_cub":
            return (2, 0, m)
        return (3, 0, m)

    return sorted(methods, key=key)


def _save_all(fig: plt.Figure, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".png"), dpi=600)


def plot_bandwidth_vs_n(
    n_values: List[int],
    methods: List[str],
    data: Dict[str, List[float]],
    out_dir: Path,
    column: str,
    gpu_roof_gbps: float | None = None,
    cpu_roof_gbps: float | None = None,
    gpu_roof_label: str | None = None,
    cpu_roof_label: str | None = None,
) -> Path:
    fig_w = SINGLE_COL_IN if column == "single" else DOUBLE_COL_IN
    # Two stacked panels need a bit more height; keep compact for IEEE.
    fig_h = 4.15 if column == "single" else 4.05

    gpu_methods = [m for m in methods if m.startswith("gpu_")]
    cpu_methods = [m for m in methods if m.startswith("cpu_")]

    gpu_methods = _method_order(gpu_methods)
    cpu_methods = _method_order(cpu_methods)

    # Style: make v8 and CUB pop; earlier versions more subdued but distinguishable.
    try:
        cmap = mpl.colormaps.get_cmap("Greys")
    except Exception:
        cmap = mpl.cm.get_cmap("Greys")
    gpu_v = [m for m in gpu_methods if m.startswith("gpu_v")]
    gpu_other = [m for m in gpu_methods if not m.startswith("gpu_v")]
    grey_levels = [0.35 + 0.45 * (i / max(len(gpu_v) - 1, 1)) for i in range(len(gpu_v))]
    grey_colors = {m: cmap(g) for m, g in zip(gpu_v, grey_levels)}

    highlight_colors = {
        "gpu_v8": "#1f77b4",  # muted blue
        "gpu_cub": "#d95f02",  # print-friendly orange
    }

    markers = {
        "gpu_v1": "o",
        "gpu_v2": "s",
        "gpu_v3": "^",
        "gpu_v4": "D",
        "gpu_v5": "v",
        "gpu_v6": "<",
        "gpu_v7": ">",
        "gpu_v8": "P",
        "gpu_cub": "X",
        "cpu_serial": "o",
        "cpu_openmp": "s",
    }
    linestyles = {
        "gpu_v1": (0, (1, 0)),   # solid
        "gpu_v2": (0, (4, 2)),   # dashed
        "gpu_v3": (0, (1, 1)),   # dotted
        "gpu_v4": (0, (3, 1, 1, 1)),  # dash-dot-ish
        "gpu_v5": (0, (6, 2)),   # long dashed
        "gpu_v6": (0, (2, 1)),   # fine dashed
        "gpu_v7": (0, (5, 1, 1, 1)),  # complex
        "gpu_v8": (0, (1, 0)),   # solid
        "gpu_cub": (0, (1, 0)),  # solid
        "cpu_serial": (0, (1, 0)),
        "cpu_openmp": (0, (4, 2)),
    }

    fig, (ax_gpu, ax_cpu) = plt.subplots(
        2,
        1,
        figsize=(fig_w, fig_h),
        sharex=True,
        gridspec_kw={"height_ratios": [3.0, 1.55], "hspace": 0.08},
    )

    for ax in (ax_gpu, ax_cpu):
        ax.set_xscale("log")
        ax.set_xticks(n_values)
        ax.set_xticklabels([_format_n_short(n) for n in n_values])
        ax.grid(True, axis="y", which="major")

    # GPU panel
    for m in gpu_methods:
        y = data[m]
        color = highlight_colors.get(m, grey_colors.get(m, "#666666"))
        lw = 1.55 if m in ("gpu_v8", "gpu_cub") else 0.95
        alpha = 1.0 if m in ("gpu_v8", "gpu_cub") else 0.92
        ax_gpu.plot(
            n_values,
            y,
            label=_gpu_legend_label(m, compact=(column == "single")),
            color=color,
            linewidth=lw,
            alpha=alpha,
            linestyle=linestyles.get(m, (0, (1, 0))),
            marker=markers.get(m, "o"),
            markerfacecolor="white",
            markeredgewidth=0.9,
        )

    ax_gpu.set_ylabel("Bandwidth (GB/s)")
    ymax_gpu = max(max(data[m]) for m in gpu_methods)
    if gpu_roof_gbps is not None and math.isfinite(gpu_roof_gbps):
        ymax_gpu = max(ymax_gpu, gpu_roof_gbps)
    ax_gpu.set_ylim(0, ymax_gpu * 1.06)

    if gpu_roof_gbps is not None and math.isfinite(gpu_roof_gbps):
        roof_color = "#111111"
        ax_gpu.axhline(
            gpu_roof_gbps,
            color=roof_color,
            linewidth=0.9,
            linestyle=(0, (3, 2)),
            alpha=0.55,
            zorder=0,
        )
        roof_txt = gpu_roof_label or f"Peak: {gpu_roof_gbps:.0f} GB/s"
        ax_gpu.text(
            0.99,
            gpu_roof_gbps,
            roof_txt,
            transform=ax_gpu.get_yaxis_transform(),
            ha="right",
            va="bottom",
            color=roof_color,
            alpha=0.75,
        )
    ax_gpu.text(
        0.01,
        0.98,
        "(a)",
        transform=ax_gpu.transAxes,
        ha="left",
        va="top",
    )

    # Place a compact legend above the GPU panel.
    ax_gpu.legend(
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        columnspacing=0.9,
        handletextpad=0.5,
        handlelength=1.55 if column == "double" else 1.35,
        borderaxespad=0.0,
    )

    # CPU panel
    for m in cpu_methods:
        y = data[m]
        ax_cpu.plot(
            n_values,
            y,
            label=_cpu_legend_label(m, compact=(column == "single")),
            color="#222222" if m == "cpu_serial" else "#444444",
            linewidth=1.15,
            linestyle=linestyles.get(m, (0, (1, 0))),
            marker=markers.get(m, "o"),
            markerfacecolor="white",
            markeredgewidth=0.9,
        )

    ax_cpu.set_ylabel("Bandwidth (GB/s)")
    ax_cpu.set_xlabel("Problem size N (elements)")
    ymax_cpu = max(max(data[m]) for m in cpu_methods)
    if cpu_roof_gbps is not None and math.isfinite(cpu_roof_gbps):
        ymax_cpu = max(ymax_cpu, cpu_roof_gbps)
    ax_cpu.set_ylim(0, ymax_cpu * 1.18)

    if cpu_roof_gbps is not None and math.isfinite(cpu_roof_gbps):
        roof_color = "#111111"
        ax_cpu.axhline(
            cpu_roof_gbps,
            color=roof_color,
            linewidth=0.9,
            linestyle=(0, (3, 2)),
            alpha=0.55,
            zorder=0,
        )
        roof_txt = cpu_roof_label or f"STREAM: {cpu_roof_gbps:.2f} GB/s"
        ax_cpu.text(
            0.99,
            cpu_roof_gbps,
            roof_txt,
            transform=ax_cpu.get_yaxis_transform(),
            ha="right",
            va="bottom",
            color=roof_color,
            alpha=0.75,
        )
    ax_cpu.text(
        0.01,
        0.98,
        "(b)",
        transform=ax_cpu.transAxes,
        ha="left",
        va="top",
    )
    ax_cpu.legend(
        loc="upper left",
        ncol=2 if column == "double" else 1,
        handlelength=1.6,
        columnspacing=0.9,
        handletextpad=0.5,
    )

    tag = "_roof" if (gpu_roof_gbps is not None or cpu_roof_gbps is not None) else ""
    out_stem = out_dir / f"fig_bandwidth_vs_n_ieee_{column}col{tag}"
    _save_all(fig, out_stem)
    plt.close(fig)
    return out_stem.with_suffix(".pdf")


def plot_bandwidth_bar_max_n(
    n_values: List[int],
    methods: List[str],
    data: Dict[str, List[float]],
    out_dir: Path,
    column: str,
    gpu_roof_gbps: float | None = None,
    cpu_roof_gbps: float | None = None,
) -> Path:
    fig_w = SINGLE_COL_IN if column == "single" else DOUBLE_COL_IN
    # 11 bars; keep readable while staying compact.
    fig_h = 3.9 if column == "single" else 3.6

    n_max = max(n_values)
    idx = n_values.index(n_max)

    ordered = _method_order(methods)
    pairs = [(m, data[m][idx]) for m in ordered]
    # Sort by bandwidth descending for intuitive ranking.
    pairs.sort(key=lambda x: (float("-inf") if math.isnan(x[1]) else x[1]), reverse=True)

    labels = [_pretty_label(m) for m, _ in pairs]
    values = [v for _, v in pairs]

    def bar_color(m: str) -> str:
        if m == "gpu_v8":
            return "#1f77b4"
        if m == "gpu_cub":
            return "#d95f02"
        if m.startswith("cpu_"):
            return "#7f7f7f"
        return "#b0b0b0"

    colors = [bar_color(m) for m, _ in pairs]

    fig, ax = plt.subplots(1, 1, figsize=(fig_w, fig_h))
    y_pos = list(range(len(pairs)))
    ax.barh(y_pos, values, color=colors, edgecolor="#333333", linewidth=0.35)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()  # best on top

    ax.set_xlabel("Bandwidth (GB/s)")
    # IEEE figures typically avoid in-figure titles; put this info in the caption instead.
    ax.grid(True, axis="x", which="major")

    vmax = max(v for v in values if not math.isnan(v))
    ax.set_xlim(0, vmax * 1.22)

    def roof_for_method(m: str) -> float | None:
        if m.startswith("gpu_"):
            return gpu_roof_gbps
        if m.startswith("cpu_"):
            return cpu_roof_gbps
        return None

    # Value + utilization labels (if roof provided)
    for i, (m, v) in enumerate(pairs):
        if math.isnan(v):
            continue
        roof = roof_for_method(m)
        util_txt = ""
        if roof is not None and math.isfinite(roof) and roof > 0:
            util = 100.0 * v / roof
            util_txt = f" ({util:.1f}%)"
        ax.text(
            v + vmax * 0.01,
            i,
            f"{v:.1f}{util_txt}",
            va="center",
            ha="left",
        )

    tag = "_roof" if (gpu_roof_gbps is not None or cpu_roof_gbps is not None) else ""
    out_stem = out_dir / f"fig_bandwidth_rank_at_maxN_ieee_{column}col{tag}"
    _save_all(fig, out_stem)
    plt.close(fig)
    return out_stem.with_suffix(".pdf")


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot benchmark_results.csv for IEEE papers.")
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_CSV,
        help="Path to benchmark_results.csv (default: scripts/benchmark_results.csv).",
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for figures (PDF + PNG). (default: scripts/imgs)",
    )
    parser.add_argument(
        "--column",
        choices=["single", "double"],
        default="double",
        help="IEEE column width. 'single'~3.5in, 'double'~7.16in.",
    )
    parser.add_argument(
        "--font_size",
        type=int,
        default=8,
        help="Base font size (pt). IEEE typically 8–10pt depending on figure size.",
    )
    parser.add_argument(
        "--gpu_roof_gbps",
        type=float,
        default=None,
        help="Optional GPU bandwidth roof (GB/s) to overlay as a dashed line.",
    )
    parser.add_argument(
        "--cpu_roof_gbps",
        type=float,
        default=None,
        help="Optional CPU bandwidth roof (GB/s) to overlay as a dashed line.",
    )
    parser.add_argument(
        "--gpu_roof_label",
        type=str,
        default=None,
        help="Optional label for GPU roof line (e.g., 'RTX 2080 Ti peak: 616 GB/s').",
    )
    parser.add_argument(
        "--cpu_roof_label",
        type=str,
        default=None,
        help="Optional label for CPU roof line (e.g., 'STREAM Triad: 43.97 GB/s').",
    )

    args = parser.parse_args()

    _setup_ieee_rc(font_size=args.font_size)

    input_csv = args.input
    # If user passed a relative path that doesn't exist from CWD, try resolving relative to this script.
    if not input_csv.exists() and not input_csv.is_absolute():
        alt = SCRIPT_DIR / input_csv
        if alt.exists():
            input_csv = alt

    n_values, methods, data = _read_results_csv(input_csv)

    # Deterministic legend / consistent ordering
    methods = _method_order(methods)

    pdf1 = plot_bandwidth_vs_n(
        n_values,
        methods,
        data,
        args.out_dir,
        args.column,
        gpu_roof_gbps=args.gpu_roof_gbps,
        cpu_roof_gbps=args.cpu_roof_gbps,
        gpu_roof_label=args.gpu_roof_label,
        cpu_roof_label=args.cpu_roof_label,
    )
    pdf2 = plot_bandwidth_bar_max_n(
        n_values,
        methods,
        data,
        args.out_dir,
        args.column,
        gpu_roof_gbps=args.gpu_roof_gbps,
        cpu_roof_gbps=args.cpu_roof_gbps,
    )

    print(f"[OK] Saved: {pdf1}")
    print(f"[OK] Saved: {pdf2}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


