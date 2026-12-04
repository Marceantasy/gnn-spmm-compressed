#!/usr/bin/env python
"""Plots generated *only* from results/*.csv (task 2.6).

    python scripts/plot_results.py                 # latest spmm CSV per dataset
    python scripts/plot_results.py --all           # every spmm CSV in results/
    python scripts/plot_results.py results/spmm_arxiv_20261204-1837.csv

For each CSV, writes results/plots/<csv stem>_{time,slowdown,gbs}.png:

  time      median time vs F (log–log), p10–p90 as a thin band
  slowdown  median time / best cuSPARSE algorithm at the same F (1.0 = parity)
  gbs       effective GB/s under the gather model, with the theoretical peak

Metric columns are recomputed with bench/metrics.add_metrics when missing
(older CSVs). Colors follow the *method* (fixed slot per method, never by rank),
from the validated reference palette; every line is direct-labeled and has its
own marker shape (secondary encoding: three slots are < 3:1 on white).
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"
PLOTS = RESULTS / "plots"
sys.path.insert(0, str(REPO / "bench"))

# --- palette (reference instance, light mode; validated with validate_palette.js) ---
SURFACE = "#ffffff"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
REF_LINE = "#9c9c9c"

# Fixed entity -> (slot color, marker, label). New methods take the next free slot.
SERIES = {
    "csr32_binary": ("#257de0", "o", "CSR32 binario (nuestro)"),
    "csr32_values": ("#f47230", "s", "CSR32 + valores (nuestro)"),
    "cusparse_best": ("#00b894", "D", "cuSPARSE (mejor alg.)"),
    "torch_sparse": ("#f2a600", "^", "torch.sparse.mm"),
    # Phase 3 / 5 (reserved so colors never shift when they appear):
    "bitpacked": ("#ee7fac", "v", "Bit-packed (nuestro)"),
    "gap": ("#008a17", "P", "Gap por bloques (nuestro)"),
}


def _style(ax, title, ylabel, xlabel="F (columnas de features)"):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", color=TEXT, fontsize=12, pad=26)
    ax.set_xlabel(xlabel, color=TEXT_2, fontsize=10)
    ax.set_ylabel(ylabel, color=TEXT_2, fontsize=10)
    ax.tick_params(colors=TEXT_2, labelsize=9, length=0)
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(REF_LINE)


def _direct_labels(ax, items, min_gap=0.06):
    """Label each line at its right end with a colored marker + text in text ink.

    Labels start at their line's end (axes coords) and are relaxed apart
    symmetrically until no two are closer than ``min_gap``.
    items: list of (x, y, text, color, marker) in data coords.
    """
    if not items:
        return
    to_axes = ax.transAxes.inverted()
    pts = []
    for x, y, text, color, marker in items:
        _, ya = to_axes.transform(ax.transData.transform((x, y)))
        pts.append({"y": ya, "text": text, "color": color, "marker": marker})
    pts.sort(key=lambda p: p["y"])
    for _ in range(200):  # symmetric relaxation
        moved = False
        for a, b in zip(pts, pts[1:]):
            deficit = min_gap - (b["y"] - a["y"])
            if deficit > 1e-6:
                a["y"] -= deficit / 2
                b["y"] += deficit / 2
                moved = True
        if not moved:
            break
    lo, hi = pts[0]["y"], pts[-1]["y"]
    shift = (0.02 - lo) if lo < 0.02 else (0.98 - hi) if hi > 0.98 else 0.0
    for p in pts:
        y = p["y"] + shift
        if p["marker"] == "--":  # reference line (e.g. peak): dashed glyph, no marker
            ax.plot([1.005, 1.03], [y, y], transform=ax.transAxes, color=p["color"],
                    linewidth=1, linestyle="--", clip_on=False)
        else:
            ax.plot([1.02], [y], transform=ax.transAxes, marker=p["marker"], color=p["color"],
                    markersize=6, markeredgecolor=SURFACE, clip_on=False, linestyle="none")
        ax.annotate(p["text"], xy=(1.04, y), xycoords="axes fraction", va="center", ha="left",
                    fontsize=9, color=TEXT, annotation_clip=False)


def _nice_below(v: float) -> float:
    """Largest 1-2-5 × 10^k value <= v (so a log axis shows a tick under the lowest point)."""
    k = np.floor(np.log10(v))
    for m in (5, 2, 1):
        if m * 10**k <= v:
            return float(m * 10**k)
    return float(10**k)


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Add metric columns if missing and fold the cuSPARSE algorithms into their best one."""
    from metrics import add_metrics

    if "gbs_gather" not in df.columns:
        df = add_metrics(df)
    cus = df[df.method.str.startswith("cusparse_")]
    best = cus.loc[cus.groupby("F").median_ms.idxmin()].copy()
    best["best_alg"] = best.method.str.removeprefix("cusparse_")
    best["method"] = "cusparse_best"
    keep = df[df.method.isin(SERIES)]
    return pd.concat([keep, best], ignore_index=True).sort_values(["method", "F"])


def _x_axis(ax, Fs):
    ax.set_xscale("log", base=2)
    ax.set_xticks(Fs)
    ax.set_xticklabels([str(f) for f in Fs])
    ax.minorticks_off()


def _lines(ax, d, ycol, band=None):
    items = []
    for method, (color, marker, label) in SERIES.items():
        s = d[d.method == method]
        if s.empty:
            continue
        x, y = s.F.to_numpy(), s[ycol].to_numpy()
        if band is not None:
            ax.fill_between(x, s[band[0]], s[band[1]], color=color, alpha=0.15, linewidth=0)
        ax.plot(x, y, color=color, linewidth=2, marker=marker, markersize=6.5,
                markeredgecolor=SURFACE, markeredgewidth=1.5, label=label, zorder=3)
        items.append((x[-1], y[-1], label, color, marker))
    return items


def _finish(fig, ax, items, path, note):
    _direct_labels(ax, items)
    # Legend in one row between title and plot, never over the data.
    n_series = sum(1 for it in items if it[4] != "--")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=max(n_series, 1), frameon=False,
              fontsize=8.5, labelcolor=TEXT, handlelength=1.8, columnspacing=1.2,
              borderaxespad=0.2)
    import textwrap

    fig.text(0.01, -0.02, "\n".join(textwrap.wrap(note, 150)), color=TEXT_2, fontsize=7.5,
             ha="left", va="top")
    fig.savefig(path, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def plot_csv(csv: Path, out_dir: Path = PLOTS) -> list[Path]:
    raw = pd.read_csv(csv)
    d = prepare(raw)
    dataset = raw.dataset.iloc[0]
    Fs = sorted(d.F.unique())
    gpu = raw.gpu.iloc[0] if "gpu" in raw else "?"
    commit = raw.git_commit.iloc[0] if "git_commit" in raw else "?"
    algs = ", ".join(f"F={r.F}: {r.best_alg}" for r in d[d.method == "cusparse_best"].itertuples())
    note = (f"Fuente: results/{csv.name} · {gpu} · commit {commit} · mediana de "
            f"{int(raw.reps.iloc[0])} reps · mejor alg. cuSPARSE por F: {algs}")
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = csv.stem
    outs = []

    # 1. time
    fig, ax = plt.subplots(figsize=(8, 4.8))
    _style(ax, f"SpMM Â·X en {dataset}: tiempo (mediana, banda p10–p90)", "tiempo [ms]")
    items = _lines(ax, d, "median_ms", band=("p10_ms", "p90_ms"))
    ax.set_yscale("log")
    from matplotlib.ticker import FuncFormatter, LogLocator

    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.set_ylim(_nice_below(d.p10_ms.min()), d.p90_ms.max() * 1.15)
    _x_axis(ax, Fs)
    p = out_dir / f"{stem}_time.png"
    _finish(fig, ax, items, p, note)
    outs.append(p)

    # 2. slowdown vs best cuSPARSE
    base = d[d.method == "cusparse_best"].set_index("F").median_ms
    d2 = d.copy()
    d2["slowdown"] = d2.median_ms / d2.F.map(base)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    _style(ax, f"SpMM en {dataset}: tiempo relativo al mejor cuSPARSE (menor es mejor)",
           "tiempo / tiempo cuSPARSE")
    ax.axhline(1.0, color=REF_LINE, linewidth=1, linestyle="--", zorder=1)
    items = _lines(ax, d2, "slowdown")
    _x_axis(ax, Fs)
    ax.set_ylim(bottom=0)
    p = out_dir / f"{stem}_slowdown.png"
    _finish(fig, ax, items, p, note)
    outs.append(p)

    # 3. GB/s (gather model)
    peak = float(raw.peak_bw_gbs.iloc[0]) if "peak_bw_gbs" in raw else np.nan
    fig, ax = plt.subplots(figsize=(8, 4.8))
    _style(ax, f"SpMM en {dataset}: ancho de banda efectivo (modelo gather)", "GB/s")
    items = _lines(ax, d, "gbs_gather")
    if np.isfinite(peak):
        ax.axhline(peak, color=REF_LINE, linewidth=1, linestyle="--", zorder=1)
        # Labeled in the direct-label column (never over the data): lines can sit on it.
        items.append((Fs[-1], peak, f"pico teórico {peak:.1f} GB/s", REF_LINE, "--"))
    _x_axis(ax, Fs)
    ax.set_ylim(0, max(d.gbs_gather.max(), peak if np.isfinite(peak) else 0) * 1.12)
    p = out_dir / f"{stem}_gbs.png"
    _finish(fig, ax, items, p, note + " · gather: nnz·F·4 B de X + formato + Y (AGENTS.md)")
    outs.append(p)
    return outs


def select_csvs(paths, all_: bool, results: Path = RESULTS) -> list[Path]:
    if paths:
        return [Path(p) for p in paths]
    csvs = sorted(results.glob("spmm_*.csv"))
    if all_:
        return csvs
    latest = {}
    for c in csvs:  # names sort chronologically within a dataset
        m = re.match(r"spmm_(.+)_\d{8}-\d{4}", c.stem)
        if m:
            latest[m.group(1)] = c
    return sorted(latest.values())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="*")
    ap.add_argument("--all", action="store_true", help="every spmm CSV, not just the latest per dataset")
    ap.add_argument("--out-dir", type=Path, default=PLOTS)
    args = ap.parse_args(argv)
    outs = []
    for c in select_csvs(args.csv, args.all):
        outs += plot_csv(c, args.out_dir)
    for o in outs:
        print(o)
    return outs


if __name__ == "__main__":
    main()
