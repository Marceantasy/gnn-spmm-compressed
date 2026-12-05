#!/usr/bin/env python
"""Plots generated *only* from results/*.csv (task 2.6).

    python scripts/plot_results.py                 # latest spmm CSV per dataset
    python scripts/plot_results.py --all           # every spmm CSV in results/
    python scripts/plot_results.py results/spmm_arxiv_20261204-1837.csv

For each CSV, writes results/plots/<csv stem>_{time,slowdown,gbs}.png:

  time         median time vs F (log–log), p10–p90 as a thin band
  slowdown     median time / best cuSPARSE algorithm at the same F (1.0 = parity)
  gbs          effective GB/s under the gather model, with the theoretical peak
  compression  (only if bit-packed rows exist) time(bit-packed, b) / time(CSR32) vs F
  bytes        (idem) storage bytes per edge of each format (index + values + rowptr)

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
    _finish(fig, ax, items, p, note + " · gather: nnz·F·4 B de X + formato + Y (docs/SETUP.md)")
    outs.append(p)

    outs += plot_compression(raw, csv, out_dir, note)
    return outs


# Ordinal ramp for bit-packed widths (validated with validate_palette.js --ordinal):
# darker = narrower = more compressed.
WIDTH_RAMP = {32: "#84b9f3", 24: "#338ced", 18: "#0f4a96"}
WIDTH_MARKERS = {32: "o", 24: "s", 18: "v"}
FORMAT_LABELS = {
    "csr32_binary": "CSR32 binario",
    "bitpacked": "Bit-packed",
    "bitpacked_b24": "Bit-packed b=24",
    "bitpacked_b32": "Bit-packed b=32",
    "csr32_values": "CSR32 + valores",
    "cusparse_default": "cuSPARSE / torch (int32 + valores)",
}


def plot_compression(raw: pd.DataFrame, csv: Path, out_dir: Path, note: str) -> list[Path]:
    """Bit-packed vs CSR32 (same kernel; only the index source differs) and bytes/edge."""
    from metrics import add_metrics, bitpacked_width

    df = raw if "bytes_per_edge_format" in raw else add_metrics(raw)
    bp = df[df.method.str.startswith("bitpacked")]
    if bp.empty:
        return []
    dataset = df.dataset.iloc[0]
    csr = df[df.method == "csr32_binary"].set_index("F").median_ms
    Fs = sorted(bp.F.unique())
    outs = []

    fig, ax = plt.subplots(figsize=(8, 4.8))
    _style(ax, f"Bit-packed vs. CSR32 en {dataset}: tiempo relativo (menor es mejor)",
           "tiempo bit-packed / tiempo CSR32")
    ax.axhline(1.0, color=REF_LINE, linewidth=1, linestyle="--", zorder=1)
    items = []
    for method in sorted(bp.method.unique(), key=lambda m: -int(bitpacked_width(m, df.n.iloc[0]))):
        s = bp[bp.method == method].sort_values("F")
        b = int(bitpacked_width(method, s.n.iloc[0]))
        color, marker = WIDTH_RAMP.get(b, TEXT_2), WIDTH_MARKERS.get(b, "D")
        label = f"b = {b}" + (" (⌈log₂ n⌉)" if method == "bitpacked" else "")
        y = (s.set_index("F").median_ms / csr).loc[s.F].to_numpy()
        ax.plot(s.F, y, color=color, linewidth=2, marker=marker, markersize=6.5,
                markeredgecolor=SURFACE, markeredgewidth=1.5, label=label, zorder=3)
        items.append((s.F.iloc[-1], y[-1], label, color, marker))
    _x_axis(ax, Fs)
    lo = min(ax.get_ylim()[0], 0.95)
    hi = max(ax.get_ylim()[1], 1.05)
    ax.set_ylim(lo, hi)
    p = out_dir / f"{csv.stem}_compression.png"
    _finish(fig, ax, items, p, note + " · mismo kernel; solo cambia cómo se obtiene el índice")
    outs.append(p)

    # bytes per edge (format storage; independent of F)
    one = df[df.F == df.F.min()]
    order = [m for m in FORMAT_LABELS if m in set(one.method)]
    vals = [float(one[one.method == m].bytes_per_edge_format.iloc[0]) for m in order]
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(order) + 1.6))
    ax.set_facecolor(SURFACE)
    ax.set_title(f"Bytes por arista del formato en {dataset} (índices + valores + rowptr)",
                 loc="left", color=TEXT, fontsize=12, pad=12)
    ypos = np.arange(len(order))[::-1]
    ax.barh(ypos, vals, height=0.6, color=SERIES["csr32_binary"][0], edgecolor=SURFACE, linewidth=2)
    for y, v in zip(ypos, vals):
        ax.annotate(f"{v:.2f} B", xy=(v, y), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=9, color=TEXT)
    ax.set_yticks(ypos)
    ax.set_yticklabels([FORMAT_LABELS[m] for m in order], color=TEXT, fontsize=9)
    ax.set_xlabel("bytes / arista", color=TEXT_2, fontsize=10)
    ax.tick_params(colors=TEXT_2, labelsize=9, length=0)
    ax.grid(True, axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(REF_LINE)
    ax.set_xlim(0, max(vals) * 1.15)
    import textwrap

    fig.text(0.01, -0.02, "\n".join(textwrap.wrap(f"Fuente: results/{csv.name}", 150)),
             color=TEXT_2, fontsize=7.5, ha="left", va="top")
    p = out_dir / f"{csv.stem}_bytes.png"
    fig.savefig(p, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    outs.append(p)
    return outs


ORDER_LABELS = {"original": "original", "degree": "grado", "bfs": "BFS", "rcm": "RCM", "cm": "CM"}


def plot_reorder(csv: Path, out_dir: Path = PLOTS) -> list[Path]:
    """Task 5.3: time relative to (original order, CSR32) per order × format, and locality.

    Only CSR32 and bit-packed are drawn: cuSPARSE's entity color (aqua) is not
    CVD-separable from bit-packed's (magenta) in an all-pairs dot plot (ΔE 4.4
    deutan), so it stays in the CSV as context.
    """
    import textwrap

    df = pd.read_csv(csv)
    dataset = df.dataset.iloc[0]
    orders = [o for o in ORDER_LABELS if o in set(df.order)]
    base = df[(df.order == "original") & (df.method == "csr32_binary")].set_index("F").median_ms
    df["rel"] = df.median_ms / df.F.map(base)
    Fs = sorted(df.F.unique())
    gpu = df.gpu.iloc[0] if "gpu" in df else "?"
    note = (f"Fuente: results/{csv.name} · {gpu} · commit {df.git_commit.iloc[0]} · mediana de "
            f"{int(df.reps.iloc[0])} reps · 1.0 = CSR32 con el orden original, por F")
    out_dir.mkdir(parents=True, exist_ok=True)
    outs = []

    series = [("csr32_binary", SERIES["csr32_binary"]), ("bitpacked", SERIES["bitpacked"])]
    fig, axes = plt.subplots(1, len(Fs), figsize=(2.6 * len(Fs) + 1.2, 4.2), sharey=True)
    axes = np.atleast_1d(axes)
    x = np.arange(len(orders))
    for ax, F in zip(axes, Fs):
        ax.set_facecolor(SURFACE)
        ax.axhline(1.0, color=REF_LINE, linewidth=1, linestyle="--", zorder=1)
        for k, (method, (color, marker, label)) in enumerate(series):
            s = df[(df.F == F) & (df.method == method)].set_index("order").reindex(orders)
            ax.plot(x + (k - 0.5) * 0.18, s.rel, linestyle="none", marker=marker, markersize=8,
                    color=color, markeredgecolor=SURFACE, markeredgewidth=1.5, label=label, zorder=3)
        ax.set_title(f"F = {F}", color=TEXT, fontsize=10, loc="left")
        ax.set_xticks(x)
        ax.set_xticklabels([ORDER_LABELS[o] for o in orders], fontsize=9)
        ax.tick_params(colors=TEXT_2, labelsize=9, length=0)
        ax.grid(True, axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(REF_LINE)
    axes[0].set_ylabel("tiempo / (CSR32, orden original)", color=TEXT_2, fontsize=10)
    lo = min(0.95, df[df.method.isin(["csr32_binary", "bitpacked"])].rel.min() * 0.97)
    axes[0].set_ylim(lo, max(1.05, df[df.method.isin(["csr32_binary", "bitpacked"])].rel.max() * 1.03))
    fig.suptitle(f"Reordenamientos en {dataset}: localidad (Δ entre órdenes) vs. compresión (Δ entre formatos)",
                 x=0.01, ha="left", color=TEXT, fontsize=12)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.94), ncol=2, frameon=False,
               fontsize=9, labelcolor=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.text(0.01, -0.02, "\n".join(textwrap.wrap(note, 150)), color=TEXT_2, fontsize=7.5, ha="left", va="top")
    p = out_dir / f"{csv.stem}_reorder.png"
    fig.savefig(p, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    outs.append(p)

    # locality per order (kernel-independent), single series
    loc = df.drop_duplicates("order").set_index("order").reindex(orders)
    vals = (100 * loc.mean_dist_frac).to_numpy()
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(orders) + 1.6))
    ax.set_facecolor(SURFACE)
    ax.set_title(f"Localidad en {dataset}: distancia media |i − j| (% de n; menor es mejor)",
                 loc="left", color=TEXT, fontsize=12, pad=12)
    ypos = np.arange(len(orders))[::-1]
    ax.barh(ypos, vals, height=0.6, color=SERIES["csr32_binary"][0], edgecolor=SURFACE, linewidth=2)
    for y, v, o in zip(ypos, vals, orders):
        ax.annotate(f"{v:.1f} %  (ancho de banda {int(loc.loc[o, 'bandwidth']):,})", xy=(v, y), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=9, color=TEXT)
    ax.set_yticks(ypos)
    ax.set_yticklabels([ORDER_LABELS[o] for o in orders], color=TEXT, fontsize=9)
    ax.set_xlabel("% de n", color=TEXT_2, fontsize=10)
    ax.tick_params(colors=TEXT_2, labelsize=9, length=0)
    ax.grid(True, axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(REF_LINE)
    ax.set_xlim(0, max(vals) * 1.6)
    fig.text(0.01, -0.02, f"Fuente: results/{csv.name} · uniforme al azar ≈ 33.3 %", color=TEXT_2,
             fontsize=7.5, ha="left", va="top")
    p = out_dir / f"{csv.stem}_locality.png"
    fig.savefig(p, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    outs.append(p)
    return outs


# Peak FP32 of the RTX 3050 6GB Laptop (GA107): 20 SMs × 128 FP32 lanes × 2 FLOP (FMA) × clock.
# Clock = 1.725 GHz, the *sustained* SM clock logged by nvidia-smi under load in our
# benchmark runs (the rated boost is 2.1 GHz but this 50 W laptop part never held it).
SM_FP32_LANES = 128
SUSTAINED_SM_GHZ = 1.725


def plot_roofline(csvs: list[Path], out_dir: Path = PLOTS) -> list[Path]:
    """Task 6.2: roofline (performance vs arithmetic intensity) from spmm_* CSVs, one panel each.

    FLOPs = 2·nnz·F for every method (nominal SpMM work, comparable across formats).
    Intensity = FLOPs / gather-model traffic (realistic when X ≫ L2; ADR-015). A dotted
    line marks the intensity with *perfect* reuse of X (min model, largest F): the
    headroom that locality (Phase 5) can reclaim. cuSPARSE is drawn as a neutral gray
    reference mark (hollow), not as a categorical series (its aqua is not CVD-separable
    from bit-packed's magenta in a scatter).
    """
    import textwrap

    from metrics import add_metrics

    frames = []
    for c in csvs:
        df = pd.read_csv(c)
        if "gbs_gather" not in df:
            df = add_metrics(df)
        df["source"] = c.name
        frames.append(df)
    if not frames:
        return []
    out_dir.mkdir(parents=True, exist_ok=True)
    datasets = [f.dataset.iloc[0] for f in frames]
    fig, axes = plt.subplots(1, len(frames), figsize=(5.2 * len(frames) + 0.6, 4.6), sharey=True)
    axes = np.atleast_1d(axes)
    peak_bw = float(frames[0].peak_bw_gbs.iloc[0])
    sms = int(frames[0].sm_count.iloc[0]) if "sm_count" in frames[0] else 20
    peak_gflops = sms * SM_FP32_LANES * 2 * SUSTAINED_SM_GHZ
    ridge = peak_gflops / peak_bw
    xs = np.logspace(-2, 3, 200)
    marks = [("csr32_binary", SERIES["csr32_binary"][0], "o", True, "CSR32 binario (nuestro)"),
             ("bitpacked", SERIES["bitpacked"][0], "v", True, "Bit-packed (nuestro)"),
             ("cusparse_best", TEXT_2, "D", False, "cuSPARSE, mejor alg. (referencia)")]
    for ax, df, ds in zip(axes, frames, datasets):
        ax.set_facecolor(SURFACE)
        ax.plot(xs, np.minimum(peak_gflops, xs * peak_bw), color=REF_LINE, linewidth=1.5, zorder=1)
        cus = df[df.method.str.startswith("cusparse_")]
        best = cus.loc[cus.groupby("F").median_ms.idxmin()].assign(method="cusparse_best")
        d = pd.concat([df[df.method.isin(["csr32_binary", "bitpacked"])], best])
        d = d.assign(flops=2.0 * d.nnz * d.F)
        d = d.assign(ai=d.flops / d.traffic_gather_bytes, gflops=d.flops / (d.median_ms * 1e-3) / 1e9)
        for method, color, marker, filled, label in marks:
            s_ = d[d.method == method]
            ax.plot(s_.ai, s_.gflops, linestyle="none", marker=marker, markersize=7,
                    markerfacecolor=color if filled else SURFACE, markeredgecolor=color,
                    markeredgewidth=1.5 if not filled else 1.0, label=label, zorder=3)
        Fmax = d.F.max()
        row = d[(d.method == "csr32_binary") & (d.F == Fmax)].iloc[0]
        ai_min = row.flops / row.traffic_min_bytes
        ax.axvline(ai_min, color=REF_LINE, linewidth=1, linestyle=":", zorder=1)
        ax.annotate(f"reuso perfecto de X\n(F={Fmax}): {ai_min:.0f} FLOP/B", xy=(ai_min, 2.0),
                    xytext=(-4, 0), textcoords="offset points", ha="right", fontsize=8, color=TEXT_2)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(1e-2, 1e3)
        ax.set_ylim(1, peak_gflops * 3)
        ax.set_title(ds, loc="left", color=TEXT, fontsize=11)
        ax.set_xlabel("intensidad aritmética [FLOP/byte, modelo gather]", color=TEXT_2, fontsize=9.5)
        ax.tick_params(colors=TEXT_2, labelsize=9, length=0)
        ax.grid(True, which="major", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(REF_LINE)
        ax.annotate(f"{peak_bw:.1f} GB/s", xy=(0.03, 0.03 * peak_bw), rotation=0, fontsize=8, color=TEXT_2,
                    xytext=(0, 6), textcoords="offset points")
        ax.annotate(f"pico FP32 ≈ {peak_gflops/1e3:.1f} TFLOP/s", xy=(ridge * 1.3, peak_gflops), fontsize=8,
                    color=TEXT_2, xytext=(0, 4), textcoords="offset points")
    axes[0].set_ylabel("rendimiento [GFLOP/s]", color=TEXT_2, fontsize=10)
    fig.suptitle("Roofline de la SpMM Â·X: todos los métodos quedan sobre el techo de memoria",
                 x=0.01, ha="left", color=TEXT, fontsize=12)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.94), ncol=3, frameon=False,
               fontsize=9, labelcolor=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    note = ("Fuente: " + ", ".join(f"results/{f.source.iloc[0]}" for f in frames)
            + f" · FLOPs = 2·nnz·F · pico FP32 = {sms} SMs × {SM_FP32_LANES} × 2 × {SUSTAINED_SM_GHZ} GHz "
            "(reloj sostenido medido) · puntos sobre el techo: reuso de X en L2 que el modelo gather no cuenta")
    fig.text(0.01, -0.02, "\n".join(textwrap.wrap(note, 160)), color=TEXT_2, fontsize=7.5, ha="left", va="top")
    p = out_dir / "roofline.png"
    fig.savefig(p, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    return [p]


def select_csvs(paths, all_: bool, results: Path = RESULTS) -> list[Path]:
    if paths:
        return [Path(p) for p in paths]
    csvs = sorted(results.glob("spmm_*.csv")) + sorted(results.glob("reorder_*.csv"))
    if all_:
        return csvs
    latest = {}
    for c in csvs:  # names sort chronologically within (experiment, dataset)
        m = re.match(r"(spmm|reorder)_(.+)_\d{8}-\d{4}", c.stem)
        if m:
            latest[(m.group(1), m.group(2))] = c
    return sorted(latest.values())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="*")
    ap.add_argument("--all", action="store_true", help="every spmm CSV, not just the latest per dataset")
    ap.add_argument("--out-dir", type=Path, default=PLOTS)
    args = ap.parse_args(argv)
    outs = []
    selected = select_csvs(args.csv, args.all)
    for c in selected:
        outs += plot_reorder(c, args.out_dir) if c.name.startswith("reorder_") else plot_csv(c, args.out_dir)
    if not args.csv:  # roofline from the latest spmm CSV of each dataset (with F = 8..256)
        latest = [c for c in select_csvs([], False) if c.name.startswith("spmm_")]
        outs += plot_roofline(latest, args.out_dir)
    for o in outs:
        print(o)
    return outs


if __name__ == "__main__":
    main()
