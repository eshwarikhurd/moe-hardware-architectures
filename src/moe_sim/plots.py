"""Report figures (static PNG + PDF, light background for print).

Colors: series 1 = blue (our measurement / technique), series 2 = orange (baseline).
Magnitude maps use one blue ramp; lift uses blue <- gray -> orange around 1.0.
Domains are shown as side-by-side panels with a shared y-axis, never as extra colors.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

BLUE = "#257de0"
ORANGE = "#f47230"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e6e6e6"
NEUTRAL = "#e8e8e8"
SEQUENTIAL = LinearSegmentedColormap.from_list("seq_blue", ["#f4f8fd", "#9cc3ef", BLUE, "#0b3c78"])
DIVERGING = LinearSegmentedColormap.from_list("div", ["#0b3c78", BLUE, NEUTRAL, ORANGE, "#8a3208"])

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.edgecolor": INK_2,
        "axes.labelcolor": INK,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "legend.frameon": False,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "lines.linewidth": 1.6,
    }
)


def save(fig, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)


def _domains(df: pd.DataFrame) -> list[str]:
    return list(dict.fromkeys(df["domain"]))


def popularity_ranked(pop: pd.DataFrame, out: Path) -> None:
    """Expert share by popularity rank: one thin line per layer, median in blue."""
    domains = _domains(pop)
    fig, axes = plt.subplots(1, len(domains), figsize=(3.3 * len(domains), 2.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, d in zip(axes, domains, strict=True):
        part = pop[pop["domain"] == d]
        mat = np.stack([np.sort(g["share"].to_numpy())[::-1] for _, g in part.groupby("layer")])
        ranks = np.arange(1, mat.shape[1] + 1)
        for row in mat:
            ax.plot(ranks, row * 100, color=INK_2, alpha=0.18, lw=0.8)
        ax.plot(ranks, np.median(mat, axis=0) * 100, color=BLUE, lw=2)
        ax.axhline(100 / mat.shape[1], color=INK_2, ls="--", lw=1)
        ax.set_title(d)
        ax.set_xlabel("expert rank (busiest first)")
        ax.text(ranks[2], np.median(mat, axis=0)[2] * 100, "  median layer", color=INK, va="bottom")
        ax.text(ranks[-1], 100 / mat.shape[1], "uniform", color=INK_2, ha="right", va="bottom")
    axes[0].set_ylabel("share of selections (%)")
    save(fig, out, "fig_popularity_ranked")


def popularity_heatmap(pop: pd.DataFrame, out: Path) -> None:
    """Layer x expert share, one panel per domain, shared color scale."""
    domains = _domains(pop)
    vmax = pop["share"].max() * 100
    fig, axes = plt.subplots(
        1, len(domains), figsize=(3.6 * len(domains), 2.6), sharey=True, layout="constrained"
    )
    axes = np.atleast_1d(axes)
    im = None
    for ax, d in zip(axes, domains, strict=True):
        mat = pop[pop["domain"] == d].pivot(index="layer", columns="expert", values="share")
        im = ax.imshow(mat.to_numpy() * 100, aspect="auto", cmap=SEQUENTIAL, vmin=0, vmax=vmax)
        ax.set_title(d)
        ax.set_xlabel("expert id")
        ax.grid(False)
    axes[0].set_ylabel("layer")
    axes[0].set_yticks(range(0, len(mat), 3))
    fig.colorbar(im, ax=axes, label="share of selections (%)", shrink=0.9)
    save(fig, out, "fig_popularity_heatmap")


def _paired_lines(
    per_layer: pd.DataFrame,
    ours: str,
    base: str,
    labels: tuple[str, str],
    ylabel: str,
    xlabel: str,
    out: Path,
    name: str,
) -> None:
    domains = _domains(per_layer)
    fig, axes = plt.subplots(1, len(domains), figsize=(3.3 * len(domains), 2.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, d in zip(axes, domains, strict=True):
        part = per_layer[(per_layer["domain"] == d)].dropna(subset=[ours, base])
        ax.plot(part["layer"], part[ours] * 100, color=BLUE, marker="o", ms=4, label=labels[0])
        ax.plot(part["layer"], part[base] * 100, color=ORANGE, marker="s", ms=4, label=labels[1])
        ax.set_title(d)
        ax.set_xlabel(xlabel)
        ax.set_ylim(0, 100)
    axes[0].set_ylabel(ylabel)
    handles, lbls = axes[0].get_legend_handles_labels()
    fig.legend(handles, lbls, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.13))
    save(fig, out, name)


def cooccurrence_lift(lift: np.ndarray, layer: int, out: Path) -> None:
    """log2 lift between expert pairs at one layer, experts ordered so clusters sit together."""
    with np.errstate(divide="ignore", invalid="ignore"):
        log_lift = np.log2(lift)
    filled = np.nan_to_num(log_lift, nan=0.0, neginf=-3.0, posinf=3.0)
    # Spectral ordering: sort experts by the leading eigenvector of the lift matrix.
    _, vecs = np.linalg.eigh(filled)
    order = np.argsort(vecs[:, -1])
    mat = np.clip(filled[np.ix_(order, order)], -3, 3)
    fig, ax = plt.subplots(figsize=(3.6, 3.1), layout="constrained")
    im = ax.imshow(mat, cmap=DIVERGING, norm=TwoSlopeNorm(0, -3, 3))
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("expert (reordered so co-chosen experts are adjacent)")
    ax.set_title(f"layer {layer}: experts chosen together")
    bar = fig.colorbar(im, ax=ax, shrink=0.85, ticks=[-3, -1, 0, 1, 3])
    # log2 scale: -3 = 1/8x, -1 = 1/2x, 0 = 1x, 1 = 2x, 3 = 8x
    bar.ax.set_yticklabels(["≤⅛×", "½×", "1× (indep.)", "2×", "≥8×"])
    save(fig, out, "fig_cooccurrence_lift")


def characterization_figures(
    tables: dict[str, pd.DataFrame], lift: np.ndarray, layer: int, m: int, out: Path
) -> None:
    popularity_ranked(tables["popularity"], out)
    popularity_heatmap(tables["popularity"], out)
    _paired_lines(
        tables["per_layer"],
        "reuse_prev_token",
        "reuse_shuffled",
        ("real token order", "shuffled order (no locality)"),
        "experts shared with previous token (%)",
        "layer",
        out,
        "fig_reuse",
    )
    _paired_lines(
        tables["per_layer"],
        "predictor_recall",
        "popular_recall",
        (f"transition table, top {m}", f"most popular {m} (baseline)"),
        "layer N+1 experts predicted (%)",
        "layer N (predicting N+1)",
        out,
        "fig_predictability",
    )
    cooccurrence_lift(lift, layer, out)
