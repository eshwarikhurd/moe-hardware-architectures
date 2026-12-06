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


# ---------------------------------------------------------------------------
# Simulation figures (from results/sweep/results.csv)
# ---------------------------------------------------------------------------

AQUA = "#00b894"
YELLOW = "#f2a600"
POLICY_STYLE = {
    "lru": dict(color=ORANGE, marker="s", label="LRU"),
    "lru_prefetch": dict(color=BLUE, marker="o", label="LRU + predictor prefetch"),
}
TIER_NAME = {"pcie_gen4": "PCIe Gen4, 32 GB/s", "ddr_to_hbm": "DDR→HBM, 1 TB/s (SN40L)"}
PLACEMENT_NAME = {"random": "random", "topology_aware": "topology-aware"}


def _pct_axis(ax, fractions):
    ax.set_xscale("log", base=2)
    ax.set_xticks(fractions)
    ax.set_xticklabels([f"{f * 100:g}%" for f in fractions])
    ax.minorticks_off()


def hit_rate_vs_cache(res: pd.DataFrame, out: Path, devices: int = 8) -> None:
    """Fast-tier hit rate vs fast-tier size; rows = domain, columns = batch size."""
    r = res[(res.placement == "random") & (res.num_devices == devices)]
    r = r[r.slow_tier == r.slow_tier.iloc[0]]  # hit rate does not depend on the slow tier
    domains, batches = _domains(r), sorted(r.batch_size.unique())
    fractions = sorted(r.fast_tier_fraction.unique())
    fig, axes = plt.subplots(
        len(domains),
        len(batches),
        figsize=(2.5 * len(batches), 2.1 * len(domains)),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    for i, d in enumerate(domains):
        for j, b in enumerate(batches):
            ax = axes[i, j]
            for pol, style in POLICY_STYLE.items():
                part = r[(r.domain == d) & (r.batch_size == b) & (r.cache_policy == pol)]
                part = part.sort_values("fast_tier_fraction")
                ax.plot(part.fast_tier_fraction, part.hit_rate * 100, ms=4, **style)
            _pct_axis(ax, fractions)
            ax.set_ylim(-3, 103)
            ax.set_title(f"{d}, batch {b}")
            if i == len(domains) - 1:
                ax.set_xlabel("fast tier size (% of experts)")
        axes[i, 0].set_ylabel("hit rate (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.05))
    fig.tight_layout()
    save(fig, out, "fig_sim_hit_rate")


def time_vs_cache(res: pd.DataFrame, out: Path, domain: str = "prose", devices: int = 8) -> None:
    """Time per layer vs fast-tier size; rows = slow tier, columns = batch size (log y)."""
    r = res[(res.placement == "random") & (res.num_devices == devices) & (res.domain == domain)]
    tiers = [t for t in TIER_NAME if t in set(r.slow_tier)]
    batches = sorted(r.batch_size.unique())
    fractions = sorted(r.fast_tier_fraction.unique())
    fig, axes = plt.subplots(
        len(tiers),
        len(batches),
        figsize=(2.5 * len(batches), 2.2 * len(tiers)),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    for i, tier in enumerate(tiers):
        for j, b in enumerate(batches):
            ax = axes[i, j]
            for pol, style in POLICY_STYLE.items():
                part = r[(r.slow_tier == tier) & (r.batch_size == b) & (r.cache_policy == pol)]
                part = part.sort_values("fast_tier_fraction")
                ax.plot(part.fast_tier_fraction, part.time_per_layer_us, ms=4, **style)
            _pct_axis(ax, fractions)
            ax.set_yscale("log")
            ax.set_title(f"{TIER_NAME[tier]}\nbatch {b}", fontsize=9)
            if i == len(tiers) - 1:
                ax.set_xlabel("fast tier size (% of experts)")
        axes[i, 0].set_ylabel("time per layer (µs)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout()
    save(fig, out, f"fig_sim_time_vs_cache_{domain}")


def time_breakdown(
    res: pd.DataFrame,
    out: Path,
    domain: str = "prose",
    batch: int = 64,
    fraction: float = 0.125,
    devices: int = 8,
) -> None:
    """Stacked time per layer for the 2x2 grid, one panel per slow tier."""
    parts = [
        ("compute_us", "compute (HBM reads)", BLUE),
        ("all_to_all_us", "all-to-all", ORANGE),
        ("demand_loads_us", "demand loads (misses)", AQUA),
        ("exposed_prefetch_us", "prefetch not hidden", YELLOW),
    ]
    r = res[
        (res.domain == domain)
        & (res.batch_size == batch)
        & (res.fast_tier_fraction == fraction)
        & (res.num_devices == devices)
    ]
    tiers = [t for t in TIER_NAME if t in set(r.slow_tier)]
    combos = [(p, c) for p in PLACEMENT_NAME for c in POLICY_STYLE]
    names = [
        f"{PLACEMENT_NAME[p]} + {POLICY_STYLE[c]['label'].replace('LRU + predictor ', '')}"
        for p, c in combos
    ]
    fig, axes = plt.subplots(1, len(tiers), figsize=(4.2 * len(tiers), 2.4), squeeze=False)
    for ax, tier in zip(axes[0], tiers, strict=True):
        for y, (p, c) in enumerate(combos):
            row = r[(r.slow_tier == tier) & (r.placement == p) & (r.cache_policy == c)].iloc[0]
            left = 0.0
            for col, label, color in parts:
                ax.barh(
                    y,
                    row[col],
                    left=left,
                    color=color,
                    height=0.6,
                    label=label,
                    edgecolor="white",
                    linewidth=1,
                )
                left += row[col]
            ax.text(left, y, f" {left:,.0f}", va="center", color=INK, fontsize=8)
        ax.set_yticks(range(len(combos)), names)
        ax.invert_yaxis()
        ax.set_title(TIER_NAME[tier], fontsize=9)
        ax.set_xlabel("time per layer (µs)")
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, ax.get_xlim()[1] * 1.15)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles[: len(parts)],
        labels[: len(parts)],
        loc="upper center",
        ncol=len(parts),
        bbox_to_anchor=(0.5, 1.08),
    )
    fig.suptitle(
        f"{domain}, batch {batch}, fast tier {fraction * 100:g}%, {devices} devices",
        y=-0.04,
        fontsize=8,
        color=INK_2,
    )
    fig.tight_layout()
    save(fig, out, f"fig_sim_time_breakdown_{domain}_b{batch}")


def placement_tradeoff(res: pd.DataFrame, out: Path, devices: int = 8) -> None:
    """All experts resident: all-to-all bytes, load imbalance and time, random vs
    topology-aware placement."""
    r = res[
        (res.fast_tier_fraction == 1.0) & (res.cache_policy == "lru") & (res.num_devices == devices)
    ]
    r = r[r.slow_tier == r.slow_tier.iloc[0]]  # nothing is loaded, so the tier is irrelevant
    groups = [(d, b) for d in _domains(r) for b in sorted(r.batch_size.unique())]
    metrics = [
        ("a2a_KB_per_token_layer", "all-to-all KB per token per layer"),
        ("load_imbalance", "load imbalance (max / mean)"),
        ("time_per_layer_us", "time per layer (µs)"),
    ]
    x = np.arange(len(groups))
    w = 0.38
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.4 * len(metrics), 2.6))
    for ax, (col, label) in zip(axes, metrics, strict=True):
        for k, (pl, color) in enumerate([("random", ORANGE), ("topology_aware", BLUE)]):
            vals = [
                r[(r.domain == d) & (r.batch_size == b) & (r.placement == pl)][col].iloc[0]
                for d, b in groups
            ]
            ax.bar(
                x + (k - 0.5) * w,
                vals,
                w,
                color=color,
                label=PLACEMENT_NAME[pl],
                edgecolor="white",
                linewidth=1,
            )
        ax.set_xticks(x, [f"{d}\nB={b}" for d, b in groups], fontsize=7)
        ax.set_title(label, fontsize=9)
        ax.grid(axis="x", visible=False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    save(fig, out, "fig_sim_placement_tradeoff")


def simulation_figures(res: pd.DataFrame, out: Path) -> None:
    hit_rate_vs_cache(res, out)
    for domain in _domains(res):
        time_vs_cache(res, out, domain)
        time_breakdown(res, out, domain)
    placement_tradeoff(res, out)
