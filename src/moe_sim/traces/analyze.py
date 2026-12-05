"""Stage 2: characterize a routing trace (feeds report Section 3).

Four measurements, each split by domain (prose, code):

1. **Popularity**: how unevenly tokens spread over the 64 experts of each layer.
   Reported as the share of selections taken by the 8 busiest experts (uniform = 12.5%)
   and the normalized entropy (1.0 = perfectly even).
2. **Temporal reuse**: what fraction of token t's experts were also chosen for token t-1
   at the same layer and in the same sequence. Compared with the same tokens in shuffled
   order, which keeps popularity but removes any short-term locality.
3. **Cross-layer predictability**: how many of layer N+1's experts the transition-table
   predictor (``moe_sim.predictor``) gets right from layer N's choices. It is fitted on the
   first ``train_fraction`` of each domain and scored on the rest. The baseline always
   predicts the experts that were most popular at that layer in the same domain's training
   part. That is a stronger baseline than popularity over both domains, which is skewed
   toward code's very busy experts and scores below chance on prose.
4. **Co-occurrence**: how often two experts are picked by the same token, as lift
   (observed / expected if the two were independent). Topology-aware placement uses this.

Usage::

    python -m moe_sim.traces.analyze --config configs/base.yaml --out results/characterization
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from moe_sim.config import load_config
from moe_sim.predictor import TransitionPredictor, one_hot
from moe_sim.traces.schema import read_trace, to_arrays

# ---------------------------------------------------------------------------
# Measurements (pure numpy; experts arrays have shape (tokens, layers, k))
# ---------------------------------------------------------------------------


def popularity(experts: np.ndarray, num_experts: int) -> np.ndarray:
    """Selections per expert, shape ``(layers, num_experts)``."""
    return np.stack(
        [
            np.bincount(experts[:, layer].ravel(), minlength=num_experts)
            for layer in range(experts.shape[1])
        ]
    )


def top_share(counts: np.ndarray, n: int) -> np.ndarray:
    """Per layer, the fraction of all selections that go to the ``n`` busiest experts."""
    top = np.sort(counts, axis=1)[:, ::-1][:, :n].sum(axis=1)
    return top / counts.sum(axis=1)


def normalized_entropy(counts: np.ndarray) -> np.ndarray:
    """Per layer, entropy of the expert distribution divided by its maximum (log E)."""
    p = counts / counts.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -np.where(p > 0, p * np.log(p), 0.0).sum(axis=1)
    return h / np.log(counts.shape[1])


def overlap_with_previous(experts: np.ndarray, seq_id: np.ndarray) -> np.ndarray:
    """Per layer, mean of ``|S_t ∩ S_(t-1)| / k`` over tokens whose predecessor is in the
    same sequence."""
    k = experts.shape[2]
    same_seq = seq_id[1:] == seq_id[:-1]
    out = []
    for layer in range(experts.shape[1]):
        cur, prev = experts[1:, layer], experts[:-1, layer]
        hits = (cur[:, :, None] == prev[:, None, :]).any(axis=2).sum(axis=1) / k
        out.append(hits[same_seq].mean() if same_seq.any() else np.nan)
    return np.array(out)


def shuffled_overlap(
    experts: np.ndarray, seq_id: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """``overlap_with_previous`` after shuffling token order (keeps popularity, drops locality)."""
    perm = rng.permutation(len(experts))
    return overlap_with_previous(experts[perm], np.zeros_like(seq_id))


def prediction_recall(predictor: TransitionPredictor, experts: np.ndarray, m: int) -> np.ndarray:
    """For layers N = 0..L-2: mean fraction of layer N+1's experts found in the ``m``
    predicted from layer N."""
    k = experts.shape[2]
    out = []
    for layer in range(experts.shape[1] - 1):
        pred = predictor.predict_batch(layer, experts[:, layer], m)
        actual = experts[:, layer + 1]
        hits = (actual[:, :, None] == pred[:, None, :]).any(axis=2).sum(axis=1)
        out.append((hits / k).mean())
    return np.array(out)


def popularity_recall(train: np.ndarray, test: np.ndarray, num_experts: int, m: int) -> np.ndarray:
    """Baseline for ``prediction_recall``: always predict layer N+1's ``m`` most popular
    experts from the training part."""
    counts = popularity(train, num_experts)
    k = test.shape[2]
    out = []
    for layer in range(test.shape[1] - 1):
        top = np.argsort(-counts[layer + 1], kind="stable")[:m]
        hits = np.isin(test[:, layer + 1], top).sum(axis=1)
        out.append((hits / k).mean())
    return np.array(out)


def cooccurrence(experts_at_layer: np.ndarray, num_experts: int) -> np.ndarray:
    """``C[i, j]`` = number of tokens that chose both ``i`` and ``j`` (diagonal = popularity)."""
    hot = one_hot(experts_at_layer, num_experts)
    return hot.T @ hot


def lift(co: np.ndarray, num_tokens: int) -> np.ndarray:
    """Observed co-occurrence divided by what independence predicts (1.0 = independent)."""
    n = np.diag(co)
    expected = np.outer(n, n) / max(num_tokens, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(expected > 0, co / expected, np.nan)
    np.fill_diagonal(out, np.nan)
    return out


def train_mask(domain: np.ndarray, fraction: float) -> np.ndarray:
    """True for the first ``fraction`` of each domain's tokens (trace is in decode order)."""
    mask = np.zeros(len(domain), dtype=bool)
    for d in np.unique(domain):
        idx = np.flatnonzero(domain == d)
        mask[idx[: int(round(len(idx) * fraction))]] = True
    return mask


# ---------------------------------------------------------------------------
# Full characterization
# ---------------------------------------------------------------------------


def characterize(
    arrays: dict[str, np.ndarray], num_experts: int, train_fraction: float, m: int, seed: int = 0
) -> dict[str, pd.DataFrame]:
    """All tables for report Section 3: ``per_layer``, ``summary`` and ``popularity``."""
    experts, seq_id, domain = arrays["experts"], arrays["seq_id"], arrays["domain"]
    num_layers = experts.shape[1]
    rng = np.random.default_rng(seed)
    is_train = train_mask(domain, train_fraction)

    # One predictor for all domains (a hardware table cannot know the domain) ...
    shared = TransitionPredictor(num_layers, num_experts).fit(experts[is_train])
    domains = list(dict.fromkeys(domain))  # first-seen order
    per_domain = {
        d: TransitionPredictor(num_layers, num_experts).fit(experts[is_train & (domain == d)])
        for d in domains
    }

    per_layer, summary, pop_rows = [], [], []
    for d in domains:
        sel = domain == d
        ex, sq = experts[sel], seq_id[sel]
        test = experts[sel & ~is_train]
        counts = popularity(ex, num_experts)
        layer_stats = {
            "top8_share": top_share(counts, 8),
            "norm_entropy": normalized_entropy(counts),
            "reuse_prev_token": overlap_with_previous(ex, sq),
            "reuse_shuffled": shuffled_overlap(ex, sq, rng),
            "predictor_recall": np.append(prediction_recall(shared, test, m), np.nan),
            "popular_recall": np.append(
                popularity_recall(experts[is_train & sel], test, num_experts, m), np.nan
            ),
        }
        for layer in range(num_layers):
            per_layer.append(
                {"domain": d, "layer": layer, **{k: v[layer] for k, v in layer_stats.items()}}
            )
        # ... plus a cross-domain check: fitted only on the *other* domain.
        others = [o for o in domains if o != d]
        cross = np.nanmean(prediction_recall(per_domain[others[0]], test, m)) if others else np.nan
        summary.append(
            {
                "domain": d,
                "tokens": int(sel.sum()),
                **{k: float(np.nanmean(v)) for k, v in layer_stats.items()},
                "predictor_recall_same_domain_only": float(
                    np.nanmean(prediction_recall(per_domain[d], test, m))
                ),
                "predictor_recall_other_domain_only": float(cross),
            }
        )
        for layer in range(num_layers):
            for e in range(num_experts):
                pop_rows.append(
                    {
                        "domain": d,
                        "layer": layer,
                        "expert": e,
                        "count": int(counts[layer, e]),
                        "share": counts[layer, e] / counts[layer].sum(),
                    }
                )
    return {
        "per_layer": pd.DataFrame(per_layer),
        "summary": pd.DataFrame(summary),
        "popularity": pd.DataFrame(pop_rows),
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Characterize a routing trace (report Section 3).")
    p.add_argument("--config", default="configs/base.yaml")
    p.add_argument("--trace", help="defaults to traces.path in the config")
    p.add_argument("--out", default="results/characterization")
    p.add_argument("--layer", type=int, help="layer for the co-occurrence figure (default: middle)")
    a = p.parse_args(argv)

    cfg = load_config(a.config)
    model = cfg["model"]
    df = read_trace(a.trace or cfg["traces"]["path"])
    arrays = to_arrays(df, model["num_layers"])
    m = cfg["simulator"]["prefetch_k"]
    tables = characterize(arrays, model["num_experts"], cfg["traces"]["train_fraction"], m)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)

    from moe_sim import plots

    layer = a.layer if a.layer is not None else model["num_layers"] // 2
    co = cooccurrence(arrays["experts"][:, layer], model["num_experts"])
    plots.characterization_figures(tables, lift(co, len(arrays["experts"])), layer, m, out)
    with pd.option_context("display.width", 200, "display.precision", 3):
        print(tables["summary"].to_string(index=False))
    print(f"tables and figures written to {out}/")


if __name__ == "__main__":
    main()
