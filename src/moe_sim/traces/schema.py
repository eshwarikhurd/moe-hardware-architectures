"""The routing-trace format shared by trace collection, characterization and the simulator.

One row per (token, layer). Columns:

- ``seq_id``     which text sequence the token came from
- ``token_idx``  position of the token in the whole trace (0, 1, 2, ...), in decode order
- ``token_id``   vocabulary id of the token
- ``domain``     text domain, e.g. "prose" or "code"
- ``layer``      MoE layer index, 0-based
- ``experts``    the top-k expert ids the router chose, ordered by gate weight (highest first)
- ``weights``    the matching gate weights

``synthetic_trace`` builds a small fake trace in the same format so tests and CI can run
without downloading the model.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ["seq_id", "token_idx", "token_id", "domain", "layer", "experts", "weights"]


def write_trace(df: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df[COLUMNS].to_parquet(path, index=False)


def read_trace(path: str | Path) -> pd.DataFrame:
    """Read a trace; ``experts`` and ``weights`` come back as one numpy array per row."""
    df = pd.read_parquet(path)
    df["experts"] = [np.asarray(x, dtype=np.int16) for x in df["experts"]]
    df["weights"] = [np.asarray(x, dtype=np.float32) for x in df["weights"]]
    return df.sort_values(["token_idx", "layer"], ignore_index=True)


def to_arrays(df: pd.DataFrame, num_layers: int) -> dict[str, np.ndarray]:
    """Reshape a trace into per-token arrays, in decode order.

    Returns ``experts`` with shape ``(tokens, layers, top_k)``, plus ``token_idx``,
    ``seq_id`` and ``domain`` with shape ``(tokens,)``.
    """
    df = df.sort_values(["token_idx", "layer"], ignore_index=True)
    first = df[df["layer"] == 0]
    experts = np.stack(df["experts"].to_numpy()).astype(np.int64)
    return {
        "experts": experts.reshape(len(first), num_layers, -1),
        "token_idx": first["token_idx"].to_numpy(),
        "seq_id": first["seq_id"].to_numpy(),
        "domain": first["domain"].to_numpy(),
    }


def validate(df: pd.DataFrame, num_layers: int, num_experts: int, top_k: int) -> None:
    """Raise ``ValueError`` if ``df`` does not match the trace format."""
    missing = set(COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"trace is missing columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("trace is empty")
    if not df["layer"].between(0, num_layers - 1).all():
        raise ValueError("layer index out of range")
    experts = np.stack(df["experts"].to_numpy())
    if experts.shape[1] != top_k:
        raise ValueError(f"expected top_k={top_k} experts per row, got {experts.shape[1]}")
    if experts.min() < 0 or experts.max() >= num_experts:
        raise ValueError("expert id out of range")
    if any(len(set(row)) != top_k for row in experts):
        raise ValueError("an expert appears twice in the same row")
    rows_per_token = df.groupby("token_idx")["layer"].nunique()
    if not (rows_per_token == num_layers).all():
        raise ValueError("every token must have exactly one row per layer")


def synthetic_trace(
    num_tokens: int = 64,
    num_layers: int = 4,
    num_experts: int = 16,
    top_k: int = 2,
    skew: float = 1.0,
    seed: int = 0,
) -> pd.DataFrame:
    """A fake trace with Zipf-like expert popularity (``skew=0`` gives uniform routing)."""
    rng = np.random.default_rng(seed)
    ranks = np.arange(1, num_experts + 1)
    rows = []
    token_ids = rng.integers(0, 50_000, size=num_tokens)
    for layer in range(num_layers):
        popularity = ranks.astype(float) ** -skew
        popularity /= popularity.sum()
        order = rng.permutation(num_experts)  # popular experts differ per layer
        probs = np.empty(num_experts)
        probs[order] = popularity
        for t in range(num_tokens):
            chosen = rng.choice(num_experts, size=top_k, replace=False, p=probs)
            weights = rng.dirichlet(np.ones(top_k))
            idx = np.argsort(-weights)
            rows.append(
                {
                    "seq_id": 0,
                    "token_idx": t,
                    "token_id": int(token_ids[t]),
                    "domain": "synthetic",
                    "layer": layer,
                    "experts": chosen[idx].astype(np.int16),
                    "weights": weights[idx].astype(np.float32),
                }
            )
    df = pd.DataFrame(rows, columns=COLUMNS)
    return df.sort_values(["token_idx", "layer"], ignore_index=True)
