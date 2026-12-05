"""Replay a routing trace for one configuration.

Setup
-----
- The predictor and the topology-aware placement are fitted on the first
  ``traces.train_fraction`` of each domain (both domains together, since a hardware
  table cannot know the domain). Only the remaining tokens are simulated.
- ``batch_size`` B means B concurrent requests. A domain's test tokens are cut into B
  contiguous streams; decode step s processes token s of every stream.
- Request i's hidden state lives on device ``i % D`` (its home). For each layer, the
  token is sent once to every *other* device that holds one of its experts and the
  result comes back (dispatch + combine), counted once per device per token as in
  DeepSeek-V3's node-limited routing.
- Every device has a fast tier holding ``fast_tier_fraction`` of the experts it owns
  (over all layers, LRU), warm-started with its most popular experts from the training
  part. ``fast_tier_fraction = 1`` means every expert is resident (no slow-tier traffic).
  An expert used at a step is one access, however many batch tokens use it.
- ``lru_prefetch``: after layer N routes, the predictor estimates, for every layer N+1
  expert, the probability that at least one batch token uses it. Experts at or above
  ``prefetch_threshold`` (default 0.5: more likely than not) are prefetched.

Outputs (one dict per run): fast-tier hit rate, prefetch accuracy, bytes loaded from
the slow tier, all-to-all bytes, load imbalance and the time per layer from ``cost.py``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from moe_sim.cost import hardware, layer_time
from moe_sim.memory import LRUTier
from moe_sim.placement import place
from moe_sim.predictor import TransitionPredictor
from moe_sim.traces.analyze import train_mask


def make_batches(num_tokens: int, batch_size: int) -> np.ndarray:
    """``(steps, B)`` token indices: B contiguous streams, step s takes token s of each."""
    steps = num_tokens // batch_size
    if steps == 0:
        raise ValueError(f"batch_size {batch_size} is larger than the {num_tokens} tokens")
    return np.arange(steps * batch_size).reshape(batch_size, steps).T


def warm_start(tiers: list[LRUTier], owner: np.ndarray, popularity: np.ndarray) -> None:
    """Fill each device's fast tier with its most popular experts (from the training part),
    so runs measure steady state, not one-time cold loads. Most popular = most recent."""
    order = np.argsort(popularity, axis=None, kind="stable")  # least popular first
    layers, experts = np.unravel_index(order, popularity.shape)
    for layer, e in zip(layers, experts, strict=True):
        tier = tiers[owner[layer, e]]
        tier.prefetch((int(layer), int(e)))  # LRU keeps the last `capacity` = most popular


def fit(cfg: dict, arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    """Fit the predictor and the placement on the training part of the trace."""
    m, s = cfg["model"], cfg["simulator"]
    is_train = train_mask(arrays["domain"], cfg["traces"]["train_fraction"])
    train = arrays["experts"][is_train]
    predictor = TransitionPredictor(m["num_layers"], m["num_experts"]).fit(train)
    owner = place(
        s["placement"], m["num_layers"], m["num_experts"], s["num_devices"], train, s["seed"]
    )
    return {"is_train": is_train, "predictor": predictor, "owner": owner}


def simulate(
    cfg: dict, arrays: dict[str, np.ndarray], domain: str, fitted: dict[str, Any] | None = None
) -> dict[str, Any]:
    m, s = cfg["model"], cfg["simulator"]
    L, D, B = m["num_layers"], s["num_devices"], s["batch_size"]
    hw = hardware(cfg)
    fitted = fitted or fit(cfg, arrays)
    owner, predictor = fitted["owner"], fitted["predictor"]
    prefetch_on = s["cache_policy"] == "lru_prefetch"
    if s["cache_policy"] not in ("lru", "lru_prefetch"):
        raise ValueError(f"unknown cache policy '{s['cache_policy']}'")

    test = arrays["experts"][(arrays["domain"] == domain) & ~fitted["is_train"]]
    batches = make_batches(len(test), B)

    owned = np.bincount(owner.ravel(), minlength=D)  # experts per device, all layers
    tiers = [LRUTier(round(s["fast_tier_fraction"] * owned[d])) for d in range(D)]
    warm_start(tiers, owner, predictor.popularity)
    home = np.arange(B) % D

    hits = misses = prefetches = useful_prefetches = 0
    a2a_bytes = 0.0
    imbalance = []
    terms = {"compute": 0.0, "all_to_all": 0.0, "demand_loads": 0.0, "exposed_prefetch": 0.0}
    pending: list[set] = [set() for _ in range(D)]  # prefetched, not yet used

    for batch in batches:
        for layer in range(L):
            ex = test[batch, layer]  # (B, k)
            dev = owner[layer][ex]  # (B, k) device of each chosen expert

            # Load balance: token-expert assignments per device.
            assignments = np.bincount(dev.ravel(), minlength=D)
            imbalance.append(assignments.max() / assignments.mean())

            # All-to-all: each token goes once to every other device it needs, and back.
            send = np.zeros(D)
            for t in range(B):
                remote = np.unique(dev[t][dev[t] != home[t]])
                send[home[t]] += len(remote) * hw.token_bytes  # dispatch
                send[remote] += hw.token_bytes  # combine (results return)
            a2a_bytes += send.sum()

            # Fast tier: one access per distinct expert used at this step.
            miss_per_dev = np.zeros(D)
            for e in np.unique(ex):
                d = owner[layer][e]
                key = (layer, int(e))
                if key in pending[d]:
                    useful_prefetches += 1
                    pending[d].discard(key)
                if tiers[d].access(key):
                    hits += 1
                else:
                    misses += 1
                    miss_per_dev[d] += 1

            # Prefetch layer N+1's experts that the batch will more likely than not use.
            pre_per_dev = np.zeros(D)
            if prefetch_on and layer < L - 1:
                prob = predictor.usage_probability(layer, ex, ex.shape[1])
                for e in np.argsort(-prob, kind="stable"):
                    if prob[e] < s["prefetch_threshold"]:
                        break
                    d = owner[layer + 1][e]
                    key = (layer + 1, int(e))
                    if tiers[d].prefetch(key):
                        prefetches += 1
                        pre_per_dev[d] += 1
                        pending[d].add(key)

            reads = np.bincount(owner[layer][np.unique(ex)], minlength=D)
            t = layer_time(
                assignments.max(),
                reads.max(),
                send.max(),
                miss_per_dev.max(),
                pre_per_dev.max(),
                hw,
            )
            for k in terms:
                terms[k] += t[k]

    layer_steps = len(batches) * L
    tokens = len(batches) * B
    accesses = hits + misses
    total = sum(terms.values())
    return {
        "domain": domain,
        "tokens_simulated": tokens,
        "hit_rate": hits / accesses if accesses else np.nan,
        "prefetch_accuracy": useful_prefetches / prefetches if prefetches else np.nan,
        "slow_tier_MB_per_token": (misses + prefetches) * hw.expert_bytes / tokens / 1e6,
        "a2a_KB_per_token_layer": a2a_bytes / (tokens * L) / 1e3,
        "load_imbalance": float(np.mean(imbalance)),
        "time_per_layer_us": total / layer_steps * 1e6,
        **{f"{k}_us": v / layer_steps * 1e6 for k, v in terms.items()},
    }
