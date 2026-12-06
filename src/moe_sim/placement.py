"""Assign each (layer, expert) to a device.

Policies:
- ``random``: per layer, a random permutation dealt evenly over the devices (baseline).
- ``round_robin``: expert ``e`` goes to device ``e % D`` (baseline).
- ``topology_aware``: per layer, build an expert co-occurrence matrix from the training part
  of the trace and split the experts into ``D`` equal-size groups so that experts often
  chosen by the same token share a device. Fewer distinct devices per token means fewer
  all-to-all messages. Group sizes stay equal, but popular experts may end up together,
  which can worsen load balance (hypothesis 2).

All functions return an ``(layers, experts)`` array of device ids.
"""

from __future__ import annotations

import numpy as np

from moe_sim.predictor import one_hot


def random_placement(num_layers: int, num_experts: int, num_devices: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    base = np.arange(num_experts) % num_devices
    return np.stack([rng.permutation(base) for _ in range(num_layers)])


def round_robin(num_layers: int, num_experts: int, num_devices: int):
    return np.tile(np.arange(num_experts) % num_devices, (num_layers, 1))


def intra_group_weight(co: np.ndarray, assign: np.ndarray) -> float:
    """Total co-occurrence between experts on the same device (diagonal excluded)."""
    same = assign[:, None] == assign[None, :]
    return float((co * same).sum() - np.trace(co)) / 2


def balanced_partition(co: np.ndarray, num_devices: int, max_passes: int = 50) -> np.ndarray:
    """Equal-size groups with high intra-group co-occurrence, by pairwise-swap local search
    (Kernighan-Lin style) starting from round-robin."""
    co = co.astype(float).copy()
    np.fill_diagonal(co, 0.0)
    n = len(co)
    assign = np.arange(n) % num_devices
    for _ in range(max_passes):
        improved = False
        for a in range(n):
            # weight from every expert to every group: W[x, g] = sum of co[x, members of g]
            w = co @ one_hot(assign[:, None], num_devices)
            ga = assign[a]
            # gain of swapping a with each b in another group
            gb = assign
            gain = (w[a, gb] - w[a, ga]) + (w[np.arange(n), ga] - w[np.arange(n), gb]) - 2 * co[a]
            gain[gb == ga] = -np.inf
            b = int(np.argmax(gain))
            if gain[b] > 1e-9:
                assign[a], assign[b] = assign[b], assign[a]
                improved = True
        if not improved:
            break
    return assign


def topology_aware(train_experts: np.ndarray, num_experts: int, num_devices: int):
    """``train_experts``: ``(tokens, layers, k)`` from the training part of the trace."""
    out = []
    for layer in range(train_experts.shape[1]):
        hot = one_hot(train_experts[:, layer], num_experts)
        out.append(balanced_partition(hot.T @ hot, num_devices))
    return np.stack(out)


def place(
    policy: str,
    num_layers: int,
    num_experts: int,
    num_devices: int,
    train_experts: np.ndarray | None = None,
    seed: int = 0,
) -> np.ndarray:
    if policy == "random":
        return random_placement(num_layers, num_experts, num_devices, seed)
    if policy == "round_robin":
        return round_robin(num_layers, num_experts, num_devices)
    if policy == "topology_aware":
        if train_experts is None:
            raise ValueError("topology_aware placement needs training traces")
        return topology_aware(train_experts, num_experts, num_devices)
    raise ValueError(f"unknown placement policy '{policy}'")
