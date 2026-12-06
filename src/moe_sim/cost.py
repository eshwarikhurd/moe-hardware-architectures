"""Per-layer time estimate. Every constant comes from configs/base.yaml, where each one
cites its source or is marked as an assumption.

    T_layer = compute + all_to_all + demand_loads + exposed_prefetch

- compute      = max over devices of the larger of
                   FLOP time  (token-expert assignments x FLOPs each / peak) and
                   read time  (distinct experts used x expert bytes / fast-tier bandwidth).
                 In decode the read time wins: MoE layers are memory-bound (Duplex).
- all_to_all   = max over devices of bytes the device sends / link bandwidth
                 (dispatch to remote experts + returning results; one hop)
- demand_loads = max over devices of misses x expert bytes / slow-tier bandwidth
- exposed_prefetch = prefetch loads issued during this layer for the next one, minus what
                 hides behind this layer's compute + all-to-all (never below zero)

Devices work in parallel, so each term takes the slowest device.
"""

from __future__ import annotations

from dataclasses import dataclass

GB = 1e9


@dataclass(frozen=True)
class Hardware:
    expert_bytes: float  # one expert's weights (gate, up and down projections)
    flops_per_assignment: float  # one token through one expert
    token_bytes: float  # one token's hidden state
    peak_flops: float
    bw_link: float  # bytes/s
    bw_slow: float  # bytes/s
    bw_fast: float  # bytes/s


def hardware(cfg: dict) -> Hardware:
    m, c, bw = cfg["model"], cfg["cost"], cfg["bandwidth_GBps"]
    params = 3 * m["hidden_size"] * m["expert_intermediate_size"]  # SwiGLU: gate, up, down
    return Hardware(
        expert_bytes=params * m["dtype_bytes"],
        flops_per_assignment=2 * params,
        token_bytes=m["hidden_size"] * m["dtype_bytes"],
        peak_flops=c["peak_tflops"] * 1e12,
        bw_link=bw[c["link"]] * GB,
        bw_slow=bw[c["slow_tier"]] * GB,
        bw_fast=bw[c["fast_tier"]] * GB,
    )


def layer_time(
    max_assignments: float,
    max_expert_reads: float,
    max_send_bytes: float,
    max_misses: float,
    max_prefetches: float,
    hw: Hardware,
) -> dict[str, float]:
    """Seconds for one layer step, split into its terms."""
    compute = max(
        max_assignments * hw.flops_per_assignment / hw.peak_flops,
        max_expert_reads * hw.expert_bytes / hw.bw_fast,
    )
    a2a = max_send_bytes / hw.bw_link
    demand = max_misses * hw.expert_bytes / hw.bw_slow
    prefetch = max_prefetches * hw.expert_bytes / hw.bw_slow
    exposed = max(0.0, prefetch - (compute + a2a))
    return {
        "compute": compute,
        "all_to_all": a2a,
        "demand_loads": demand,
        "exposed_prefetch": exposed,
        "total": compute + a2a + demand + exposed,
    }
