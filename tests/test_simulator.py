import copy
from pathlib import Path

import numpy as np
import pytest

from moe_sim.config import load_config
from moe_sim.cost import hardware, layer_time
from moe_sim.memory import LRUTier
from moe_sim.placement import balanced_partition, intra_group_weight, place
from moe_sim.simulator import make_batches, simulate

BASE = load_config(Path(__file__).resolve().parents[1] / "configs" / "base.yaml")


# --- memory ----------------------------------------------------------------


def test_lru_evicts_least_recently_used():
    t = LRUTier(2)
    assert not t.access("a") and not t.access("b")
    assert t.access("a")  # a is now most recent
    t.access("c")  # evicts b
    assert "a" in t and "c" in t and "b" not in t


def test_prefetch_counts_only_new_loads_and_zero_capacity_never_hits():
    t = LRUTier(2)
    assert t.prefetch("a") and not t.prefetch("a")
    assert t.access("a")
    z = LRUTier(0)
    assert not z.access("a") and not z.access("a")


# --- placement -------------------------------------------------------------


def test_every_placement_is_balanced():
    for policy in ["random", "round_robin", "topology_aware"]:
        train = np.random.default_rng(0).integers(0, 16, (50, 3, 2))
        train[:, :, 1] = (train[:, :, 0] + 1) % 16  # keep the two picks distinct
        owner = place(policy, 3, 16, 4, train)
        for layer in owner:
            assert np.bincount(layer, minlength=4).tolist() == [4, 4, 4, 4]


def test_partition_recovers_planted_groups():
    # 8 experts in 2 cliques {0,1,2,3} and {4,5,6,7}; round-robin (e % 2) splits both.
    co = np.zeros((8, 8))
    for group in ([0, 1, 2, 3], [4, 5, 6, 7]):
        for i in group:
            for j in group:
                co[i, j] = 10
    assign = balanced_partition(co, 2)
    assert len(set(assign[[0, 1, 2, 3]])) == 1 and len(set(assign[[4, 5, 6, 7]])) == 1
    assert intra_group_weight(co, assign) > intra_group_weight(co, np.arange(8) % 2)


# --- cost ------------------------------------------------------------------


def test_hardware_numbers_for_olmoe():
    hw = hardware(BASE)
    assert hw.expert_bytes == 3 * 2048 * 1024 * 2  # ~12.6 MB per expert in fp16
    assert hw.token_bytes == 4096
    assert hw.bw_slow == 32e9


def test_prefetch_hidden_behind_layer_work_is_free():
    hw = hardware(BASE)
    t = layer_time(0, 0, 0, 0, 1, hw)
    assert t["exposed_prefetch"] == pytest.approx(hw.expert_bytes / hw.bw_slow)
    huge_a2a = 10 * hw.expert_bytes / hw.bw_slow * hw.bw_link  # bytes taking 10 loads' time
    assert layer_time(0, 0, huge_a2a, 0, 1, hw)["exposed_prefetch"] == 0.0


def test_decode_compute_is_memory_bound():
    hw = hardware(BASE)
    t = layer_time(8, 8, 0, 0, 0, hw)  # 1 token x 8 experts on one device
    assert t["compute"] == pytest.approx(8 * hw.expert_bytes / hw.bw_fast)


# --- simulator -------------------------------------------------------------


def test_make_batches_interleaves_streams():
    assert make_batches(7, 2).tolist() == [[0, 3], [1, 4], [2, 5]]


def _cfg(**sim):
    cfg = copy.deepcopy(BASE)
    cfg["model"].update(num_layers=2, num_experts=8, top_k=2)
    cfg["simulator"].update({"num_devices": 2, "batch_size": 1, **sim})
    return cfg


def _patterned(num_tokens=400, seed=0):
    """{0,1} at layer 0 always leads to {2,3} at layer 1; {4,5} leads to {6,7}."""
    kind = np.random.default_rng(seed).integers(0, 2, num_tokens)
    l0 = np.where(kind[:, None] == 0, [0, 1], [4, 5])
    l1 = np.where(kind[:, None] == 0, [2, 3], [6, 7])
    return {
        "experts": np.stack([l0, l1], axis=1),
        "seq_id": np.zeros(num_tokens, int),
        "domain": np.array(["prose"] * num_tokens),
        "token_idx": np.arange(num_tokens),
    }


def test_full_fast_tier_never_misses():
    r = simulate(_cfg(fast_tier_fraction=1.0, cache_policy="lru"), _patterned(), "prose")
    assert r["hit_rate"] == 1.0 and r["demand_loads_us"] == 0.0


def test_warm_start_keeps_the_most_popular_experts():
    from moe_sim.simulator import warm_start

    tiers = [LRUTier(1), LRUTier(1)]
    owner = np.array([[0, 0, 1, 1]])
    warm_start(tiers, owner, np.array([[5.0, 9.0, 7.0, 1.0]]))
    assert (0, 1) in tiers[0] and (0, 2) in tiers[1] and (0, 0) not in tiers[0]


def test_prefetch_with_perfect_predictor():
    base = _cfg(fast_tier_fraction=0.25, cache_policy="lru")
    lru = simulate(base, _patterned(), "prose")
    pre = simulate(
        {**base, "simulator": {**base["simulator"], "cache_policy": "lru_prefetch"}},
        _patterned(),
        "prose",
    )
    assert pre["prefetch_accuracy"] == 1.0
    assert pre["hit_rate"] > lru["hit_rate"]


def test_single_device_has_no_all_to_all_and_topology_aware_cuts_traffic():
    one = simulate(_cfg(num_devices=1, fast_tier_fraction=1.0), _patterned(), "prose")
    assert one["a2a_KB_per_token_layer"] == 0 and one["load_imbalance"] == 1.0
    rand = simulate(_cfg(placement="round_robin"), _patterned(), "prose")
    topo = simulate(_cfg(placement="topology_aware"), _patterned(), "prose")
    assert topo["a2a_KB_per_token_layer"] < rand["a2a_KB_per_token_layer"]
