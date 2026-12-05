from pathlib import Path

import pytest

from moe_sim.config import expand_grid, get_dotted, load_config, run_id

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_base_config_has_cited_bandwidths():
    cfg = load_config(CONFIGS / "base.yaml")
    bw = cfg["bandwidth_GBps"]
    assert bw["pcie_gen4"] == 32
    assert cfg["cost"]["link"] in bw
    assert cfg["cost"]["slow_tier"] in bw


def test_override_applies_and_unknown_key_raises():
    cfg = load_config(CONFIGS / "base.yaml", {"simulator.batch_size": 64})
    assert get_dotted(cfg, "simulator.batch_size") == 64
    with pytest.raises(KeyError):
        load_config(CONFIGS / "base.yaml", {"simulator.typo": 1})


def test_grid_expands_to_120_unique_runs():
    runs = expand_grid(CONFIGS / "grid.yaml")
    assert len(runs) == 120
    assert len({rid for rid, _ in runs}) == 120


def test_run_id_is_order_independent():
    assert run_id({"a.x": 1, "b.y": 2}) == run_id({"b.y": 2, "a.x": 1})
