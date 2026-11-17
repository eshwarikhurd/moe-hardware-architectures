"""Load run configurations and expand the sweep grid.

A run config is ``configs/base.yaml`` with some values overridden. Overrides use dotted
paths such as ``"simulator.batch_size"``, so the grid file stays flat and readable.
"""

from __future__ import annotations

import copy
import itertools
from pathlib import Path
from typing import Any

import yaml

Config = dict[str, Any]


def load_yaml(path: str | Path) -> Config:
    with open(path) as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")
    return data


def set_dotted(cfg: Config, dotted_key: str, value: Any) -> None:
    """Set ``cfg["a"]["b"] = value`` for ``dotted_key="a.b"``; the path must already exist."""
    *parents, leaf = dotted_key.split(".")
    node = cfg
    for part in parents:
        if part not in node or not isinstance(node[part], dict):
            raise KeyError(f"unknown config section '{part}' in '{dotted_key}'")
        node = node[part]
    if leaf not in node:
        raise KeyError(f"unknown config key '{dotted_key}'")
    node[leaf] = value


def get_dotted(cfg: Config, dotted_key: str) -> Any:
    node: Any = cfg
    for part in dotted_key.split("."):
        node = node[part]
    return node


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> Config:
    """Load a base config and apply dotted-path overrides (unknown keys raise)."""
    cfg = load_yaml(path)
    for key, value in (overrides or {}).items():
        set_dotted(cfg, key, value)
    return cfg


def run_id(overrides: dict[str, Any]) -> str:
    """Stable, readable name for one grid point, e.g. ``placement=random__batch_size=16``."""
    parts = [f"{key.split('.')[-1]}={value}" for key, value in sorted(overrides.items())]
    return "__".join(parts) if parts else "base"


def expand_grid(grid_path: str | Path) -> list[tuple[str, Config]]:
    """Return ``(run_id, resolved_config)`` for every point in the grid's Cartesian product."""
    grid_path = Path(grid_path)
    grid = load_yaml(grid_path)
    base = load_config(grid_path.parent / grid["base"])
    sweep: dict[str, list[Any]] = grid.get("sweep", {})
    keys = list(sweep)
    runs = []
    for values in itertools.product(*(sweep[k] for k in keys)):
        overrides = dict(zip(keys, values, strict=True))
        cfg = copy.deepcopy(base)
        for key, value in overrides.items():
            set_dotted(cfg, key, value)
        runs.append((run_id(overrides), cfg))
    return runs
