"""Run every point of configs/grid.yaml on every domain and write one results table.

Usage::

    python -m moe_sim.sweep --grid configs/grid.yaml --out results/sweep

Writes ``results.csv`` (one row per run x domain) and, for each run, the fully resolved
config it used under ``configs/<run_id>.yaml``, so any row can be reproduced alone.
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import yaml

from moe_sim.config import expand_grid, get_dotted, load_yaml
from moe_sim.simulator import fit, simulate
from moe_sim.traces.schema import read_trace, to_arrays


def _run(args: tuple[str, dict, list[str]]) -> list[dict]:
    run_id, cfg, sweep_keys = args
    df = read_trace(cfg["traces"]["path"])
    arrays = to_arrays(df, cfg["model"]["num_layers"])
    fitted = fit(cfg, arrays)
    knobs = {k.split(".")[-1]: get_dotted(cfg, k) for k in sweep_keys}
    rows = []
    for domain in dict.fromkeys(arrays["domain"]):
        rows.append({"run_id": run_id, **knobs, **simulate(cfg, arrays, domain, fitted)})
    return rows


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Run the simulation grid.")
    p.add_argument("--grid", default="configs/grid.yaml")
    p.add_argument("--out", default="results/sweep")
    p.add_argument("--workers", type=int, default=None, help="default: all CPU cores")
    a = p.parse_args(argv)

    sweep_keys = list(load_yaml(a.grid).get("sweep", {}))
    runs = expand_grid(a.grid)
    out = Path(a.out)
    (out / "configs").mkdir(parents=True, exist_ok=True)
    for run_id, cfg in runs:
        (out / "configs" / f"{run_id}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    started = time.time()
    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for i, result in enumerate(pool.map(_run, [(r, c, sweep_keys) for r, c in runs])):
            rows += result
            print(f"[{i + 1}/{len(runs)}] {runs[i][0]}")
    table = pd.DataFrame(rows)
    table.to_csv(out / "results.csv", index=False)
    print(f"{len(table)} rows -> {out / 'results.csv'} in {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
