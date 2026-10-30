"""Grid search and random search over the same hyper-parameter space.

The space is a mapping from a dotted config key to either

* a list of candidate values        ``train.lr: [0.0003, 0.001, 0.003]``
* a continuous range                ``train.lr: {loguniform: [1e-4, 1e-2]}``
                                    ``model.head_dropout: {uniform: [0.1, 0.6]}``

Grid search needs lists only (it takes the Cartesian product). Random search
accepts both and draws ``trials`` configurations. Every trial is a normal
training run (tracked, checkpointed); the table of all trials is written to
``<output_dir>/<prefix>_<method>.csv`` including wall-clock time, so the two
methods can be compared by best score, trials used and time taken.
"""

import copy
import itertools
import logging
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.training.config import config_from_dict, set_by_path

logger = logging.getLogger(__name__)


def _draw(spec, rng: np.random.RandomState):
    if isinstance(spec, list):
        return spec[rng.randint(len(spec))]
    if "loguniform" in spec:
        lo, hi = map(float, spec["loguniform"])
        return float(math.exp(rng.uniform(math.log(lo), math.log(hi))))
    if "uniform" in spec:
        lo, hi = map(float, spec["uniform"])
        return float(rng.uniform(lo, hi))
    raise ValueError(f"Unsupported search-space entry: {spec!r}")


def sample_points(space: dict, method: str, trials: int, seed: int):
    """List of {dotted_key: value} dicts, one per trial."""
    keys = list(space)
    if method == "grid":
        if not all(isinstance(v, list) for v in space.values()):
            raise ValueError("grid search needs a list of values for every key")
        return [dict(zip(keys, combo)) for combo in itertools.product(*space.values())]
    if method == "random":
        rng = np.random.RandomState(seed)
        return [{k: _draw(space[k], rng) for k in keys} for _ in range(trials)]
    raise ValueError("method must be 'grid' or 'random'")


def run_search(base_cfg, space: dict, method: str, trials: int = 10, seed: int = 0,
               prefix: str = "tune", runner=None, **runner_kwargs) -> pd.DataFrame:
    if runner is None:  # imported lazily so the module stays light
        from src.training.classification import run_classification as runner

    points = sample_points(space, method, trials, seed)
    rows, started = [], time.time()
    for i, point in enumerate(points):
        raw = copy.deepcopy(base_cfg.to_dict())
        for key, value in point.items():
            set_by_path(raw, key, value)
        # Tuning must never look at the test split: selection uses validation only.
        raw["train"]["evaluate_test"] = False
        raw["name"] = f"{prefix}_{method}_{i:02d}"
        raw["tracking"]["experiment_name"] = f"{base_cfg.tracking.experiment_name}-{method}-search"
        logger.info("[%s %d/%d] %s", method, i + 1, len(points), point)
        t0 = time.time()
        result = runner(config_from_dict(raw), **runner_kwargs)
        rows.append({"trial": i, **point, "val_acc": result["val_acc"],
                     "val_loss": result["val_loss"], "best_epoch": result["best_epoch"],
                     "minutes": (time.time() - t0) / 60, "run_dir": result["run_dir"]})
    table = pd.DataFrame(rows).sort_values("val_acc", ascending=False)
    table.attrs["total_minutes"] = (time.time() - started) / 60
    out = Path(base_cfg.output_dir) / f"{prefix}_{method}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    logger.info("%s search: best val_acc %.4f in %d trials, %.1f min -> %s", method,
                table["val_acc"].iloc[0], len(table), table.attrs["total_minutes"], out)
    return table


def compare_searches(grid_csv, random_csv) -> pd.DataFrame:
    """One row per method: trials, best val_acc, total time, mean val_acc,
    and the trial at which the best score was first reached."""
    rows = []
    for method, path in (("grid", grid_csv), ("random", random_csv)):
        t = pd.read_csv(path).sort_values("trial")
        best = t["val_acc"].max()
        rows.append({
            "method": method, "trials": len(t), "best_val_acc": best,
            "mean_val_acc": t["val_acc"].mean(),
            "first_trial_reaching_best": int(t.loc[t["val_acc"] == best, "trial"].iloc[0]) + 1,
            "total_minutes": t["minutes"].sum(),
            "best_params": {c: t.loc[t["val_acc"].idxmax(), c]
                            for c in t.columns if "." in c},
        })
    return pd.DataFrame(rows)
