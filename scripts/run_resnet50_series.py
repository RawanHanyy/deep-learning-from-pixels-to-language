"""Run the approved full series sequentially in fresh processes, stopping on errors."""
import argparse
import csv
import json
import math
import re
import shutil
import sqlite3
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs/colorization/resnet50"
VERSIONS = ("v1", "v2", "v3", "v4")


def verify(path, version):
    import torch
    from src.training.colorization_resnet50 import load_run, pre

    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    origin = manifest["provenance"]
    with (path / "history.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if ([int(r["epoch"]) for r in rows] != list(range(1, 16))
            or not all(math.isfinite(float(v)) for row in rows for v in row.values())
            or (origin["train_count"], origin["val_count"]) != (5194, 800)
            or origin["config"]["batch_size"] != 8):
        raise ValueError("Invalid history, dataset or batch size")
    best = min(rows, key=lambda r: float(r["val_mae"]))
    model, ck = load_run(path, version, "full", device="cpu")
    pre.check_state(model.state_dict(), ck["model_state"])
    if (ck["epoch"] != int(best["epoch"]) or manifest["best_epoch"] != ck["epoch"]
            or ck["best_val_mae"] != float(best["val_mae"])
            or not all(torch.isfinite(t).all() for t in model.state_dict().values())):
        raise ValueError("Selected state differs from best history row")
    uid = origin["mlflow_run_id"]
    with sqlite3.connect((OUTPUT / "mlflow.db").as_uri()+"?mode=ro", uri=True) as db:
        identity = db.execute("SELECT r.status, r.name, e.name FROM runs r JOIN experiments e "
                              "ON e.experiment_id=r.experiment_id WHERE r.run_uuid=?", (uid,)).fetchone()
        metrics = db.execute("SELECT step,key,value FROM metrics WHERE run_uuid=?", (uid,)).fetchall()
    expected = [(int(row["epoch"]), k, float(v)) for row in rows for k, v in row.items() if k != "epoch"]
    if identity != ("FINISHED", manifest["run_name"], pre.EXPERIMENT) or sorted(metrics) != sorted(expected):
        raise ValueError("MLflow history or status mismatch")
    for file in ("manifest.json", "history.csv"):
        if pre.sha256(path / file) != pre.sha256(OUTPUT / "mlruns" / uid / "artifacts" / file):
            raise ValueError(f"Incorrect MLflow artifact {file}")
    print("VERIFIED", version, uid, manifest["best_sha256"], best, flush=True)


def launch(version, series):
    from src.training.colorization_resnet50 import config_for, run, v1
    cfg = v1.resolve_config("full") if version == "v1" else config_for(version, "full")
    if (cfg["batch_size"], cfg["epochs"], cfg["subset"]) != (8, 15, None):
        raise ValueError("Full recipe mismatch")
    print("START", datetime.now().isoformat(), cfg, flush=True)
    kwargs = dict(mode="full", allow_full=True, batch_size=8, run_id=f"{version}-{series}")
    path = v1.run_v1(**kwargs) if version == "v1" else run(version, **kwargs)
    verify(path, version)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", required=True)
    parser.add_argument("--allow-full", action="store_true", required=True)
    parser.add_argument("--worker", choices=VERSIONS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]{1,60}", args.series):
        parser.error("Invalid series ID")
    if args.worker:
        launch(args.worker, args.series)
        return
    logs = OUTPUT / "sessions" / args.series
    logs.mkdir(parents=True, exist_ok=False)
    for version in VERSIONS:
        print(datetime.now().isoformat(), version, "starting", shutil.disk_usage(OUTPUT).free, flush=True)
        with (logs / f"{version}.log").open("x", encoding="utf-8") as log:
            subprocess.run([sys.executable, "-B", "-u", "-m", "scripts.run_resnet50_series",
                            "--series", args.series, "--allow-full", "--worker", version],
                           cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        print(datetime.now().isoformat(), version, "verified", flush=True)


if __name__ == "__main__":
    main()
