"""Train the captioning model AND run Basmala's full evaluation in one command.

Run from the repository root (project environment, GPU recommended):

    python scripts/run_caption_pipeline.py --encoder /path/to/encoder_best.pt

Stages
  0. environment check
  1. put the Phase 1 ResNet50 encoder where configs/caption_baseline.yaml expects it
  2. smoke training (2 batches) - fails fast if something is wrong
  3. full training (configs/caption_baseline.yaml, validation-selected best.pt)
  4. training curves + run summary
  5. CLI verification:  python -m src.cli predict --task caption ...  on a real test image
  6. evaluation (scripts/run_basmala_missing.py): val + official test + baselines + BLIP
     + generated-vs-reference + classification benchmark + report section
  7. everything to hand in is copied to deliverables/ and zipped

Already trained?  --run-dir outputs/runs/<run>  skips stages 2-3.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DEFAULT_CONFIG = "configs/caption_baseline.yaml"


def banner(text: str) -> None:
    print(f"\n{'=' * 8} {text} {'=' * 8}", flush=True)


# ---------------------------------------------------------------- stage 0 / 1
def check_environment() -> dict:
    info = {}
    for mod in ("torch", "torchvision", "datasets", "yaml", "mlflow", "matplotlib", "skimage"):
        try:
            m = __import__(mod)
            info[mod] = getattr(m, "__version__", "ok")
        except ImportError:
            info[mod] = None
    missing = [k for k, v in info.items() if v is None]
    if missing:
        raise SystemExit("Missing packages: " + ", ".join(missing) +
                         "\n  pip install datasets mlflow pyyaml scikit-image  (torch/torchvision come with Colab)")
    import torch
    info["cuda"] = torch.cuda.is_available()
    print("environment:", json.dumps(info))
    if not info["cuda"]:
        print("WARNING: no GPU found - feature extraction will be slow (Colab: Runtime > Change runtime type > GPU).")
    return info


def place_encoder(source: Path | None, config_path: Path) -> Path:
    import yaml
    target = Path(yaml.safe_load(config_path.read_text(encoding="utf-8"))["encoder_checkpoint"])
    if source is not None:
        if not source.is_file():
            raise SystemExit(f"--encoder file not found: {source}")
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.is_file() or source.resolve() != target.resolve():
            shutil.copy2(source, target)
    if not target.is_file():
        raise SystemExit(f"Encoder checkpoint missing: {target}\n"
                         "Pass --encoder <path to outputs/runs/transfer_resnet50_finetune_4/encoder_best.pt>")
    from src.models.checkpoint import load_encoder
    _, meta = load_encoder(target, map_location="cpu", freeze=True)
    print(f"encoder OK: {target}  meta={meta}")
    return target


# ------------------------------------------------------------------ stage 2/3
def train(config_path: Path, smoke: bool, epochs: int | None) -> Path:
    from src.training.captioning import run_caption_training
    if smoke:
        banner("smoke training (2 batches)")
        run_caption_training(config_path, smoke_batches=2)
    banner("full training")
    cfg_for_run = config_path
    if epochs is not None:
        import yaml
        cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        cfg["train"]["epochs"] = epochs
        cfg_for_run = Path("outputs") / "_caption_runtime_config.yaml"
        cfg_for_run.parent.mkdir(parents=True, exist_ok=True)
        cfg_for_run.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return Path(run_caption_training(cfg_for_run))


# -------------------------------------------------------------------- stage 4
def plot_history(history: list[dict], path: Path) -> None:
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(ep, [h["train_token_loss"] for h in history], marker="o", label="train")
    ax.plot(ep, [h["val_token_loss"] for h in history], marker="o", label="validation")
    best = min(history, key=lambda h: h["val_token_loss"])
    ax.axvline(best["epoch"], color="grey", ls="--", lw=1, label=f"best epoch {best['epoch']}")
    ax.set_xlabel("epoch")
    ax.set_ylabel("token cross-entropy")
    ax.set_title("Caption decoder training")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_summary(run_dir: Path) -> str:
    import yaml
    history = json.loads((run_dir / "history.json").read_text(encoding="utf-8"))
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    vocab = json.loads((run_dir / "vocab.json").read_text(encoding="utf-8"))
    best = min(history, key=lambda h: h["val_token_loss"])
    plot_history(history, run_dir / "curves.png")
    rows = "\n".join(f"| {h['epoch']} | {h['train_token_loss']:.4f} | {h['val_token_loss']:.4f} |"
                     for h in history)
    text = f"""# Caption run summary: {run_dir.name}

* Decoder: embedding {cfg['model']['embedding_dim']}, hidden {cfg['model']['hidden_dim']}, dropout {cfg['model']['dropout']}
* Frozen encoder: `{cfg['encoder_checkpoint']}`
* Optimiser: {cfg['train']['optimizer']}, lr {cfg['train']['learning_rate']}, weight decay {cfg['train']['weight_decay']}, {cfg['train']['epochs']} epochs, seed {cfg['train']['seed']}
* Vocabulary size: {len(vocab['tokens'])}
* Model selection: lowest validation token loss -> **epoch {best['epoch']}** (val loss {best['val_token_loss']:.4f})

| epoch | train token loss | validation token loss |
|---:|---:|---:|
{rows}

Curves: `curves.png`.
"""
    (run_dir / "run_summary.md").write_text(text, encoding="utf-8")
    return text


# -------------------------------------------------------------------- stage 5
def cli_verification(run_dir: Path, device: str, out_file: Path) -> bool:
    """Run the real inference CLI on one official test image."""
    try:
        from datasets import load_dataset
        image = run_dir / "cli_check_image.jpg"
        load_dataset("Multimodal-Fatima/CUB_test", split="test")[0]["image"].convert("RGB").save(image)
    except Exception as exc:  # noqa: BLE001
        out_file.write_text(f"could not fetch a test image: {exc}\n", encoding="utf-8")
        print("  CLI check skipped:", exc)
        return False
    cmd = [sys.executable, "-m", "src.cli", "predict", "--task", "caption",
           "--checkpoint", str(run_dir / "best.pt"), "--image", str(image), "--device", device]
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    out_file.write_text("$ " + " ".join(cmd) + "\n\n" + res.stdout + res.stderr, encoding="utf-8")
    print(res.stdout.strip() or res.stderr.strip())
    return res.returncode == 0


# -------------------------------------------------------------------- stage 7
def collect(run_dir: Path, out_root: Path) -> Path:
    dest = out_root / "deliverables"
    if dest.exists():
        shutil.rmtree(dest)
    (dest / "caption_run").mkdir(parents=True)
    for name in ("best.pt", "vocab.json", "config.yaml", "history.json", "curves.png",
                 "run_summary.md", "cli_verification.txt", "predictions_val.json", "predictions_test.json"):
        if (run_dir / name).is_file():
            shutil.copy2(run_dir / name, dest / "caption_run" / name)
    ev = Path("outputs/evaluation")
    if ev.is_dir():
        shutil.copytree(ev, dest / "evaluation")
    reports = sorted(Path("reports").glob("basmala_missing_evaluation_*.md"))
    if reports:
        shutil.copy2(reports[-1], dest / "report_section.md")
    if Path("mlflow.db").is_file():
        shutil.copy2("mlflow.db", dest / "mlflow.db")
    archive = shutil.make_archive(str(out_root / "caption_deliverables"), "zip", dest)
    return Path(archive)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--encoder", type=Path, default=None, help="Phase 1 encoder_best.pt (ResNet50 fine-tuned)")
    p.add_argument("--config", type=Path, default=Path(DEFAULT_CONFIG))
    p.add_argument("--run-dir", type=Path, default=None, help="already-trained caption run: skip training")
    p.add_argument("--epochs", type=int, default=None, help="override the config's epochs")
    p.add_argument("--device", default="auto")
    p.add_argument("--no-smoke", action="store_true")
    p.add_argument("--skip-blip", action="store_true")
    p.add_argument("--skip-test", action="store_true")
    p.add_argument("--out", type=Path, default=Path("outputs"))
    p.add_argument("--dry-run", action="store_true", help="check environment and files only")
    a = p.parse_args(argv)

    t0 = time.time()
    banner("0. environment")
    info = check_environment()
    device = "cuda" if (a.device == "auto" and info["cuda"]) else ("cpu" if a.device == "auto" else a.device)

    banner("1. encoder")
    place_encoder(a.encoder, a.config)
    if a.dry_run:
        print("dry run OK - ready to train.")
        return 0

    run_dir = a.run_dir
    if run_dir is None:
        run_dir = train(a.config, smoke=not a.no_smoke, epochs=a.epochs)
    if not (run_dir / "best.pt").is_file():
        raise SystemExit(f"{run_dir}/best.pt not found - training did not finish")

    banner("4. curves and run summary")
    print(run_summary(run_dir))

    banner("5. inference CLI check")
    cli_verification(run_dir, "cuda" if device == "cuda" else "cpu", run_dir / "cli_verification.txt")

    banner("6. evaluation")
    from scripts import run_basmala_missing as ev  # noqa: E402
    args = ["--caption-run-dir", str(run_dir), "--device", "cuda" if device == "cuda" else "cpu",
            "--published-json", "configs/published_cub_classification.json"]
    if a.skip_blip:
        args.append("--skip-blip")
    if a.skip_test:
        args.append("--skip-test")
    status = ev.main(args)

    banner("7. deliverables")
    archive = collect(run_dir, a.out)
    print(f"done in {(time.time() - t0) / 60:.1f} min\nhand in / upload to Drive: {archive}")
    return status


if __name__ == "__main__":
    sys.exit(main())
