"""Phase 2 evaluation entry points (Basmala).

Standalone::

    python -m src.evaluation.phase2_cli caption --split val --run baseline=outputs/runs/<caption_run>
    python -m src.evaluation.phase2_cli colorization --split val --model V3=outputs/colorization/<v3>/best.pt --model V4=outputs/colorization/<v4>/best.pt
    python -m src.evaluation.phase2_cli report --colorization-dir outputs/evaluation/colorization --output outputs/evaluation/validation.md

``evaluate_caption_cli`` / ``evaluate_colorization_cli`` take the argparse
namespace of ``python -m src.cli evaluate`` (``--checkpoint --split --device``)
so Rana can register them in ``TASKS`` without any glue (see docs).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

DEFAULT_SPLIT_FILE = "outputs/splits/split_seed42_val0.15.json"


def _pairs(items, what):
    out = {}
    for item in items or []:
        if "=" not in item:
            raise SystemExit(f"{what} must look like LABEL=PATH, got '{item}'")
        label, path = item.split("=", 1)
        if not label or not path or label in out:
            raise SystemExit(f"Expected a unique, nonempty {what} LABEL=PATH")
        out[label] = Path(path)
    return out


def _caption_predictions(run_dir: Path, split: str, device: str) -> Path:
    name = "predictions_test.json" if split == "test" else "predictions_val.json"
    path = run_dir / name
    if path.is_file():
        return path
    print(f"{path} not found - generating it from {run_dir / 'best.pt'}")
    if split == "test":
        from src.evaluation.caption_test import export_test_predictions
        export_test_predictions(run_dir, path, device_name=device)
    else:
        from src.evaluation.caption_inference import export_validation_predictions
        export_validation_predictions(run_dir, path, device_name=device)
    return path


def run_caption(args) -> dict:
    from src.evaluation import caption_benchmark as cb

    runs = _pairs(args.run, "--run")
    if not runs:
        raise SystemExit("give at least one --run LABEL=RUN_DIR")
    preds = {n: _caption_predictions(d, args.split, args.device) for n, d in runs.items()}
    first_run = next(iter(runs.values()))
    extra, train_caps, loader = {}, None, None
    if args.split == "test" or args.with_retrieval or args.with_blip or args.gallery:
        from src.evaluation import caption_runtime as rt
        try:
            _, train_caps, _ = rt.load_train_captions(first_run)
            _, loader, _ = rt.load_test_images() if args.split == "test" else (None, None, None)
        except Exception as exc:  # no internet / dataset cache: still score the model
            print(f"warning: could not load dataset ({exc}); baselines needing images are skipped")
            train_caps, loader = None, None
        if args.with_retrieval and args.split == "test" and train_caps is not None:
            tr, caps, te, ids = rt.retrieval_inputs(first_run, preds[next(iter(preds))], args.device,
                                                    Path(args.output) / "feature_cache")
            extra["baseline: nearest training image (same encoder)"] = cb.retrieval_baseline(tr, caps, te, ids)
        if args.with_blip and loader is not None:
            from src.evaluation.caption_open_baselines import blip_captions
            ids = sorted(cb.load_predictions(preds[next(iter(preds))])[0])
            extra["open-source: BLIP base (zero-shot)"] = blip_captions(
                {i: loader(i) for i in ids}, device=args.device)
    summary = cb.run_caption_benchmark(preds, args.output, extra_systems=extra,
                                       train_captions=train_caps, image_loader=loader,
                                       n_boot=args.bootstrap, reference_name=args.reference)
    print(f"caption results -> {args.output}")
    return summary


def run_colorization(args) -> dict:
    from src.evaluation import colorization_benchmark as cb

    models = _pairs(args.model, "--model")
    if not models:
        raise SystemExit("give at least one --model LABEL=best.pt")
    summary = cb.run_colorization_benchmark(
        models, args.split_file, args.output, split=args.split, device=args.device,
        batch_size=args.batch_size, num_workers=args.num_workers, subset=args.subset,
        histories=_pairs(args.history, "--history") or None, zhang_repo=args.zhang_repo,
        zhang_variants=tuple(args.zhang_variant), n_boot=args.bootstrap, reference=args.reference)
    print(f"colorization results -> {args.output}")
    return summary


def run_report(args) -> None:
    from src.evaluation.phase2_report import build_report
    if not (args.caption_dir or args.colorization_dir):
        raise SystemExit("Specify --caption-dir or --colorization-dir")
    if Path(args.output).exists():
        raise SystemExit("Choose a fresh --output report path")
    print("report ->", build_report(args.caption_dir, args.colorization_dir, args.output))


# --- adapters for src/cli.py ``evaluate`` (namespace: checkpoint, split, device)
def evaluate_caption_cli(args) -> None:
    """Adapt the main CLI arguments to the Phase 2 caption benchmark."""
    checkpoint = Path(args.checkpoint)
    run_dir = checkpoint.parent

    if not checkpoint.is_file():
        raise SystemExit(f"Caption checkpoint not found: {checkpoint}")

    if checkpoint.name != "best.pt":
        raise SystemExit(
            "Caption evaluation currently uses best.pt. "
            "Please provide the run's best.pt checkpoint."
        )

    # Respect an explicitly supplied output directory.
    # Otherwise, use a run-specific location under reports.
    output_dir = (
        Path(args.output)
        if args.output
        else (
            Path("reports")
            / "captioning"
            / "evaluations"
            / run_dir.name
            / f"evaluation_{args.split}"
        )
    )

    # Never overwrite an existing evaluation.
    if output_dir.exists():
        raise SystemExit(
            f"Caption evaluation output already exists: {output_dir}\n"
            "Choose a fresh --output directory to preserve existing results."
        )

    ns = argparse.Namespace(
        run=[f"{run_dir.name}={run_dir}"],
        split=args.split,
        device=args.device,
        output=str(output_dir),
        with_retrieval=False,
        with_blip=False,
        gallery=False,
        bootstrap=1000,
        reference=None,
    )

    run_caption(ns)



def evaluate_colorization_cli(args) -> None:
    ckpt = Path(args.checkpoint)
    ns = argparse.Namespace(model=[f"{ckpt.parent.name}={ckpt}"], split=args.split,
                            split_file=getattr(args, "split_file", DEFAULT_SPLIT_FILE),
                            device=None if args.device == "auto" else args.device,
                            output=str(ckpt.parent / f"evaluation_{args.split}"),
                            batch_size=8, num_workers=0, subset=None,
                            history=[f"{ckpt.parent.name}={ckpt.parent / 'history.csv'}"]
                            if (ckpt.parent / "history.csv").is_file() else [],
                            zhang_repo=None, zhang_variant=["eccv16"], bootstrap=1000, reference=None)
    run_colorization(ns)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m src.evaluation.phase2_cli", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    c = sub.add_parser("caption", help="benchmark one or more caption runs")
    c.add_argument("--run", action="extend", nargs="+", metavar="LABEL=RUN_DIR")
    c.add_argument("--split", choices=["val", "test"], required=True)
    c.add_argument("--output", default="outputs/evaluation/caption")
    c.add_argument("--device", default="cpu")
    c.add_argument("--reference", default=None, help="label used as the paired-comparison reference")
    c.add_argument("--with-retrieval", action="store_true", help="nearest-training-image baseline (encodes ~11k images)")
    c.add_argument("--with-blip", action="store_true", help="optional zero-shot BLIP reference (needs transformers)")
    c.add_argument("--gallery", action="store_true", help="load test images for the failure gallery")
    c.add_argument("--bootstrap", type=int, default=1000)
    c.set_defaults(func=run_caption)

    o = sub.add_parser("colorization", help="benchmark one or more colorization checkpoints")
    o.add_argument("--model", action="extend", nargs="+", metavar="LABEL=best.pt")
    o.add_argument("--history", action="extend", nargs="+", metavar="LABEL=history.csv")
    o.add_argument("--split", choices=["val", "test"], required=True)
    o.add_argument("--split-file", default=DEFAULT_SPLIT_FILE)
    o.add_argument("--output", default="outputs/evaluation/colorization")
    o.add_argument("--device", default=None)
    o.add_argument("--batch-size", type=int, default=8)
    o.add_argument("--num-workers", type=int, default=0)
    o.add_argument("--subset", type=int, default=None, help="debug: first N training / N//4 val images")
    o.add_argument("--reference", default=None)
    o.add_argument("--zhang-repo", default=None, help="path to a clone of richzhang/colorization")
    o.add_argument("--zhang-variant", nargs="+", default=["eccv16"], choices=["eccv16", "siggraph17"])
    o.add_argument("--bootstrap", type=int, default=1000)
    o.set_defaults(func=run_colorization)

    r = sub.add_parser("report", help="write the markdown report section from saved results")
    r.add_argument("--caption-dir", default=None)
    r.add_argument("--colorization-dir", default=None)
    r.add_argument("--output", required=True, help="New Markdown file")
    r.set_defaults(func=run_report)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main(sys.argv[1:])
