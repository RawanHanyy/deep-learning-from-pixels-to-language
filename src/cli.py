"""Command-line entry point.

    python -m src.cli train    --task classification --config configs/cls_scratch_residual.yaml
    python -m src.cli evaluate --task classification --checkpoint outputs/runs/<run>/best.pt --split test
    python -m src.cli predict  --task classification --checkpoint outputs/runs/<run>/best.pt --image bird.jpg
    python -m src.cli summary  --config configs/cls_scratch_residual.yaml
    python -m src.cli search   --config configs/cls_scratch_residual.yaml --space configs/search_space_scratch.yaml --method random --trials 8
    python -m src.cli plot     --runs outputs/runs/a outputs/runs/b --output outputs/compare.png
    python -m src.cli compare-search --grid outputs/runs/tune_scratch_grid.csv --random outputs/runs/tune_scratch_random.csv

Tasks are registered in ``TASKS``; colorization and captioning (Milestone 2)
add their own entry without touching the existing commands.
"""

import argparse
import json
import logging
import sys
from pathlib import Path


# ------------------------------------------------------------ classification
def _cls_train(args):
    from src.training.classification import run_classification
    from src.training.config import load_config

    cfg = load_config(args.config, args.set)
    cfg.task = "classification"
    results = run_classification(cfg, resume=args.resume)
    print(json.dumps(results, indent=2))

def _caption_train(args):
    from src.training.captioning import run_caption_training

    if args.set:
        raise SystemExit(
            "--set is currently supported only for classification."
        )

    if args.resume:
        raise SystemExit(
            "Captioning resume is not currently supported through the CLI."
        )

    run_dir = run_caption_training(
        args.config,
        smoke_batches=args.smoke_batches,
    )

    print(f"Caption training completed. Run directory: {run_dir}")

def _colorization_train(args):
    import yaml

    if args.set:
        raise SystemExit(
            "--set is currently supported only for classification."
        )

    if args.resume:
        raise SystemExit(
            "Colorization resume is not currently supported through the CLI."
        )

    if args.smoke_batches is not None:
        raise SystemExit(
            "--smoke-batches is currently supported only for captioning."
        )

    config_path = Path(args.config)

    if not config_path.is_file():
        raise FileNotFoundError(
            f"Colorization config not found: {config_path}"
        )

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    if not isinstance(config, dict):
        raise ValueError("Colorization config must contain a YAML mapping.")

    version = str(config.pop("version", "v1")).lower()

    # Select the appropriate existing training implementation.
    if version == "v1":
        from src.training.colorization import run_colorization
        train_fn = run_colorization

    elif version == "v2":
        from src.training.colorization_v2 import run_colorization_v2
        train_fn = run_colorization_v2

    elif version == "v3":
        from src.training.colorization_v3 import run_colorization_v3
        train_fn = run_colorization_v3

    elif version == "v4":
        from src.training.colorization_v4 import run_colorization_v4
        train_fn = run_colorization_v4

    else:
        raise ValueError(
            f"Unsupported colorization version: {version}. "
            "Choose v1, v2, v3, or v4."
        )

    # Let the training implementation select CUDA automatically.
    if config.get("device") == "auto":
        config["device"] = None

    output_dir = config.get("output_dir")

    model, history = train_fn(**config)

    print(f"Colorization {version.upper()} training completed.")
    print(f"Output directory: {output_dir}")
    print(f"Completed epochs: {len(history)}")

def _colorization_train(args):
    import yaml
    from src.training.colorization_v4 import run_colorization_v4

    if args.set:
        raise SystemExit(
            "--set is currently supported only for classification."
        )

    if args.resume:
        raise SystemExit(
            "Colorization resume is not currently supported."
        )

    if args.smoke_batches is not None:
        raise SystemExit(
            "--smoke-batches is currently supported only for captioning."
        )

    config_path = Path(args.config)

    if not config_path.is_file():
        raise FileNotFoundError(
            f"Configuration file not found: {config_path}"
        )

    config = yaml.safe_load(
        config_path.read_text(encoding="utf-8")
    )

    if not isinstance(config, dict):
        raise ValueError("Configuration must contain a YAML mapping.")

    version = str(config.pop("version", "")).lower()

    if version != "v4":
        raise ValueError(
            f"Expected colorization version v4, received: {version}"
        )

    if config.get("device") == "auto":
        config["device"] = None

    output_dir = config.get("output_dir")

    model, history = run_colorization_v4(**config)

    print("Colorization V4 training completed.")
    print(f"Output directory: {output_dir}")
    print(f"Completed epochs: {len(history)}")

def _caption_predict(args):
    from src.evaluation.caption_inference import predict_local_image

    checkpoint = Path(args.checkpoint)

    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    result = predict_local_image(
        checkpoint.parent,
        Path(args.image),
        device_name=args.device,
        checkpoint_path=checkpoint,
    )

    print(f"Run: {result['run_name']}")
    print(f"Image: {result['image_path']}")
    print(f"Generated caption: {result['caption']}")

def _colorization_evaluate(args):
    from src.evaluation.colorization_v4_audit import (
        run_v4_validation_audit,
    )

    if not args.encoder_checkpoint:
        raise SystemExit(
            "Colorization evaluation requires --encoder-checkpoint."
        )

    if args.split != "val":
        raise SystemExit(
            "Current V4 audit supports validation only. "
            "Use --split val."
        )

    result = run_v4_validation_audit(
        encoder_checkpoint=args.encoder_checkpoint,
        model_checkpoint=args.checkpoint,
        split_file=args.split_file,
        output_dir=args.output or str(
            Path(args.checkpoint).parent / "audit_v4"
        ),
        device=None if args.device == "auto" else args.device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    print(json.dumps(result, indent=2))

def _cls_evaluate(args):
    import torch
    from src.evaluation.predictions import evaluate_loader, save_predictions
    from src.evaluation.metrics import confusion_matrix
    from src.visualization.confusion import save_confusion_outputs
    from src.models import load_classifier
    from src.training.config import DataConfig, _build
    from src.training.loaders import build_classification_data
    from src.training.utils import resolve_device

    device = resolve_device(args.device)
    model, ckpt = load_classifier(args.checkpoint, map_location=device)
    model.to(device)
    data_cfg = _build(DataConfig, ckpt["config"]["data"])
    seed = ckpt["config"]["train"]["seed"]
    data = build_classification_data(data_cfg, seed=seed)
    loader = data.test_loader if args.split == "test" else data.val_loader
    result = evaluate_loader(model, loader, device)
    out = Path(args.checkpoint).parent / f"predictions_{args.split}.npz"
    predictions = result.pop("predictions")
    save_predictions(predictions, out)
    matrix = confusion_matrix(
        predictions["labels"].cpu().numpy(),
        predictions["logits"].argmax(dim=1).cpu().numpy(),
        len(ckpt["class_names"]),
    )
    confusion_paths = save_confusion_outputs(
        matrix, ckpt["class_names"], out.parent, args.split,
    )
    metrics_path = out.parent / f"metrics_{args.split}.json"
    report = {
        "split": args.split,
        "checkpoint": str(args.checkpoint),
        **result,
        "saved": str(out),
        "confusion_outputs": confusion_paths,
    }
    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({**report, "metrics_saved": str(metrics_path)}, indent=2))


def _cls_gradcam(args):
    from src.visualization.gradcam_image import explain_image

    report = explain_image(args.checkpoint, args.image, args.output,
                           target=args.target, true_label=args.true_label,
                           device=args.device, alpha=args.alpha)
    print(json.dumps({**report, "output_dir": args.output}, indent=2))


def _cls_predict(args):
    from src.evaluation.inference import predict_image

    for name, prob in predict_image(args.checkpoint, args.image, args.topk, args.device):
        print(f"{prob * 100:6.2f}%  {name}")


def _colorization_predict(args):
    from src.evaluation.colorization_inference import (
        predict_colorization_image,
    )

    if not args.encoder_checkpoint:
        raise SystemExit(
            "Colorization prediction requires --encoder-checkpoint."
        )

    result = predict_colorization_image(
        checkpoint_path=args.checkpoint,
        encoder_checkpoint=args.encoder_checkpoint,
        image_path=args.image,
        output_path=args.output,
        device=args.device,
    )

    print(json.dumps(result, indent=2))


def _colorization_evaluate(args):
    from src.evaluation.colorization_v4_audit import (
        run_v4_validation_audit,
    )

    if not args.encoder_checkpoint:
        raise SystemExit(
            "Colorization evaluation requires --encoder-checkpoint."
        )

    if args.split != "val":
        raise SystemExit(
            "The current V4 audit supports validation only. "
            "Use --split val. Official test evaluation requires "
            "a separate test evaluator."
        )

    result = run_v4_validation_audit(
        encoder_checkpoint=args.encoder_checkpoint,
        model_checkpoint=args.checkpoint,
        split_file=args.split_file,
        output_dir=args.output or str(
            Path(args.checkpoint).parent / "audit_v4"
        ),
        device=None if args.device == "auto" else args.device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    print(json.dumps(result, indent=2))

def _cls_summary(args):
    from src.models import build_classifier
    from src.models.summary import describe_classifier
    from src.training.config import load_config

    cfg = load_config(args.config, args.set)
    model = build_classifier(cfg.model.encoder, cfg.model.encoder_params, 200,
                             cfg.model.head_dropout, cfg.model.head_hidden_dim)
    print(describe_classifier(model, cfg.data.image_size))


def _cls_search(args):
    from src.training.config import load_config, read_yaml
    from src.training.search import run_search

    cfg = load_config(args.config, args.set)
    space = read_yaml(args.space)
    table = run_search(cfg, space, args.method, args.trials, args.seed, args.prefix)
    print(table.to_string(index=False))


TASKS = {
    "classification": {
        "train": _cls_train, "evaluate": _cls_evaluate,
        "predict": _cls_predict, "summary": _cls_summary,
        "search": _cls_search,
        "gradcam": _cls_gradcam,
    },
    "caption": {
        "train": _caption_train,
        "predict": _caption_predict,
    },

    "colorization": {
        "train": _colorization_train,
    },
    "colorization": {
    "train": _colorization_train,
    "predict": _colorization_predict,
    "evaluate": _colorization_evaluate,
    },
}


def _dispatch(args):
    handlers = TASKS.get(args.task)
    if handlers is None or args.command not in handlers:
        sys.exit(f"Task '{args.task}' does not support '{args.command}' yet "
                 f"(available tasks: {sorted(TASKS)})")
    handlers[args.command](args)


def _plot(args):
    from src.visualization.curves import plot_run_comparison

    plot_run_comparison(args.runs, args.output, args.labels)
    print(f"saved {args.output}")


def _compare_search(args):
    from src.training.search import compare_searches
    from src.visualization.curves import plot_search_comparison

    print(compare_searches(args.grid, args.random).to_string(index=False))
    plot_search_comparison(args.grid, args.random, args.output)
    print(f"saved {args.output}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m src.cli",
                                     description="From Pixels to Language")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_task(p):
        p.add_argument("--task", default="classification",
                       choices=["classification", "colorization", "caption"])

    p = sub.add_parser("train", help="train a model")
    add_task(p)
    p.add_argument("--config", required=True, help="YAML experiment config")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="override config values, e.g. train.lr=0.0005")
    p.add_argument("--resume", action="store_true",
                   help="continue outputs/runs/<name> from its last.pt")
    p.add_argument(
    "--smoke-batches",
    type=int,
    default=None,
    help="Captioning only: limit training to a few batches for testing.",)

    p.set_defaults(func=_dispatch)

    p = sub.add_parser("evaluate", help="evaluate a checkpoint on val or test")
    add_task(p)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--device", default="auto")
    p.add_argument(
    "--encoder-checkpoint",
    default=None,
    help="Required for colorization evaluation.",
    )

    p.add_argument(
    "--split-file",
    default="outputs/splits/split_seed42_val0.15.json",
    help="Dataset split definition.",
    )

    p.add_argument(
    "--output",
    default=None,
    help="Optional evaluation output directory.",
    )

    p.add_argument(
    "--batch-size",
    type=int,
    default=4,
    help="Evaluation batch size.",
    )

    p.add_argument(
    "--num-workers",
    type=int,
    default=0,
    help="DataLoader worker count.",
    )
    p.set_defaults(func=_dispatch)

    p = sub.add_parser("predict", help="run inference on one image")
    add_task(p)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--topk", type=int, default=5)
    p.add_argument("--device", default="auto")
    p.add_argument(
    "--encoder-checkpoint",
    default=None,
    help="Required for colorization: pretrained encoder checkpoint.",)
    p.add_argument(
    "--output",
    default=None,
    help="Optional output image path for colorization.",)
    p.set_defaults(func=_dispatch)

    p = sub.add_parser("gradcam", help="explain a classification image with Grad-CAM")
    add_task(p)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--output", required=True, help="output folder; use a distinct folder per image/target")
    p.add_argument("--target", type=int, default=None, help="zero-based class index; default: predicted class")
    p.add_argument("--true-label", type=int, default=None, help="optional zero-based ground-truth class index")
    p.add_argument("--alpha", type=float, default=0.4, help="maximum overlay opacity, 0 to 1")
    p.add_argument("--device", default="auto")
    p.set_defaults(func=_dispatch)

    p = sub.add_parser("summary", help="print the architecture table")
    add_task(p)
    p.add_argument("--config", required=True)
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    p.set_defaults(func=_dispatch)

    p = sub.add_parser("search", help="grid / random hyper-parameter search")
    add_task(p)
    p.add_argument("--config", required=True, help="base experiment config")
    p.add_argument("--space", required=True, help="YAML search space")
    p.add_argument("--method", choices=["grid", "random"], required=True)
    p.add_argument("--trials", type=int, default=10, help="random search only")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--prefix", default="tune_scratch",
                   help="run-name prefix (runs become <prefix>_<method>_NN)")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    p.set_defaults(func=_dispatch)

    p = sub.add_parser("plot", help="compare validation curves of several runs")
    p.add_argument("--runs", nargs="+", required=True, help="run directories")
    p.add_argument("--labels", nargs="*", default=None)
    p.add_argument("--output", default="outputs/run_comparison.png")
    p.set_defaults(func=_plot)

    p = sub.add_parser("compare-search", help="compare grid vs random search CSVs")
    p.add_argument("--grid", required=True, help="e.g. outputs/runs/tune_scratch_grid.csv")
    p.add_argument("--random", required=True, help="e.g. outputs/runs/tune_scratch_random.csv")
    p.add_argument("--output", default="outputs/tuning_comparison.png")
    p.set_defaults(func=_compare_search)
    return parser


def main(argv=None):
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
