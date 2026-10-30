"""End-to-end classification pipeline: data -> model -> train -> evaluate.

``run_classification`` is a plain function that takes a config object and
returns a dictionary of results. The CLI calls it, and so can a
hyper-parameter search (grid / random / Optuna) that builds configs in code.
"""

import json
import logging
import time
from pathlib import Path

import torch

from src.evaluation.metrics import macro_precision_recall_f1
from src.evaluation.predictions import evaluate_loader, save_predictions
from src.models import build_classifier, load_classifier, save_encoder
from src.models.summary import count_parameters, describe_classifier
from src.training.config import ExperimentConfig, flatten, save_config
from src.training.loaders import build_classification_data
from src.training.tracking import build_tracker
from src.training.trainer import Trainer
from src.training.utils import resolve_device, set_seed, unique_dir
from src.visualization.curves import plot_history

logger = logging.getLogger(__name__)


def _model_spec(cfg: ExperimentConfig, num_classes: int) -> dict:
    return {
        "encoder_name": cfg.model.encoder,
        "encoder_params": dict(cfg.model.encoder_params),
        "num_classes": num_classes,
        "head_dropout": cfg.model.head_dropout,
        "head_hidden_dim": cfg.model.head_hidden_dim,
    }


def _macro_metrics(predictions: dict, num_classes: int, prefix: str) -> dict:
    scores = macro_precision_recall_f1(
        predictions["labels"].numpy(),
        predictions["logits"].argmax(1).numpy(), num_classes)
    return {f"{prefix}_{k}": v for k, v in scores.items()}


def run_classification(cfg: ExperimentConfig, resume: bool = False,
                       hf_train=None, hf_test=None) -> dict:
    set_seed(cfg.train.seed)
    device = resolve_device(cfg.train.device)

    base = Path(cfg.output_dir)
    if resume:
        run_dir = base / cfg.name
        if not (run_dir / "last.pt").exists():
            raise FileNotFoundError(f"Nothing to resume: {run_dir / 'last.pt'} missing")
    else:
        run_dir = unique_dir(base, cfg.name)
    run_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, run_dir / "config.yaml")

    data = build_classification_data(cfg.data, hf_train, hf_test, seed=cfg.train.seed)
    spec = _model_spec(cfg, data.num_classes)
    model = build_classifier(spec["encoder_name"], spec["encoder_params"],
                             spec["num_classes"], spec["head_dropout"],
                             spec["head_hidden_dim"])
    summary_text = describe_classifier(model.to(device), cfg.data.image_size)
    (run_dir / "model_summary.txt").write_text(summary_text)
    logger.info("\n%s", summary_text)

    extras = {
        "model_spec": spec, "class_names": data.class_names,
        "mean": data.mean, "std": data.std,
        "image_size": cfg.data.image_size, "config": cfg.to_dict(),
    }
    tracker = build_tracker(cfg.tracking, run_name=run_dir.name,
                            tags={"task": cfg.task, "model": cfg.model.encoder})
    tracker.log_params({
        **flatten(cfg.to_dict()),
        "n_params": count_parameters(model),
        **{f"n_{k}": v for k, v in data.sizes.items()},
        "device": str(device),
    })

    trainer = Trainer(model, data.train_loader, data.val_loader, cfg.train, run_dir,
                      device, tracker, extras, cfg.tracking.log_checkpoints)
    if resume:
        trainer.resume(run_dir / "last.pt")

    started = time.time()
    try:
        history = trainer.fit()

        # ---- final evaluation with the *best* (validation-selected) weights
        best_model, _ = load_classifier(run_dir / "best.pt", map_location=device)
        best_model.to(device)
        val = evaluate_loader(best_model, data.val_loader, device, trainer.use_amp)
        val_preds = val.pop("predictions")
        save_predictions(val_preds, run_dir / "predictions_val.npz")
        results = {
            "run_dir": str(run_dir), "name": cfg.name,
            "best_epoch": trainer.best_epoch, "epochs_run": len(history),
            "n_params": count_parameters(model),
            "val_loss": val["loss"], "val_acc": val["acc"], "val_top5": val["top5"],
            "final_train_acc": history[-1]["train_acc"],
            "train_time_min": (time.time() - started) / 60,
            **_macro_metrics(val_preds, data.num_classes, "val"),
        }
        if cfg.train.evaluate_test:
            test = evaluate_loader(best_model, data.test_loader, device, trainer.use_amp)
            test_preds = test.pop("predictions")
            save_predictions(test_preds, run_dir / "predictions_test.npz")
            results.update({"test_loss": test["loss"], "test_acc": test["acc"],
                            "test_top5": test["top5"],
                            **_macro_metrics(test_preds, data.num_classes, "test")})

        save_encoder(best_model, run_dir / "encoder_best.pt", meta={
            "mean": data.mean, "std": data.std, "image_size": cfg.data.image_size,
            "source_run": run_dir.name, "val_acc": val["acc"],
        })
        plot_history(history, run_dir / "curves.png", title=cfg.name,
                     best_epoch=trainer.best_epoch)
        (run_dir / "summary.json").write_text(json.dumps(results, indent=2))

        tracker.log_metrics({f"final_{k}": v for k, v in results.items()
                             if isinstance(v, (int, float))}, step=len(history))
        for artifact in ("config.yaml", "history.json", "summary.json",
                         "model_summary.txt", "curves.png"):
            tracker.log_artifact(run_dir / artifact)
        if cfg.tracking.log_checkpoints:
            tracker.log_artifact(run_dir / "best.pt")
            tracker.log_artifact(run_dir / "encoder_best.pt")
        tracker.end("FINISHED")
        return results
    except BaseException:
        tracker.end("FAILED")
        raise
