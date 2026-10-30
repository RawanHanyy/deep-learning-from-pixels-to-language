"""Generic supervised training loop.

The trainer knows nothing about birds or about the scratch CNN: it receives a
model, two loaders, a config and a tracker. The pretrained models of teammate 3
use this same class, which guarantees the scratch-vs-transfer comparison is
fair (same loop, same loss, same schedule, same early stopping rule).
"""

import json
import logging
import math
import time
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn

from src.evaluation.predictions import evaluate_loader
from src.training.tracking import ExperimentTracker, NullTracker
from src.training.utils import atomic_save

logger = logging.getLogger(__name__)


def build_optimizer(model: nn.Module, cfg) -> torch.optim.Optimizer:
    # No weight decay on biases and BatchNorm parameters (1-D tensors).
    decay = [p for p in model.parameters() if p.requires_grad and p.ndim > 1]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.ndim <= 1]
    groups = [{"params": decay, "weight_decay": cfg.weight_decay},
              {"params": no_decay, "weight_decay": 0.0}]
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(groups, lr=cfg.lr)
    return torch.optim.SGD(groups, lr=cfg.lr, momentum=cfg.momentum, nesterov=True)


def build_scheduler(optimizer, cfg, steps_per_epoch: int):
    """Linear warm-up followed by cosine decay, stepped once per batch."""
    if cfg.scheduler == "none":
        return None
    total = cfg.epochs * steps_per_epoch
    warmup = cfg.warmup_epochs * steps_per_epoch

    def factor(step):
        if warmup > 0 and step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total - warmup)
        cosine = 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))
        return cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


class Trainer:
    def __init__(self, model, train_loader, val_loader, cfg, run_dir,
                 device: torch.device, tracker: Optional[ExperimentTracker] = None,
                 checkpoint_extras: Optional[dict] = None,
                 log_checkpoints: bool = False):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.cfg = cfg
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.device = device
        self.tracker = tracker or NullTracker()
        self.extras = checkpoint_extras or {}
        self.log_checkpoints = log_checkpoints

        self.criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
        self.optimizer = build_optimizer(self.model, cfg)
        self.scheduler = build_scheduler(self.optimizer, cfg, len(train_loader))
        self.use_amp = cfg.amp and device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        self.history: list = []
        self.best_acc, self.best_loss, self.best_epoch = -1.0, float("inf"), -1
        self.epochs_without_improvement = 0
        self.start_epoch = 0

    # ----------------------------------------------------------- one epoch
    def _train_one_epoch(self, epoch: int) -> dict:
        self.model.train()
        loss_sum, opt_loss_sum, correct, seen = 0.0, 0.0, 0, 0
        for step, batch in enumerate(self.train_loader):
            x = batch["image"].to(self.device, non_blocking=True)
            y = batch["label"].to(self.device, non_blocking=True)
            self.optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=self.device.type, dtype=torch.float16,
                                enabled=self.use_amp):
                logits = self.model(x)
                loss = self.criterion(logits, y)
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite loss at epoch {epoch}, step {step}. "
                    "Lower the learning rate or disable amp."
                )
            self.scaler.scale(loss).backward()
            if self.cfg.grad_clip:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
            self.scaler.step(self.optimizer)

            old_scale = self.scaler.get_scale()
            self.scaler.update()
            new_scale = self.scaler.get_scale()

            if self.scheduler and new_scale >= old_scale:
                self.scheduler.step()

            n = y.shape[0]
            # Report plain cross-entropy (same definition as val_loss) so the
            # train/validation curves are comparable; the optimised loss
            # (with label smoothing) is logged separately.
            plain = F.cross_entropy(logits.detach().float(), y)
            loss_sum += plain.item() * n
            opt_loss_sum += loss.item() * n
            correct += (logits.argmax(1) == y).sum().item()
            seen += n
        return {"train_loss": loss_sum / seen, "train_loss_smoothed": opt_loss_sum / seen,
                "train_acc": correct / seen}

    # ------------------------------------------------------- checkpointing
    def _payload(self, epoch: int) -> dict:
        return {
            "epoch": epoch,
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": self.scheduler.state_dict() if self.scheduler else None,
            "scaler_state": self.scaler.state_dict(),
            "history": self.history,
            "best_acc": self.best_acc,
            "best_loss": self.best_loss,
            "best_epoch": self.best_epoch,
            "epochs_without_improvement": self.epochs_without_improvement,
            **self.extras,
        }

    def resume(self, path):
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state"])
        self.optimizer.load_state_dict(ckpt["optimizer_state"])
        if self.scheduler and ckpt["scheduler_state"]:
            self.scheduler.load_state_dict(ckpt["scheduler_state"])
        self.scaler.load_state_dict(ckpt["scaler_state"])
        self.history = ckpt["history"]
        self.best_acc, self.best_loss = ckpt["best_acc"], ckpt["best_loss"]
        self.best_epoch = ckpt["best_epoch"]
        self.epochs_without_improvement = ckpt["epochs_without_improvement"]
        self.start_epoch = ckpt["epoch"] + 1
        logger.info("Resumed from %s at epoch %d", path, self.start_epoch)

    def _is_better(self, acc, loss) -> bool:
        # Higher accuracy wins; ties are broken by lower validation loss.
        return acc > self.best_acc or (acc == self.best_acc and loss < self.best_loss)

    # ----------------------------------------------------------------- fit
    def fit(self) -> list:
        cfg = self.cfg
        for epoch in range(self.start_epoch, cfg.epochs):
            t0 = time.time()
            train_stats = self._train_one_epoch(epoch)
            val = evaluate_loader(self.model, self.val_loader, self.device, self.use_amp)

            record = {
                "epoch": epoch, **train_stats,
                "val_loss": val["loss"], "val_acc": val["acc"], "val_top5": val["top5"],
                "lr": self.optimizer.param_groups[0]["lr"],
                "epoch_time_s": time.time() - t0,
            }
            self.history.append(record)
            self.tracker.log_metrics({k: v for k, v in record.items() if k != "epoch"},
                                     step=epoch)

            improved = self._is_better(val["acc"], val["loss"])
            if improved:
                self.best_acc, self.best_loss, self.best_epoch = val["acc"], val["loss"], epoch
                self.epochs_without_improvement = 0
                atomic_save(self._payload(epoch), self.run_dir / "best.pt")
            else:
                self.epochs_without_improvement += 1
            atomic_save(self._payload(epoch), self.run_dir / "last.pt")
            self._write_history()

            logger.info(
                "epoch %3d/%d | train loss %.3f acc %.3f | val loss %.3f acc %.3f "
                "top5 %.3f | lr %.2e | %.0fs %s",
                epoch + 1, cfg.epochs, record["train_loss"], record["train_acc"],
                record["val_loss"], record["val_acc"], record["val_top5"],
                record["lr"], record["epoch_time_s"], "*" if improved else "",
            )

            patience = cfg.early_stopping_patience
            if patience and self.epochs_without_improvement >= patience:
                logger.info("Early stopping: no improvement for %d epochs", patience)
                break
        return self.history

    def _write_history(self):
        (self.run_dir / "history.json").write_text(json.dumps(self.history, indent=2))
