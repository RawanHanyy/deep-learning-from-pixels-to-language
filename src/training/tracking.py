"""Experiment tracking behind a small interface.

The trainer only knows ``ExperimentTracker``; MLflow is one implementation.
Switching to Weights & Biases means writing one more subclass, nothing else.
"""

import logging
from abc import ABC, abstractmethod
from pathlib import Path

logger = logging.getLogger(__name__)


class ExperimentTracker(ABC):
    @abstractmethod
    def log_params(self, params: dict): ...

    @abstractmethod
    def log_metrics(self, metrics: dict, step: int): ...

    @abstractmethod
    def log_artifact(self, path): ...

    @abstractmethod
    def end(self, status: str = "FINISHED"): ...


class NullTracker(ExperimentTracker):
    """Does nothing (unit tests, or ``tracking.backend: none``)."""

    def log_params(self, params): pass
    def log_metrics(self, metrics, step): pass
    def log_artifact(self, path): pass
    def end(self, status="FINISHED"): pass


class MLflowTracker(ExperimentTracker):
    def __init__(self, experiment_name, run_name, tracking_uri=None, tags=None):
        import mlflow

        self._mlflow = mlflow
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)
        self._run = mlflow.start_run(run_name=run_name)
        if tags:
            mlflow.set_tags(tags)

    def log_params(self, params):
        # MLflow limits parameter values to 500 chars.
        self._mlflow.log_params({k: str(v)[:500] for k, v in params.items()})

    def log_metrics(self, metrics, step):
        self._mlflow.log_metrics(
            {k: float(v) for k, v in metrics.items()}, step=step
        )

    def log_artifact(self, path):
        if Path(path).exists():
            self._mlflow.log_artifact(str(path))

    def end(self, status="FINISHED"):
        self._mlflow.end_run(status=status)


def build_tracker(cfg, run_name: str, tags=None) -> ExperimentTracker:
    if cfg.backend == "none":
        return NullTracker()
    try:
        return MLflowTracker(
            cfg.experiment_name, run_name, cfg.tracking_uri, tags
        )
    except ImportError:
        logger.warning("mlflow is not installed -> tracking disabled. "
                       "Run: pip install mlflow")
        return NullTracker()
