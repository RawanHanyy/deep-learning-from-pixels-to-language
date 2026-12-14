"""Retrospectively import EXISTING colorization histories into MLflow.

Usage from repository root:
  python scripts/backfill_colorization_mlflow.py              # preflight only
  python scripts/backfill_colorization_mlflow.py --import-runs
  python scripts/backfill_colorization_mlflow.py --import-runs --tracking-uri sqlite:///mlflow.db

Does not train, evaluate, alter checkpoints, or access the test set.
Historical MLflow records are explicitly tagged as retrospective imports.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path

RUNS = {
    'V1_RGB_frozen': ('transfer18_finetune_rawan_full_v1', 'rgb_frozen', 'audit_v1'),
    'V2_RGB_chroma_loss': ('transfer18_chroma_v2_full', 'rgb_chroma_penalty', 'audit_v2'),
    'V3_RGB_unfrozen': ('transfer18_unfrozen_v3_full', 'rgb_unfrozen', 'audit_v3'),
    'V4_Lab_frozen': ('transfer18_lab_v4_full', 'lab_ab_frozen', 'audit_v4'),
}

def read_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f'Empty history: {path}')
    return rows

def numbers(row):
    metrics = {}
    for k, v in row.items():
        if k == 'epoch' or not v:
            continue
        try:
            num = float(v)
        except (ValueError, TypeError):
            continue
        if math.isfinite(num):
            metrics[k] = num
    return metrics

def checkpoint_meta(path):
    # Read-only metadata. Note: torch.load is only safe for your OWN trusted checkpoints.
    if not path.is_file():
        return {}, 'missing'
    try:
        import torch
        obj = torch.load(path, map_location='cpu', weights_only=True)
    except Exception as e:
        return {}, f'unreadable: {type(e).__name__}: {e}'
    allowed = ('experiment', 'frozen', 'decoder_width', 'size', 'epoch',
               'best_val_mae', 'encoder_lr', 'decoder_lr', 'chroma_weight',
               'rgb_weight', 'encoder_checkpoint')
    return {k: obj[k] for k in allowed if k in obj and isinstance(obj[k], (str, int, float, bool))}, 'ok'

def collect(root):
    records = []
    for name, (directory, method, audit_name) in RUNS.items():
        run_dir = root / 'outputs' / 'colorization' / directory
        history_path = run_dir / 'history.csv'
        checkpoint_path = run_dir / 'best.pt'
        audit_path = run_dir / audit_name / 'validation_summary.json'
        if not history_path.is_file():
            raise FileNotFoundError(f'{name}: history.csv missing: {history_path}\nLocate your original full-training folder before importing.')
        rows = read_csv(history_path)
        meta, ckpt_status = checkpoint_meta(checkpoint_path)
        audit = json.loads(audit_path.read_text(encoding='utf-8')) if audit_path.is_file() else None
        records.append(dict(name=name, method=method, run_dir=run_dir,
                            history_path=history_path, checkpoint_path=checkpoint_path,
                            audit_path=audit_path, rows=rows, metadata=meta,
                            checkpoint_status=ckpt_status, audit=audit))
    return records

def run():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--repo-root', type=Path, default=Path.cwd())
    ap.add_argument('--import-runs', action='store_true', help='Explicitly write retrospective MLflow runs')
    ap.add_argument('--tracking-uri', default=None, help='Optional URI; default: local file ./mlruns')
    ap.add_argument('--experiment', default='Rawan_Colorization_V1_to_V4')
    args = ap.parse_args()
    root = args.repo_root.resolve()
    records = collect(root)
    print('Checked saved FULL-TRAINING files. No training/evaluation/test data accessed.')
    for rec in records:
        min_mae = min(float(r['val_mae']) for r in rec['rows'] if r.get('val_mae'))
        print(f"{rec['name']}: {len(rec['rows'])} epochs, best logged val MAE={min_mae:.6f}, "
              f"checkpoint={rec['checkpoint_status']}, audit={'yes' if rec['audit'] else 'missing'}")
    if not args.import_runs:
        print('\nPREFLIGHT ONLY. Add --import-runs after checking file paths and histories.')
        return
    try:
        import mlflow
    except ImportError as exc:
        raise SystemExit('MLflow missing. Run: python -m pip install mlflow') from exc
    if args.tracking_uri:
        mlflow.set_tracking_uri(args.tracking_uri)
    else:
        mlflow.set_tracking_uri((root / 'mlruns').as_uri())
    mlflow.set_experiment(args.experiment)
    for rec in records:
        # Distinct run name; no fabricated historical timestamps.
        with mlflow.start_run(run_name=rec['name']):
            mlflow.set_tags({
                'task': 'image_colorization',
                'run_type': 'retrospective_import',
                'original_training_tracking': 'CSV history + saved checkpoint',
                'data_split': 'CUB_train held-out validation; not official test',
                'variant': rec['method'],
                'source_path': rec['run_dir'].relative_to(root).as_posix(),
            })
            meta = rec['metadata']
            params = {'variant': rec['method'], 'history_epochs': len(rec['rows']),
                      'history_source': rec['history_path'].relative_to(root).as_posix(),
                      'split_file': 'outputs/splits/split_seed42_val0.15.json'}
            params.update({k: str(v) for k, v in meta.items()})
            mlflow.log_params(params)
            for n, row in enumerate(rec['rows'], start=1):
                step = int(float(row.get('epoch') or n))
                if (vals := numbers(row)):
                    mlflow.log_metrics(vals, step=step)
            if rec['audit']:
                audit_model = rec['audit'].get('model', {})
                audit_metrics = {f'final_validation_{key}': float(val)
                                 for key, val in audit_model.items()
                                 if isinstance(val, (int, float)) and math.isfinite(float(val))}
                if audit_metrics:
                    mlflow.log_metrics(audit_metrics)
                mlflow.log_artifact(str(rec['audit_path']), artifact_path='validation_audit')
            mlflow.log_artifact(str(rec['history_path']), artifact_path='original_training_history')
            mlflow.set_tag('checkpoint_local_path', str(rec['checkpoint_path']))
            mlflow.set_tag('checkpoint_exists_on_import', rec['checkpoint_path'].is_file())
            # Do NOT log huge model files automatically; their trusted Drive reference is supplied separately.
            print(f"Imported {rec['name']} (historical run, not live tracking)")
    print('Done. Explore runs with: python -m mlflow ui --backend-store-uri', mlflow.get_tracking_uri())

if __name__ == '__main__':
    run()
