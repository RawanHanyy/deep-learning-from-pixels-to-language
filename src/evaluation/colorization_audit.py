"""Frozen validation audit for a trained CUB colorization model.

Does not retrain, select a new model, or access the official test set.
Outputs a deterministic gallery and full-validation quantitative comparisons.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.models.colorization import build_colorization_model
from src.data.colorization import load_colorization_loaders


def psnr_from_mse(mse):
    """PSNR for inputs with pixel range [0, 1]."""
    return -10.0 * np.log10(max(float(mse), 1e-12))


def per_image_metrics(pred, target):
    """One MAE/MSE/colorfulness result per image, on CPU or GPU."""
    pred = pred.clamp(0, 1)
    target = target.clamp(0, 1)
    error = pred - target
    mae = error.abs().mean(dim=(1, 2, 3))
    mse = error.square().mean(dim=(1, 2, 3))
    # An RGB pixel's range (max minus min channel) is 0 for grayscale;
    # this simple metric describes channel separation, not perceptual quality.
    chroma_pred = (pred.amax(dim=1) - pred.amin(dim=1)).mean(dim=(1, 2))
    chroma_target = (target.amax(dim=1) - target.amin(dim=1)).mean(dim=(1, 2))
    return mae, mse, chroma_pred, chroma_target


def _save_csv(path, rows):
    if not rows:
        raise ValueError("Audit produced no validation rows")
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _summary(rows, prefix):
    arr = lambda k: np.array([r[k] for r in rows], dtype=np.float64)
    return {
        "mae": float(arr(f"{prefix}_mae").mean()),
        "mse": float(arr(f"{prefix}_mse").mean()),
        "pooled_psnr_db": psnr_from_mse(arr(f"{prefix}_mse").mean()),
        "mean_per_image_psnr_db": float(arr(f"{prefix}_psnr_db").mean()),
    }


def evaluate_validation(model, val_loader, device):
    model.eval()
    rows = []
    # Labels used only for gallery diversity; no labels influence model predictions.
    dataset = val_loader.dataset
    all_labels = dataset.ds["label"]
    with torch.inference_mode():
        for batch in val_loader:
            x = batch["input"].to(device)
            target = batch["target"].to(device)
            pred = model(x).clamp(0, 1)
            # Replicate luminance as RGB for the no-learning reference baseline.
            gray_rgb = batch["gray"].to(device).repeat(1, 3, 1, 1)
            pm, ps, pc, tc = per_image_metrics(pred, target)
            gm, gs, _, _ = per_image_metrics(gray_rgb, target)
            for j, idx_tensor in enumerate(batch["index"]):
                idx = int(idx_tensor)
                rows.append({
                    "image_index": idx,
                    "class_id": int(all_labels[idx]),
                    "model_mae": float(pm[j]),
                    "model_mse": float(ps[j]),
                    "model_psnr_db": psnr_from_mse(float(ps[j])),
                    "gray_mae": float(gm[j]),
                    "gray_mse": float(gs[j]),
                    "gray_psnr_db": psnr_from_mse(float(gs[j])),
                    "pred_channel_range": float(pc[j]),
                    "target_channel_range": float(tc[j]),
                })
    return rows


def choose_examples(rows, per_group=4, seed=42):
    """12 species-spread examples and two explicitly diagnostic groups.

    First group is deterministic class-spread, not results-selected.
    Diagnostic groups are intentionally selected using validation metrics.
    They MUST NOT be used to tune/select the model without proper controls.
    """
    rng = np.random.default_rng(seed)
    by_class = {}
    for r in rows:
        by_class.setdefault(r["class_id"], []).append(r)
    classes = sorted(by_class)
    n_main = per_group * 3
    positions = np.linspace(0, len(classes)-1, min(n_main,len(classes))).round().astype(int)
    typical = []
    used = set()
    for pos in positions:
        candidates = by_class[classes[pos]]
        r = candidates[int(rng.integers(0, len(candidates)))]
        if r["image_index"] not in used:
            typical.append(r)
            used.add(r["image_index"])
    high_chroma = []
    for r in sorted(rows, key=lambda r: (-r["target_channel_range"],r["image_index"])):
        if r["image_index"] not in used:
            high_chroma.append(r); used.add(r["image_index"])
            if len(high_chroma) == per_group: break
    worst = []
    for r in sorted(rows, key=lambda r: (-r["model_mae"],r["image_index"])):
        if r["image_index"] not in used:
            worst.append(r); used.add(r["image_index"])
            if len(worst) == per_group: break
    return [("Class-spread", r) for r in typical] + [("High target color", r) for r in high_chroma] + [("Largest error", r) for r in worst]


def save_gallery(model, val_loader, device, examples, path):
    dataset = val_loader.dataset
    pos_by_index = {int(raw): pos for pos,raw in enumerate(dataset.indices)}
    count = len(examples)
    fig, axes = plt.subplots(count, 3, figsize=(10.5, 2.75*count), squeeze=False)
    model.eval()
    with torch.inference_mode():
        for i, (group, record) in enumerate(examples):
            sample = dataset[pos_by_index[record["image_index"]]]
            pred = model(sample["input"].unsqueeze(0).to(device))[0].cpu().clamp(0,1)
            gray = sample["gray"][0].cpu().numpy()
            target = sample["target"].permute(1,2,0).cpu().numpy()
            axes[i,0].imshow(gray,cmap="gray",vmin=0,vmax=1)
            axes[i,1].imshow(pred.permute(1,2,0).numpy())
            axes[i,2].imshow(target)
            for ax in axes[i]: ax.axis('off')
            axes[i,0].set_ylabel(f"{group} | class {record['class_id']}\nImage {record['image_index']}",fontsize=8)
            axes[i,1].set_xlabel(f"MAE {record['model_mae']:.4f} | PSNR {record['model_psnr_db']:.1f} dB",fontsize=8)
            if i == 0:
                for ax,title in zip(axes[i], ['Grayscale input', 'Model prediction', 'Original RGB']):
                    ax.set_title(title,fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=115, bbox_inches='tight')
    plt.close(fig)


def save_metric_plots(rows, path):
    model_mae = np.array([r['model_mae'] for r in rows])
    gray_mae = np.array([r['gray_mae'] for r in rows])
    target_color = np.array([r['target_channel_range'] for r in rows])
    pred_color = np.array([r['pred_channel_range'] for r in rows])
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    axes[0].scatter(gray_mae, model_mae,alpha=.35,s=13)
    hi=max(float(gray_mae.max()),float(model_mae.max()))
    axes[0].plot([0,hi],[0,hi],'k--',lw=1,label='Equal MAE')
    axes[0].set(xlabel='Grayscale baseline MAE',ylabel='Colorization model MAE',title='Image-level MAE (below line = improved)')
    axes[0].legend()
    axes[1].scatter(target_color,pred_color,alpha=.35,s=13)
    hi=max(float(target_color.max()),float(pred_color.max()))
    axes[1].plot([0,hi],[0,hi],'k--',lw=1,label='Equal channel range')
    axes[1].set(xlabel='Target RGB channel range',ylabel='Predicted RGB channel range',title='Color strength (not perceptual accuracy)')
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(path,dpi=160)
    plt.close(fig)


def run_validation_audit(*, encoder_checkpoint, model_checkpoint, split_file,
                         output_dir, device=None, batch_size=8, num_workers=0,
                         gallery_per_group=4, seed=42):
    """Evaluate *full* saved validation split without touching training/test data."""
    device=torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    model_checkpoint=Path(model_checkpoint)
    if not model_checkpoint.is_file(): raise FileNotFoundError(model_checkpoint)
    checkpoint=torch.load(model_checkpoint,map_location='cpu',weights_only=True)
    model, encoder_meta=build_colorization_model(
        encoder_checkpoint, device=device,
        frozen=checkpoint['frozen'],
        decoder_width=checkpoint['decoder_width'])
    model.load_state_dict(checkpoint['model_state'],strict=True)
    if int(checkpoint['size']) != int(encoder_meta.get('image_size', checkpoint['size'])):
        raise ValueError('Checkpoint image size does not match encoder metadata')
    mean=tuple(checkpoint['normalization']['mean'])
    std=tuple(checkpoint['normalization']['std'])
    _, val_loader=load_colorization_loaders(
        split_file,size=int(checkpoint['size']),batch_size=batch_size,
        num_workers=num_workers,mean=mean,std=std,subset=None)
    output_dir=Path(output_dir)
    output_dir.mkdir(parents=True,exist_ok=True)
    rows=evaluate_validation(model,val_loader,device)
    chosen=choose_examples(rows,per_group=gallery_per_group,seed=seed)
    summary={
        'split':'official CUB_train held-out validation only',
        'n_validation_images':len(rows),
        'checkpoint':str(model_checkpoint),
        'checkpoint_epoch':int(checkpoint['epoch']),
        'encoder_source':encoder_meta.get('source_run','unknown'),
        'model':_summary(rows,'model'),
        'grayscale_baseline':_summary(rows,'gray'),
        'images_model_beats_grayscale_mae':int(sum(r['model_mae']<r['gray_mae'] for r in rows)),
        'mean_prediction_channel_range':float(np.mean([r['pred_channel_range'] for r in rows])),
        'mean_target_channel_range':float(np.mean([r['target_channel_range'] for r in rows])),
        'note':'Full validation only; model selected by earlier validation runs, metrics are descriptive. Channel range is not a perceptual metric.'
    }
    _save_csv(output_dir/'validation_per_image.csv',rows)
    (output_dir/'validation_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    save_gallery(model,val_loader,device,chosen,output_dir/'diverse_validation_gallery.png')
    save_metric_plots(rows,output_dir/'error_and_color_analysis.png')
    (output_dir/'gallery_selection.json').write_text(json.dumps([
        {'group':group,**rec} for group,rec in chosen],indent=2),encoding='utf8')
    return summary
