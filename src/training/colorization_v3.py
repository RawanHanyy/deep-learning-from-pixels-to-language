"""V3 controlled experiment: V1 RGB loss, trainable Phase-1 encoder with a smaller LR.

Does not modify V1/V2 or their checkpoints. Best model is selected by validation RGB MAE.
"""
from __future__ import annotations
import csv
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from src.data.colorization import load_colorization_loaders
from src.models.colorization import build_colorization_model
from src.training.colorization import seed_everything


def make_optimizer(model, encoder_lr=1e-5, decoder_lr=1e-3, weight_decay=1e-4):
    if encoder_lr <= 0 or decoder_lr <= 0 or encoder_lr >= decoder_lr:
        raise ValueError('Require 0 < encoder_lr < decoder_lr')
    encoder_params = [p for p in model.encoder.parameters() if p.requires_grad]
    decoder_params = [p for name, p in model.named_parameters()
                      if not name.startswith('encoder.') and p.requires_grad]
    if not encoder_params or not decoder_params:
        raise ValueError('V3 needs trainable encoder AND decoder parameters')
    enc_ids = {id(p) for p in encoder_params}
    dec_ids = {id(p) for p in decoder_params}
    assert not enc_ids.intersection(dec_ids), 'Parameter groups overlap'
    assert enc_ids | dec_ids == {id(p) for p in model.parameters() if p.requires_grad}
    return torch.optim.AdamW([
        {'params': encoder_params, 'lr': encoder_lr, 'group_name': 'encoder'},
        {'params': decoder_params, 'lr': decoder_lr, 'group_name': 'decoder'},
    ], weight_decay=weight_decay)


def rgb_loss(pred, target):
    """Exactly the V1 loss, for a fair comparison."""
    return F.l1_loss(pred, target) + 0.2 * F.mse_loss(pred, target)


def validate_one_batch(model, loader, device):
    """Sanity-check model output range and input/target compatibility."""
    batch = next(iter(loader))
    inp = batch['input'].to(device)
    target = batch['target'].to(device)
    if inp.shape != target.shape or inp.ndim != 4 or inp.shape[1] != 3:
        raise ValueError(f'Expected paired BCHW RGB tensors, got {inp.shape}, {target.shape}')
    model.eval()
    with torch.no_grad():
        pred = model(inp)
    if pred.shape != target.shape or not bool(torch.isfinite(pred).all()):
        raise ValueError('Output shape mismatch or non-finite predictions')
    if pred.min() < 0 or pred.max() > 1:
        raise ValueError('Expected sigmoid RGB output in [0, 1]')
    if target.min() < 0 or target.max() > 1:
        raise ValueError('Expected target RGB in [0, 1]')
    return {'input_shape': tuple(inp.shape), 'prediction_range': (float(pred.min()), float(pred.max()))}


def run_colorization_v3(
    encoder_checkpoint,
    split_file='outputs/splits/split_seed42_val0.15.json',
    output_dir='outputs/colorization/transfer18_unfrozen_v3_smoke',
    epochs=1, batch_size=4, encoder_lr=1e-5, decoder_lr=1e-3,
    size=224, subset=32, num_workers=0, decoder_width=128,
    seed=42, device=None,
):
    """Fresh V3 training from Phase-1 encoder. Returns (model, history).

    For full training pass subset=None, epochs=15, distinct output_dir.
    """
    if epochs < 1 or batch_size < 1 or (subset is not None and subset < 1):
        raise ValueError('epochs/batch_size/subset must be positive')
    seed_everything(seed)
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    model, meta = build_colorization_model(encoder_checkpoint, device=device, frozen=False,
                                           decoder_width=decoder_width)
    mean, std = meta.get('mean'), meta.get('std')
    if mean is None or std is None:
        raise ValueError('Phase 1 encoder checkpoint missing ImageNet normalization metadata')
    if meta.get('image_size') and int(meta['image_size']) != size:
        raise ValueError(f'Image size mismatch: checkpoint={meta["image_size"]}, requested={size}')
    train_loader, val_loader = load_colorization_loaders(
        split_file, size=size, batch_size=batch_size, num_workers=num_workers,
        mean=mean, std=std, subset=subset,
    )
    optimizer = make_optimizer(model, encoder_lr, decoder_lr)
    print('Model: V1 decoder + UNFROZEN Phase-1 encoder')
    print('Optimizer learning rates: encoder', encoder_lr, '| decoder', decoder_lr)
    print('Dataset sizes:', len(train_loader.dataset), 'train,', len(val_loader.dataset), 'validation')
    print('Checking tensor shapes/ranges:', validate_one_batch(model, val_loader, device))
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    history, best = [], float('inf')
    for epoch in range(1, epochs+1):
        row = {'epoch': epoch}
        for split, loader in (('train', train_loader), ('val', val_loader)):
            model.train(split == 'train')
            sum_mae = sum_mse = 0.0
            seen = 0
            for batch in loader:
                inp = batch['input'].to(device)
                target = batch['target'].to(device)
                with torch.set_grad_enabled(split == 'train'):
                    pred = model(inp)
                    mae = F.l1_loss(pred, target)
                    mse = F.mse_loss(pred, target)
                    if split == 'train':
                        optimizer.zero_grad(set_to_none=True)
                        rgb_loss(pred, target).backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                        optimizer.step()
                b = target.shape[0]
                sum_mae += float(mae.detach()) * b
                sum_mse += float(mse.detach()) * b
                seen += b
            if not seen:
                raise RuntimeError(f'Empty {split} data loader')
            row[f'{split}_mae'] = sum_mae / seen
            row[f'{split}_mse'] = sum_mse / seen
            row[f'{split}_psnr'] = -10.0 * np.log10(max(row[f'{split}_mse'], 1e-12))
        history.append(row)
        print(row)
        if row['val_mae'] < best:
            best = row['val_mae']
            torch.save({
                'model_state': model.state_dict(),
                'encoder_checkpoint': str(encoder_checkpoint),
                'frozen': False,
                'decoder_width': decoder_width,
                'size': size,
                'normalization': {'mean': mean, 'std': std},
                'epoch': epoch,
                'best_val_mae': best,
                'experiment': 'v3_unfrozen_encoder',
                'encoder_lr': encoder_lr, 'decoder_lr': decoder_lr,
            }, output / 'best.pt')
        with (output / 'history.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            writer.writeheader()
            writer.writerows(history)
    print('Best validation MAE:', best, '| saved:', output / 'best.pt')
    return model, history
