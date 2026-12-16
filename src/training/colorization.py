"""Train/validate colorization using paired RGB images, never the test set."""
from pathlib import Path
import csv, random, time
import numpy as np
import torch
import torch.nn.functional as F
from src.data.colorization import load_colorization_loaders
from src.models.colorization import build_colorization_model


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def run_colorization(encoder_checkpoint, split_file='outputs/splits/split_seed42_val0.15.json', output_dir='outputs/colorization', epochs=15, batch_size=8, lr=1e-3, size=224, subset=None, num_workers=0, frozen=True, decoder_width=128, seed=42, device=None):
    seed_everything(seed)
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    model,meta = build_colorization_model(encoder_checkpoint,device=device,frozen=frozen,decoder_width=decoder_width)
    # These must match normalization recorded by the Phase-1 encoder checkpoint.
    print('Encoder checkpoint meta:',meta)
    mean,std=meta.get('mean'),meta.get('std')
    if not mean or not std: raise ValueError('Encoder checkpoint must record normalization mean and std. Inspect checkpoint metadata before training.')
    if meta.get('image_size') and int(meta['image_size'])!=size:
        raise ValueError(f"Image size mismatch: checkpoint {meta['image_size']}, requested {size}")
    train,val=load_colorization_loaders(split_file,size,batch_size,num_workers,mean,std,subset=subset)
    output=Path(output_dir);output.mkdir(parents=True,exist_ok=True)
    return fit_v1(model, train, val, device, output, encoder_checkpoint, meta,
                  frozen, decoder_width, size, epochs, lr)


def v1_loss(pred, target):
    l1 = F.l1_loss(pred, target)
    mse = F.mse_loss(pred, target)
    return l1 + 0.2 * mse, l1, mse


def fit_v1(model, train, val, device, output, encoder_checkpoint, meta,
           frozen, decoder_width, size, epochs, lr, *, weight_decay=1e-4,
           provenance=None, on_epoch=None):
    """Shared V1 loop. The caller prepares the data, model and output directory."""
    mean, std = meta['mean'], meta['std']
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(params,lr=lr,weight_decay=weight_decay)
    history=[];best=float('inf')
    for epoch in range(1,epochs+1):
        row={'epoch':epoch}
        timings = {}
        for split,loader in [('train',train),('val',val)]:
            model.train(split=='train')
            start = time.perf_counter()
            sum_l1=0.;sum_mse=0.;n=0
            for batch in loader:
                x,y=batch['input'].to(device),batch['target'].to(device)
                with torch.set_grad_enabled(split=='train'):
                    pred=model(x)
                    loss, l1, mse = v1_loss(pred, y)
                    if provenance and not torch.isfinite(loss):
                        raise FloatingPointError(f'Non-finite {split} loss')
                    if split=='train':
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        if provenance and not torch.stack([p.grad.norm() for p in params]).isfinite().all():
                            raise FloatingPointError('Non-finite decoder gradient')
                        optimizer.step()
                b=y.size(0);n+=b;sum_l1+=l1.item()*b;sum_mse+=mse.item()*b
                if on_epoch and split == 'train' and n == b:
                    timings["first_train_batch"] = time.perf_counter() - start
            timings[split] = time.perf_counter() - start
            row[f'{split}_mae']=sum_l1/n;row[f'{split}_mse']=sum_mse/n
            row[f'{split}_psnr']=-10*np.log10(max(row[f'{split}_mse'],1e-12))
        if on_epoch:
            on_epoch(row, timings)
        history.append(row);print(row)
        if row['val_mae']<best:
            best=row['val_mae']
            torch.save({'model_state':model.state_dict(), 'encoder_checkpoint':str(encoder_checkpoint),
                        'frozen':frozen,'decoder_width':decoder_width,'size':size,
                        'normalization':{'mean':mean,'std':std},'epoch':epoch,
                        'best_val_mae':best,
                        **({'provenance': provenance, 'experiment': 'v1_rgb_frozen'}
                           if provenance else {})},output/'best.pt')
        with (output/'history.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=history[0].keys());writer.writeheader();writer.writerows(history)
    return model,history
