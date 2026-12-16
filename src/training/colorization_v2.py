"""Controlled V2 colorization experiment: V1 architecture, additional chroma loss.

V1's source remains untouched. Validation checkpoint selection remains RGB MAE.
Color differences are defined as RGB channels minus their per-pixel channel mean.
This is not Lab color space, and does not directly guarantee better saturation.
"""
from pathlib import Path
import csv, json, random
import numpy as np
import torch
import torch.nn.functional as F
from src.data.colorization import load_colorization_loaders
from src.models.colorization import build_colorization_model


def centered_channel_l1(pred, y):
    """Compare RGB residuals after subtracting each pixel's channel mean."""
    pred_chroma = pred - pred.mean(dim=1, keepdim=True)
    target_chroma = y - y.mean(dim=1, keepdim=True)
    return F.l1_loss(pred_chroma, target_chroma)


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def run_colorization_v2(encoder_checkpoint, split_file='outputs/splits/split_seed42_val0.15.json', output_dir='outputs/colorization', epochs=15, batch_size=8, lr=1e-3, size=224, subset=None, num_workers=0, frozen=True, decoder_width=128, seed=42, device=None, chroma_weight=0.3):
    if chroma_weight < 0:
        raise ValueError("chroma_weight must be nonnegative")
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
    optimizer=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=lr,weight_decay=1e-4)
    history=[];best=float('inf')
    for epoch in range(1,epochs+1):
        row={'epoch':epoch}
        for split,loader in [('train',train),('val',val)]:
            model.train(split=='train')
            sum_l1=0.;sum_mse=0.;sum_chroma=0.;n=0
            for batch in loader:
                x,y=batch['input'].to(device),batch['target'].to(device)
                with torch.set_grad_enabled(split=='train'):
                    pred=model(x)
                    l1=F.l1_loss(pred,y); mse=F.mse_loss(pred,y)
                    # Centering each pixel's RGB channels removes achromatic intensity.
                    # Chromatic difference focuses on channel relationships, not luminance.
                    chroma = centered_channel_l1(pred, y)
                    loss = l1 + 0.2*mse + chroma_weight*chroma
                    if split=='train':
                        optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
                b=y.size(0);n+=b;sum_l1+=l1.item()*b;sum_mse+=mse.item()*b;sum_chroma+=chroma.item()*b
            row[f'{split}_mae']=sum_l1/n;row[f'{split}_mse']=sum_mse/n
            row[f'{split}_chroma_mae']=sum_chroma/n
            row[f'{split}_psnr']=-10*np.log10(max(row[f'{split}_mse'],1e-12))
        history.append(row);print(row)
        if row['val_mae']<best:
            best=row['val_mae']
            torch.save({'model_state':model.state_dict(), 'encoder_checkpoint':str(encoder_checkpoint),
                        'frozen':frozen,'decoder_width':decoder_width,'size':size,
                        'normalization':{'mean':mean,'std':std},'epoch':epoch,
                        'best_val_mae':best, 'loss_name':'rgb_l1_plus_0.2_mse_plus_chroma_l1', 'chroma_weight':chroma_weight},output/'best.pt')
        with (output/'history.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=history[0].keys());writer.writeheader();writer.writerows(history)
    return model,history
