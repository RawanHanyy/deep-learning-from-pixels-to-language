"""V4 Lab ab regression, frozen Phase-1 ResNet18 for a controlled change of target representation."""
from __future__ import annotations
import csv
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from src.data.colorization import load_colorization_loaders
from src.models.colorization_lab import build_lab_model, rgb_to_lab
from src.training.colorization import seed_everything

def lab_loss(pred_ab,target_rgb,gray,model,chroma_weight=1.0,rgb_weight=0.2):
    """Target ab from RGB, but luminance ALWAYS comes from gray input."""
    target_ab=rgb_to_lab(target_rgb)[:,1:3]/128.0
    chroma=F.l1_loss(pred_ab,target_ab)
    rgb_pred=model.rgb_from_ab(pred_ab,gray)
    rgb=F.l1_loss(rgb_pred,target_rgb)
    return chroma_weight*chroma+rgb_weight*rgb,chroma,rgb,rgb_pred

def run_colorization_v4(encoder_checkpoint,
    split_file='outputs/splits/split_seed42_val0.15.json',
    output_dir='outputs/colorization/transfer18_lab_v4_smoke',
    epochs=1,batch_size=4,lr=1e-3,size=224,subset=32,num_workers=0,
    decoder_width=128,seed=42,device=None,chroma_weight=1.0,rgb_weight=0.2):
    if epochs<1 or batch_size<1 or (subset is not None and subset<1):raise ValueError('Positive epochs, batch_size, subset required')
    if chroma_weight<=0 or rgb_weight<0:raise ValueError('Invalid loss weights')
    seed_everything(seed)
    device=torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    model,meta=build_lab_model(encoder_checkpoint,device=device,frozen=True,decoder_width=decoder_width)
    mean,std=meta.get('mean'),meta.get('std')
    if mean is None or std is None:raise ValueError('Encoder normalization metadata missing')
    if meta.get('image_size') and int(meta['image_size'])!=size:raise ValueError('Image size mismatch with encoder')
    train_loader,val_loader=load_colorization_loaders(split_file,size=size,batch_size=batch_size,num_workers=num_workers,mean=mean,std=std,subset=subset)
    optimizer=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=lr,weight_decay=1e-4)
    output=Path(output_dir)
    output.mkdir(parents=True,exist_ok=True)
    best=float('inf');history=[]
    print(f'V4 Lab: {len(train_loader.dataset)} training / {len(val_loader.dataset)} validation; frozen encoder')
    for epoch in range(1,epochs+1):
        row={'epoch':epoch}
        for split,loader in (('train',train_loader),('val',val_loader)):
            model.train(split=='train')
            totals=dict(loss=0.0,chroma_mae=0.0,mae=0.0,mse=0.0)
            n=0
            for batch in loader:
                x,gray,y=(batch[k].to(device) for k in ('input','gray','target'))
                with torch.set_grad_enabled(split=='train'):
                    ab=model(x)
                    loss,chroma,rgb_mae,pred=lab_loss(ab,y,gray,model,chroma_weight,rgb_weight)
                    mse=F.mse_loss(pred,y)
                    if split=='train':
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad),5.0)
                        optimizer.step()
                b=y.shape[0];n+=b
                for k,v in [('loss',loss),('chroma_mae',chroma),('mae',rgb_mae),('mse',mse)]:totals[k]+=float(v.detach())*b
            if not n:raise RuntimeError(f'Empty {split} split')
            for k,v in totals.items():row[f'{split}_{k}']=v/n
            row[f'{split}_psnr']=-10*np.log10(max(row[f'{split}_mse'],1e-12))
        print(row)
        history.append(row)
        # select on same validation RGB MAE used by V1-3
        if row['val_mae']<best:
            best=row['val_mae']
            torch.save({'experiment':'v4_lab_ab','model_state':model.state_dict(),
                        'encoder_checkpoint':str(encoder_checkpoint),'frozen':True,
                        'decoder_width':decoder_width,'size':size,'epoch':epoch,
                        'best_val_mae':best,'normalization':{'mean':tuple(mean),'std':tuple(std)},
                        'chroma_weight':chroma_weight,'rgb_weight':rgb_weight},output/'best.pt')
        with (output/'history.csv').open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(row.keys()));writer.writeheader();writer.writerows(history)
    print('V4 best validation RGB MAE:',best,'checkpoint:',output/'best.pt')
    return model,history
