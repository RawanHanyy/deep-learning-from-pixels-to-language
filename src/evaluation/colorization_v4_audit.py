"""V4-only complete validation audit: same metrics/gallery logic as earlier audits.
No test-set use, no training. V4 checkpoint cannot be loaded by V1 audit loader.
"""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import torch
from torch import nn
from src.models.colorization_lab import load_lab_checkpoint
from src.data.colorization import load_colorization_loaders
from src.evaluation.colorization_audit import (
    evaluate_validation,choose_examples,save_gallery,save_metric_plots,_summary,_save_csv,
)

class RGBAdapter(nn.Module):
    """Expose V4 as RGB model(x) for the standard comparable evaluation code."""
    def __init__(self,lab_model,mean,std):
        super().__init__()
        self.lab_model=lab_model
        self.register_buffer('mean',torch.tensor(mean,dtype=torch.float32).view(1,3,1,1))
        self.register_buffer('std',torch.tensor(std,dtype=torch.float32).view(1,3,1,1))
    def forward(self,x):
        # Original V1 dataset normalizes replicated grayscale with 3 different
        # channel means/stds. Reverse to recover gray input (NOT RGB target).
        gray=((x*self.std+self.mean).mean(dim=1,keepdim=True)).clamp(0,1)
        return self.lab_model.rgb_from_ab(self.lab_model(x),gray)

def run_v4_validation_audit(*,encoder_checkpoint,model_checkpoint,
                            split_file='outputs/splits/split_seed42_val0.15.json',
                            output_dir='outputs/colorization/transfer18_lab_v4_full/audit_v4',
                            device=None,batch_size=8,num_workers=0):
    device=torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    lab_model,ckpt=load_lab_checkpoint(encoder_checkpoint,model_checkpoint,device=device)
    mean,std=ckpt['normalization']['mean'],ckpt['normalization']['std']
    _,loader=load_colorization_loaders(split_file,size=ckpt['size'],batch_size=batch_size,
                                        num_workers=num_workers,mean=mean,std=std,subset=None)
    model=RGBAdapter(lab_model,mean,std).to(device).eval()
    rows=evaluate_validation(model,loader,device)
    selected=choose_examples(rows,per_group=4,seed=42)
    output_dir=Path(output_dir);output_dir.mkdir(parents=True,exist_ok=True)
    summary={
        'experiment':'v4_lab_ab',
        'split':'held-out CUB_train validation only (no official test use)',
        'n_validation_images':len(rows),
        'checkpoint':str(model_checkpoint),'checkpoint_epoch':int(ckpt['epoch']),
        'model':_summary(rows,'model'),'grayscale_baseline':_summary(rows,'gray'),
        'images_model_beats_grayscale_mae':sum(r['model_mae']<r['gray_mae'] for r in rows),
        'mean_prediction_channel_range':float(np.mean([r['pred_channel_range'] for r in rows])),
        'mean_target_channel_range':float(np.mean([r['target_channel_range'] for r in rows])),
        'note':'Same validation methodology as V1-V3. RGB channel range is not perceptual saturation.',
    }
    _save_csv(output_dir/'validation_per_image.csv',rows)
    (output_dir/'validation_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    save_gallery(model,loader,device,selected,output_dir/'diverse_validation_gallery.png')
    save_metric_plots(rows,output_dir/'error_and_color_analysis.png')
    (output_dir/'gallery_selection.json').write_text(json.dumps([{'group':g,**r} for g,r in selected],indent=2),encoding='utf-8')
    return summary
