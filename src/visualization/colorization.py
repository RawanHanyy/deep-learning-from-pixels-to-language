"""Visualize paired grayscale, model result and ground truth."""
import matplotlib.pyplot as plt
import torch

def show_colorization(model, loader, device=None, n=4, save_path=None):
    device=torch.device(device or next(model.parameters()).device)
    batch=next(iter(loader))
    model.eval()
    with torch.no_grad(): prediction=model(batch['input'][:n].to(device)).cpu()
    count=prediction.shape[0]
    fig,axes=plt.subplots(count,3,figsize=(10,3*count),squeeze=False)
    for i in range(count):
        axes[i,0].imshow(batch['gray'][i,0],cmap='gray',vmin=0,vmax=1)
        axes[i,1].imshow(prediction[i].permute(1,2,0).clamp(0,1))
        axes[i,2].imshow(batch['target'][i].permute(1,2,0))
        for j,t in enumerate(['Grayscale','Prediction','Original RGB']):
            axes[i,j].set_title(t);axes[i,j].axis('off')
    fig.tight_layout()
    if save_path: fig.savefig(save_path,dpi=160,bbox_inches='tight')
    return fig
