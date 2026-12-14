"""V4 CIELAB ab colorization with Phase-1 ResNet encoder (no changes to V1-V3)."""
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F
from src.models import load_encoder
from src.models.colorization import DecodeBlock

# D65 white point. RGB values use sRGB [0,1]. Lab: L [0,100], a/b roughly [-128,127].
_D65 = (0.95047, 1.0, 1.08883)
_EPS = (6/29)**3
_KAPPA = (29/6)**2 / 3  # 7.787...

def _to_linear(x):
    return torch.where(x > 0.04045, ((x + 0.055)/1.055).clamp(min=0).pow(2.4), x/12.92)

def _to_srgb(x):
    return torch.where(x > 0.0031308, 1.055*x.clamp(min=0).pow(1/2.4)-0.055, 12.92*x)

def rgb_to_lab(rgb):
    """Differentiable sRGB -> Lab. BCHW only. Assumes RGB in [0,1]."""
    if rgb.ndim != 4 or rgb.shape[1] != 3:
        raise ValueError('Expected BCHW RGB with three channels')
    r,g,b = _to_linear(rgb).unbind(1)
    x = (0.4124564*r + 0.3575761*g + 0.1804375*b)/_D65[0]
    y = (0.2126729*r + 0.7151522*g + 0.0721750*b)/_D65[1]
    z = (0.0193339*r + 0.1191920*g + 0.9503041*b)/_D65[2]
    f=lambda t:torch.where(t > _EPS,t.clamp(min=0).pow(1/3),_KAPPA*t+4/29)
    fx,fy,fz=f(x),f(y),f(z)
    return torch.stack((116*fy-16,500*(fx-fy),200*(fy-fz)),dim=1)

def lab_to_rgb(lab, clamp=True):
    """Differentiable Lab -> sRGB; clamp=True for visible images/MAE metrics."""
    if lab.ndim != 4 or lab.shape[1] != 3:
        raise ValueError('Expected BCHW Lab with three channels')
    l,a,b=lab.unbind(1)
    fy=(l+16)/116
    fx=fy+a/500
    fz=fy-b/200
    inv=lambda t:torch.where(t>6/29,t**3,(t-4/29)/_KAPPA)
    x=inv(fx)*_D65[0]
    y=inv(fy)*_D65[1]
    z=inv(fz)*_D65[2]
    r= 3.2404542*x-1.5371385*y-0.4985314*z
    g=-0.9692660*x+1.8760108*y+0.0415560*z
    bb=0.0556434*x-0.2040259*y+1.0572252*z
    result=_to_srgb(torch.stack((r,g,bb),dim=1))
    return result.clamp(0,1) if clamp else result

def gray_to_l(gray):
    """Derive the displayed luminance from GRAYSCALE INPUT only; never target RGB."""
    if gray.ndim!=4 or gray.shape[1]!=1: raise ValueError('Expected B1HW gray')
    return rgb_to_lab(gray.expand(-1,3,-1,-1))[:,0:1]

class LabColorizationUNet(nn.Module):
    def __init__(self,encoder,frozen=True,decoder_width=128):
        super().__init__()
        self.encoder,self.frozen=encoder,frozen
        channels=list(encoder.stage_channels)
        if len(channels)!=5: raise ValueError('Expected five encoder feature stages')
        self.blocks=nn.ModuleList()
        cur=channels[-1]
        for skip_ch,out_ch in zip(reversed(channels[:-1]),[decoder_width,decoder_width//2,decoder_width//4,decoder_width//4]):
            self.blocks.append(DecodeBlock(cur,skip_ch,out_ch));cur=out_ch
        # tanh produces normalized a,b in [-1,1], then multiply 128 to Lab units.
        self.head=nn.Sequential(nn.Conv2d(cur,32,3,padding=1),nn.ReLU(inplace=True),nn.Conv2d(32,2,1),nn.Tanh())
        if frozen:
            for p in encoder.parameters():p.requires_grad_(False)
            encoder.eval()
    def train(self,mode=True):
        super().train(mode)
        if self.frozen:self.encoder.eval()
        return self
    def forward(self,x):
        """Input: ImageNet-normalized replicated gray BCHW. Output: normalized ab B2HW."""
        if self.frozen:
            with torch.no_grad(): feats=self.encoder.forward_stages(x)
        else: feats=self.encoder.forward_stages(x)
        h=feats[-1]
        for block,skip in zip(self.blocks,reversed(feats[:-1])):h=block(h,skip)
        h=F.interpolate(h,size=x.shape[-2:],mode='bilinear',align_corners=False)
        return self.head(h)
    def rgb_from_ab(self,pred_ab,gray):
        # gray comes from input, not RGB target: no target brightness leakage.
        l=gray_to_l(gray)
        return lab_to_rgb(torch.cat([l,pred_ab*128.0],dim=1),clamp=True)

def build_lab_model(encoder_checkpoint,device='cpu',frozen=True,decoder_width=128):
    encoder,meta=load_encoder(encoder_checkpoint,map_location='cpu',freeze=frozen)
    return LabColorizationUNet(encoder,frozen=frozen,decoder_width=decoder_width).to(device),meta

def load_lab_checkpoint(encoder_checkpoint, model_checkpoint, device='cpu'):
    """Return ready-to-eval model, checkpoint; V4 needs its architecture, not V1 RGB."""
    checkpoint=torch.load(model_checkpoint,map_location='cpu',weights_only=True)
    if checkpoint.get('experiment')!='v4_lab_ab':raise ValueError('Not a V4 Lab checkpoint')
    model,meta=build_lab_model(encoder_checkpoint,device=device,frozen=checkpoint['frozen'],decoder_width=checkpoint['decoder_width'])
    model.load_state_dict(checkpoint['model_state'],strict=True)
    model.eval()
    return model,checkpoint
