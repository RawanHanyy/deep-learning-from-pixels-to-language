"""V4 tests do not download datasets or require a GPU."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.models.colorization_lab import (
    rgb_to_lab,lab_to_rgb,gray_to_l,LabColorizationUNet,
)
from src.training.colorization_v4 import lab_loss
from src.evaluation.colorization_v4_audit import RGBAdapter

class DummyEncoder(nn.Module):
    stage_channels=(4,8,12,16,20)
    def __init__(self):
        super().__init__()
        self.stages=nn.ModuleList([nn.Conv2d(3,4,3,padding=1),nn.Conv2d(4,8,3,padding=1),nn.Conv2d(8,12,3,padding=1),nn.Conv2d(12,16,3,padding=1),nn.Conv2d(16,20,3,padding=1)])
    def forward_stages(self,x):
        features=[]
        for conv in self.stages:
            x=F.avg_pool2d(F.relu(conv(x)),2)
            features.append(x)
        return features

def test_rgb_lab_roundtrip():
    torch.manual_seed(11)
    x=torch.rand(2,3,8,8)
    y=lab_to_rgb(rgb_to_lab(x))
    assert (x-y).abs().max().item()<2e-4

def test_neutral_gray_has_zero_chroma_and_reconstructs():
    gray=torch.linspace(0,1,23).view(1,1,1,23)
    lab=rgb_to_lab(gray.expand(-1,3,-1,-1))
    assert lab[:,1:].abs().max().item()<1e-3
    rgb=lab_to_rgb(torch.cat([gray_to_l(gray),torch.zeros(1,2,1,23)],dim=1))
    assert (rgb[:,0:1]-gray).abs().max().item()<2e-4

def test_gray_to_l_ignores_color_target():
    gray=torch.full((1,1,4,4),0.5)
    a=gray_to_l(gray)
    colorful_target=torch.rand(1,3,4,4)
    assert torch.equal(a,gray_to_l(gray))
    assert not torch.allclose(a,rgb_to_lab(colorful_target)[:,0:1])

def test_shapes_frozen_encoder_and_rgb_ranges():
    torch.manual_seed(1)
    model=LabColorizationUNet(DummyEncoder(),frozen=True,decoder_width=32)
    model.train()
    assert not model.encoder.training
    x=torch.rand(2,3,32,32)
    ab=model(x)
    assert ab.shape==(2,2,32,32)
    assert ab.min()>=-1 and ab.max()<=1
    rgb=model.rgb_from_ab(ab,torch.rand(2,1,32,32))
    assert rgb.shape==(2,3,32,32) and rgb.min()>=0 and rgb.max()<=1
    assert not any(p.requires_grad for p in model.encoder.parameters())

def test_loss_and_decoder_gradients():
    model=LabColorizationUNet(DummyEncoder(),frozen=True,decoder_width=32)
    inp=torch.rand(2,3,32,32)
    gray=torch.rand(2,1,32,32)
    target=torch.rand(2,3,32,32)
    ab=model(inp)
    loss,chroma,mae,rgb=lab_loss(ab,target,gray,model)
    assert torch.isfinite(loss) and loss.item()>0
    loss.backward()
    assert model.head[2].weight.grad is not None
    assert torch.isfinite(model.head[2].weight.grad).all()
    assert all(p.grad is None for p in model.encoder.parameters())

def test_optimizer_changes_decoder_only():
    model=LabColorizationUNet(DummyEncoder(),frozen=True,decoder_width=32)
    optimizer=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=1e-3)
    before=model.head[2].weight.detach().clone()
    enc_before=model.encoder.stages[0].weight.detach().clone()
    ab=model(torch.rand(2,3,32,32))
    loss=F.l1_loss(ab,torch.rand_like(ab)*0.5)
    optimizer.zero_grad();loss.backward();optimizer.step()
    assert not torch.equal(before,model.head[2].weight)
    assert torch.equal(enc_before,model.encoder.stages[0].weight)

def test_rgb_adapter_restores_grayscale():
    class DummyLab(nn.Module):
        def forward(self,x):return x.new_zeros(x.shape[0],2,x.shape[2],x.shape[3])
        def rgb_from_ab(self,ab,gray):return gray.expand(-1,3,-1,-1)
    mean=(.485,.456,.406);std=(.229,.224,.225)
    gray=torch.rand(1,1,8,8)
    x=(gray.expand(-1,3,-1,-1)-torch.tensor(mean).view(1,3,1,1))/torch.tensor(std).view(1,3,1,1)
    rgb=RGBAdapter(DummyLab(),mean,std)(x)
    assert torch.allclose(rgb[:,0:1],gray,atol=1e-6)
