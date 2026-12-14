"""U-Net style decoder around an existing trained BaseEncoder."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.models import load_encoder

class DecodeBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch + skip_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        )
    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
        return self.net(torch.cat([x, skip], dim=1))

class ColorizationUNet(nn.Module):
    def __init__(self, encoder, frozen=True, decoder_width=128):
        super().__init__()
        self.encoder, self.frozen = encoder, frozen
        channels = list(encoder.stage_channels)
        if len(channels)!=5: raise ValueError('Expected five encoder stage maps')
        # Deepest + four skip maps; two final x2 upsamplings recover 224x224.
        self.blocks = nn.ModuleList()
        cur = channels[-1]
        for skip_ch, out_ch in zip(reversed(channels[:-1]), [decoder_width, decoder_width//2, decoder_width//4, decoder_width//4]):
            self.blocks.append(DecodeBlock(cur, skip_ch, out_ch)); cur=out_ch
        self.head = nn.Sequential(nn.Conv2d(cur,32,3,padding=1), nn.ReLU(inplace=True),nn.Conv2d(32,3,1),nn.Sigmoid())
        if frozen:
            for p in encoder.parameters(): p.requires_grad_(False)
            encoder.eval()

    def train(self, mode=True):
        super().train(mode)
        if self.frozen: self.encoder.eval()  # BN running statistics must remain frozen
        return self

    def forward(self,x):
        if self.frozen:
            with torch.no_grad(): features = self.encoder.forward_stages(x)
        else: features = self.encoder.forward_stages(x)
        h=features[-1]
        for block,skip in zip(self.blocks, reversed(features[:-1])): h=block(h,skip)
        h=F.interpolate(h,size=x.shape[-2:],mode='bilinear',align_corners=False)
        return self.head(h)


def build_colorization_model(encoder_checkpoint, device='cpu', frozen=True, decoder_width=128):
    encoder, meta = load_encoder(encoder_checkpoint, map_location='cpu', freeze=frozen)
    # The original RGB encoder is fed 3 grayscale channels, so no stem reinitialization.
    return ColorizationUNet(encoder,frozen=frozen,decoder_width=decoder_width).to(device), meta
