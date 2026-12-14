import torch
from PIL import Image
from src.data.colorization import CUBColorizationDataset
from src.models.scratch_cnn import ScratchCNNEncoder
from src.models.colorization import ColorizationUNet

def test_pair_and_model():
    data=[{'image':Image.new('RGB',(80,90),(250,0,0))}]
    ds=CUBColorizationDataset(data,[0],size=64,augment=False)
    sample=ds[0]
    assert sample['input'].shape==(3,64,64)
    assert sample['gray'].shape==(1,64,64)
    assert sample['target'].shape==(3,64,64)
    encoder=ScratchCNNEncoder(widths=(8,16,24,32,48),blocks=(1,1,1,1,1))
    model=ColorizationUNet(encoder,frozen=True,decoder_width=32)
    y=model(sample['input'][None]);assert y.shape==(1,3,64,64)
    assert y.min()>=0 and y.max()<=1
