"""Paired grayscale/RGB dataset for CUB. RGB and luminance remain aligned."""
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import ImageOps
from src.data.image_processing import to_pil_image, resize_with_padding

HF_TRAIN = 'Multimodal-Fatima/CUB_train'
HF_TEST = 'Multimodal-Fatima/CUB_test'

def prepare_colorization_sample(rgb_image, mean, std):
    """
    Prepare one RGB image for the colorization model.

    Returns:
        input: ImageNet-normalized replicated grayscale (3,H,W)
        target: Original RGB image (3,H,W)
        gray: Original grayscale image (1,H,W)
    """
    original = (
        torch.from_numpy(
            np.asarray(rgb_image.convert("RGB"), dtype=np.uint8).copy()
        )
        .permute(2, 0, 1)
        .float() / 255.0
    )

    gray = (
        0.299 * original[0:1]
        + 0.587 * original[1:2]
        + 0.114 * original[2:3]
    ).clamp(0, 1)

    gray_rgb = gray.expand(3, -1, -1)

    mean = torch.as_tensor(mean, dtype=torch.float32).view(3, 1, 1)
    std = torch.as_tensor(std, dtype=torch.float32).view(3, 1, 1)

    if (std <= 0).any():
        raise ValueError("Normalization std must be positive.")

    normalized = (gray_rgb - mean) / std

    return {
        "input": normalized,
        "target": original,
        "gray": gray,
    }
# Rana:To be more efficient, we can use the above function in the dataset class instead of repeating the same code.
class CUBColorizationDataset(Dataset):
    def __init__(self, hf_dataset, indices, size=224, augment=False, mean=None, std=None):
        self.ds, self.indices, self.size, self.augment = hf_dataset, list(indices), size, augment
        self.mean = torch.tensor(mean or (0.485, 0.456, 0.406), dtype=torch.float32).view(3,1,1)
        self.std = torch.tensor(std or (0.229, 0.224, 0.225), dtype=torch.float32).view(3,1,1)
        if (self.std <= 0).any(): raise ValueError('std must be positive')

    def __len__(self): return len(self.indices)

    def __getitem__(self, idx):
        image_index = int(self.indices[idx])
        rgb = resize_with_padding(to_pil_image(self.ds[image_index]['image']).convert('RGB'), self.size)
        # SAME geometric flip for image, input and target: first augment RGB, then derive gray.
        if self.augment and torch.rand(()) < 0.5:
            rgb = ImageOps.mirror(rgb)
        sample = prepare_colorization_sample(rgb, self.mean, self.std)
        sample['index'] = image_index
        return sample


def load_colorization_loaders(split_file, size=224, batch_size=8, num_workers=0, mean=None, std=None, subset=None, include_test=False):
    from datasets import load_dataset
    hf_train = load_dataset(HF_TRAIN, split='train')
    split = json.loads(Path(split_file).read_text(encoding='utf-8'))
    train_idx, val_idx = split['train_indices'], split['val_indices']
    assert len(set(train_idx) & set(val_idx)) == 0, 'Train/validation leakage'
    assert max(train_idx+val_idx) < len(hf_train), 'Invalid split indices'
    if subset: train_idx, val_idx = train_idx[:subset], val_idx[:max(1, subset//4)]
    common = dict(size=size, mean=mean, std=std)
    train = DataLoader(CUBColorizationDataset(hf_train, train_idx, augment=True, **common),batch_size=batch_size,shuffle=True,num_workers=num_workers)
    val = DataLoader(CUBColorizationDataset(hf_train, val_idx, augment=False, **common),batch_size=batch_size,shuffle=False,num_workers=num_workers)
    if not include_test: return train, val
    hf_test = load_dataset(HF_TEST, split='test')
    test = DataLoader(CUBColorizationDataset(hf_test, range(len(hf_test)), augment=False, **common),batch_size=batch_size,shuffle=False,num_workers=num_workers)
    return train, val, test
