"""Fast checks on the actual model and V3 optimization setup (no CUB download)."""
import pytest
import torch
import torch.nn.functional as F
from PIL import Image
from src.data.colorization import CUBColorizationDataset
from src.models.scratch_cnn import ScratchCNNEncoder
from src.models.colorization import ColorizationUNet
from src.training.colorization_v3 import make_optimizer, rgb_loss, validate_one_batch
from torch.utils.data import DataLoader


def tiny_model(frozen):
    enc = ScratchCNNEncoder(widths=(8, 12, 16, 20, 24), blocks=(1, 1, 1, 1, 1))
    return ColorizationUNet(enc, frozen=frozen, decoder_width=16)


def test_grayscale_and_rgb_pairs_are_aligned():
    ds = CUBColorizationDataset([{'image': Image.new('RGB', (64, 64), (200, 100, 50))}], [0], size=64, augment=False)
    p = ds[0]
    expected_gray = (0.299*p['target'][0:1] + 0.587*p['target'][1:2] + 0.114*p['target'][2:3])
    assert torch.allclose(p['gray'], expected_gray, atol=1e-6)
    mean = torch.tensor([.485, .456, .406]).view(3,1,1)
    std = torch.tensor([.229, .224, .225]).view(3,1,1)
    assert torch.allclose(p['input'], (p['gray'].expand(3,-1,-1)-mean)/std, atol=1e-6)


def test_v3_uses_distinct_parameter_groups():
    model = tiny_model(frozen=False)
    opt = make_optimizer(model, encoder_lr=1e-5, decoder_lr=1e-3)
    assert len(opt.param_groups) == 2
    assert [g['lr'] for g in opt.param_groups] == [1e-5, 1e-3]
    assert set(id(p) for g in opt.param_groups for p in g['params']) == set(id(p) for p in model.parameters() if p.requires_grad)
    assert len([id(p) for g in opt.param_groups for p in g['params']]) == len(set(id(p) for g in opt.param_groups for p in g['params']))


def test_unfrozen_encoder_gets_gradients_and_updates():
    torch.manual_seed(42)
    model = tiny_model(frozen=False)
    model.train()
    opt = make_optimizer(model, encoder_lr=1e-4, decoder_lr=1e-3)
    x = torch.randn(2,3,64,64)
    target = torch.rand(2,3,64,64)
    p = next(p for p in model.encoder.parameters() if p.requires_grad)
    before = p.detach().clone()
    pred = model(x)
    loss = rgb_loss(pred,target)
    opt.zero_grad()
    loss.backward()
    assert p.grad is not None and p.grad.abs().sum() > 0
    opt.step()
    assert not torch.equal(before,p.detach())


def test_frozen_encoder_stays_frozen():
    model = tiny_model(frozen=True)
    model.train()
    assert not model.encoder.training
    assert not any(p.requires_grad for p in model.encoder.parameters())
    with pytest.raises(ValueError, match='trainable encoder'):
        make_optimizer(model)


def test_v3_loss_is_exactly_v1_loss():
    a = torch.rand(2,3,16,16)
    b = torch.rand(2,3,16,16)
    assert torch.allclose(rgb_loss(a,b), F.l1_loss(a,b)+0.2*F.mse_loss(a,b))


def test_sanity_check_on_real_model_interface():
    ds = CUBColorizationDataset([{'image': Image.new('RGB',(64,64),(20,160,235))}], [0], size=64)
    model = tiny_model(frozen=False)
    result = validate_one_batch(model, DataLoader(ds,batch_size=1), 'cpu')
    assert result['input_shape'] == (1,3,64,64)
    assert 0 <= result['prediction_range'][0] <= result['prediction_range'][1] <= 1


def test_bad_learning_rates_rejected():
    model = tiny_model(frozen=False)
    with pytest.raises(ValueError): make_optimizer(model, encoder_lr=1e-3, decoder_lr=1e-4)


def test_v3_checkpoint_can_load_with_existing_model_architecture(tmp_path):
    """V3 best.pt must remain compatible with the team's checkpoint loader pattern."""
    original = tiny_model(frozen=False)
    path = tmp_path / 'v3_best.pt'
    torch.save({'model_state': original.state_dict(), 'frozen': False,
                'decoder_width': 16, 'size': 64,
                'normalization': {'mean': (.485,.456,.406), 'std': (.229,.224,.225)}}, path)
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    restored = tiny_model(frozen=ckpt['frozen'])
    restored.load_state_dict(ckpt['model_state'], strict=True)
    original.eval(); restored.eval()
    inp = torch.randn(1,3,64,64)
    with torch.no_grad():
        assert torch.allclose(original(inp), restored(inp), atol=1e-7)
