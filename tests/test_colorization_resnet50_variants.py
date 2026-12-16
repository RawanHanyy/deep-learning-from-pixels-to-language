"""Offline checks for corrected V2–V4 and the full-validation gate."""
import json

import pytest
import torch
import torch.nn.functional as F

from src.evaluation.colorization_resnet50_comparison import (
    FIXED_IDS, VERSIONS, compare_full, full_inputs, paired_vs_v1,
)
from src.models.colorization import ColorizationUNet
from src.models.colorization_lab import LabColorizationUNet, gray_to_l, lab_to_rgb, rgb_to_lab
from src.training import colorization_resnet50 as exp
from src.training.colorization_v2 import centered_channel_l1
from src.training.colorization_v3 import make_optimizer

pre = exp.pre


class Encoder(torch.nn.Module):
    stage_channels = (4, 4, 4, 4, 4)

    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 4, 3, padding=1)
        self.bn = torch.nn.BatchNorm2d(4)

    def forward_stages(self, x):
        x = self.bn(self.conv(x))
        return [F.avg_pool2d(x, 2**k) for k in range(1, 6)]


def tiny(version):
    cls = LabColorizationUNet if version == "v4" else ColorizationUNet
    return cls(Encoder(), frozen=version != "v3", decoder_width=16)


def test_centered_loss_matches_historical_expression():
    x, y = torch.rand(2, 3, 8, 8), torch.rand(2, 3, 8, 8)
    original = F.l1_loss(x - x.mean(dim=1, keepdim=True), y - y.mean(dim=1, keepdim=True))
    assert torch.equal(centered_channel_l1(x, y), original)
    _, parts = exp.objective(None, x, y, None, exp.config_for("v2"))
    assert torch.equal(parts["loss"], F.l1_loss(x, y) + 0.2*F.mse_loss(x, y) + 0.3*original)
    torch.testing.assert_close(centered_channel_l1(x+0.2, y), original)


def test_v3_optimizer_and_loss():
    model = tiny("v3")
    cfg = exp.config_for("v3")
    opt = make_optimizer(model)
    exp.check_groups(model, opt, cfg)
    x, y = torch.rand(2, 3, 8, 8), torch.rand(2, 3, 8, 8)
    _, terms = exp.objective(model, x, y, None, cfg)
    assert torch.equal(terms["loss"], F.l1_loss(x, y) + 0.2*F.mse_loss(x, y))
    opt.param_groups[0]["params"].append(opt.param_groups[1]["params"][0])
    with pytest.raises(ValueError, match="optimizer"):
        exp.check_groups(model, opt, cfg)


def test_v4_terms_both_reach_decoder_and_gray_supplies_lightness():
    torch.manual_seed(42)
    model = tiny("v4").eval()
    gray = torch.rand(2, 1, 32, 32) * 0.5 + 0.25
    x = (gray - torch.tensor(pre.MEAN)[None, :, None, None]) / torch.tensor(pre.STD)[None, :, None, None]
    target = torch.rand_like(x)
    ab = model(x)
    assert ab.shape == (2, 2, 32, 32) and -1 <= ab.min() <= ab.max() <= 1
    rgb, terms = exp.objective(model, ab, target, gray, exp.config_for("v4"))
    direct = lab_to_rgb(torch.cat([gray_to_l(gray), ab*128], 1))
    torch.testing.assert_close(rgb, direct)
    torch.testing.assert_close(exp.as_rgb(model, "v4")(x), direct, atol=2e-6, rtol=0)
    expected = F.l1_loss(ab, rgb_to_lab(target)[:, 1:]/128) + 0.2*F.l1_loss(direct, target)
    torch.testing.assert_close(terms["loss"], expected)
    for key in ("chroma_mae", "mae"):
        grad, = torch.autograd.grad(terms[key], model.head[2].weight, retain_graph=True)
        assert grad.isfinite().all() and grad.norm() > 0


@pytest.mark.parametrize("version", ["v2", "v3", "v4"])
def test_update_and_strict_roundtrip(version, tmp_path, monkeypatch):
    torch.manual_seed(42)
    cfg = exp.config_for(version)
    model = tiny(version).train()
    initial = {k: v.clone() for k, v in model.encoder.state_dict().items()}
    assert model.encoder.bn.training == (version == "v3")
    opt = make_optimizer(model) if version == "v3" else torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad])
    old = model.head[2].weight.detach().clone()
    x = torch.rand(2, 3, 32, 32)
    y, terms = exp.objective(model, model(x), torch.rand_like(x), x[:, :1], cfg)
    assert y.shape == x.shape and 0 <= y.min() <= y.max() <= 1
    terms["loss"].backward()
    opt.step()
    assert not torch.equal(old, model.head[2].weight)
    exp.check_encoder(model, initial, cfg["frozen"])
    model.eval()
    origin = dict(config=cfg, run_id=tmp_path.name, encoder="resnet50", source_run=pre.SOURCE,
                  encoder_sha256=pre.ENCODER_SHA, classifier_sha256=pre.CLASSIFIER_SHA,
                  dataset_fingerprint=pre.FINGERPRINT, ordered_indices_sha256=pre.INDEX_SHA,
                  train_count=32, val_count=8)
    path = tmp_path / "best.pt"
    exp._save_best(path, model, origin, dict(epoch=1, val_mae=0.1))
    manifest = dict(provenance=origin, best_sha256=pre.sha256(path), best_epoch=1, status="complete")
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(pre, "verify_export", lambda: {"state_dict": initial})
    monkeypatch.setattr(exp, "build_initial", lambda *a: tiny(version))
    restored, _ = exp.load_run(tmp_path, version, "smoke")
    pre.check_state(restored.state_dict(), model.state_dict())
    torch.testing.assert_close(restored(x), model(x))
    with pytest.raises(ValueError, match="provenance"):
        exp.load_run(tmp_path, version, "full")
    path.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="SHA-256"):
        exp.load_run(tmp_path, version, "smoke")


def test_frozen_buffers_and_unmodified_v3_rejected():
    frozen = tiny("v2").train()
    initial = {k: v.clone() for k, v in frozen.encoder.state_dict().items()}
    frozen.encoder.bn.running_mean.add_(1)
    with pytest.raises(ValueError, match="running_mean"):
        exp.check_encoder(frozen, initial, True)
    model = tiny("v3")
    with pytest.raises(ValueError, match="did not change"):
        exp.check_encoder(model, model.encoder.state_dict(), False)


@pytest.mark.parametrize("version", ["v2", "v3", "v4"])
def test_preflight_guards(version, tmp_path, monkeypatch):
    monkeypatch.setattr(pre, "OUTPUT", tmp_path)
    (tmp_path / version / "smoke" / "busy").mkdir(parents=True)
    with pytest.raises(FileExistsError):
        exp.run(version, run_id="busy")
    with pytest.raises(ValueError, match="disabled"):
        exp.run(version, "full")
    cfg = exp.config_for(version)
    cfg["encoder_checkpoint"] = "v1/best.pt"
    with pytest.raises(ValueError, match="Recipe"):
        exp.prepare(cfg)
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(dict(seed=42, val_fraction=0.15, train_indices=[-1], val_indices=[-1])))
    monkeypatch.setattr(pre, "SPLIT", bad)
    with pytest.raises(ValueError, match="indices"):
        exp.verified_loaders(cfg)


def test_comparison_requires_complete_full_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(pre, "OUTPUT", tmp_path)
    with pytest.raises(ValueError, match="four"):
        compare_full({})
    with pytest.raises(ValueError, match="Smoke"):
        compare_full({v: tmp_path / v / "smoke" / "id" for v in VERSIONS})
    with pytest.raises(ValueError, match="Incomplete"):
        full_inputs({v: tmp_path / v / "full" / "id" for v in VERSIONS})


def test_gallery_ids_and_paired_order():
    val = pre.verify_split(pre.ROOT / pre.SPLIT)[1]
    assert len(set(FIXED_IDS)) == 16 and set(FIXED_IDS) <= set(val)
    rows = {v: [dict(image_index=i, gray_mae=0.1, gray_mse=0.01,
                     target_channel_range=0.2, model_mae=0.1) for i in val] for v in VERSIONS}
    assert all(r["low"] == r["high"] == 0 for r in paired_vs_v1(rows))
    rows["v3"].reverse()
    with pytest.raises(ValueError, match="800"):
        paired_vs_v1(rows)


@pytest.mark.parametrize("version", ["v2", "v3", "v4"])
def test_legacy_state_without_provenance(version, tmp_path):
    model = tiny(version).eval()
    path = tmp_path / "best.pt"
    torch.save({"model_state": model.state_dict(), "frozen": version != "v3",
                "decoder_width": 16, "size": 32,
                "normalization": {"mean": pre.MEAN, "std": pre.STD}}, path)
    legacy = torch.load(path, map_location="cpu", weights_only=True)
    other = tiny(version).eval()
    other.load_state_dict(legacy["model_state"], strict=True)
    x = torch.rand(1, 3, 32, 32)
    torch.testing.assert_close(other(x), model(x))
