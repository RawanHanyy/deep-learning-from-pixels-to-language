"""Offline guards. Real CUDA optimizer checks live in scripts/probe_colorization_resnet50_v1.py."""
import json
from types import SimpleNamespace

import pytest
import torch

from src.training import colorization as legacy
from src.training import colorization_preflight as pre
from src.training import colorization_resnet50_v1 as v1


def test_v1_recipe_and_objective():
    smoke, full = v1.resolve_config(), v1.resolve_config("full")
    assert (smoke["epochs"], smoke["subset"], smoke["seed"]) == (1, 32, 42)
    assert (full["epochs"], full["subset"], full["frozen"]) == (15, None, True)
    assert smoke["encoder_checkpoint"] == pre.ENCODER
    y = torch.tensor([0.1, 0.9])
    pred = torch.tensor([0.6, 0.4])
    loss, l1, mse = legacy.v1_loss(pred, y)
    torch.testing.assert_close(loss, torch.tensor(0.55))
    torch.testing.assert_close(loss, l1 + 0.2 * mse)


def test_full_disabled_and_invalid_batch():
    with pytest.raises(ValueError, match="disabled"):
        v1.run_v1("full")
    with pytest.raises(ValueError, match="batch size"):
        v1.resolve_config(batch_size=0)


def test_wrong_encoder_hash_stops_before_deserialization(tmp_path):
    fake = tmp_path / "encoder_best.pt"
    fake.write_bytes(b"other run")
    with pytest.raises(ValueError, match="SHA-256"):
        pre.checked_load(fake, pre.ENCODER_SHA)


@pytest.mark.parametrize("field", ["architecture", "source", "normalization"])
def test_wrong_export_metadata(monkeypatch, field):
    meta = dict(source_run=pre.SOURCE, val_acc=0.77875, image_size=224, mean=pre.MEAN, std=pre.STD)
    export = dict(encoder_name="resnet50", meta=meta, state_dict=dict.fromkeys(range(318)))
    original = dict(model_spec={"encoder_name": "resnet50"}, epoch=19, best_epoch=19,
                    best_acc=0.77875)
    if field == "architecture":
        export["encoder_name"] = "resnet18"
    elif field == "source":
        meta["source_run"] = "different_run"
    else:
        meta["mean"] = (0, 0, 0)
    monkeypatch.setattr(pre, "checked_load", lambda path, digest:
                        export if digest == pre.ENCODER_SHA else original)
    with pytest.raises(ValueError, match="Phase 1"):
        pre.verify_export()


def test_incompatible_state_and_changed_buffer():
    state = {"bn.running_mean": torch.zeros(3)}
    with pytest.raises(ValueError, match="keys"):
        pre.check_state({}, state)
    with pytest.raises(ValueError, match="running_mean"):
        pre.check_state({"bn.running_mean": torch.ones(3)}, state)


@pytest.mark.parametrize("problem", ["negative", "overlap", "duplicate", "bounds", "order"])
def test_split_identity(tmp_path, problem):
    train, val = pre.verify_split(pre.ROOT / pre.SPLIT)
    assert (len(train), len(val)) == (5194, 800)
    if problem == "order":
        train[0], train[1] = train[1], train[0]
    else:
        train[0] = dict(negative=-1, overlap=val[0], duplicate=train[1], bounds=5994)[problem]
    path = tmp_path / "split.json"
    path.write_text(json.dumps(dict(train_indices=train, val_indices=val, seed=42, val_fraction=0.15)))
    with pytest.raises(ValueError, match="indices"):
        pre.verify_split(path)


def test_dataset_fingerprint():
    class OtherData:
        _fingerprint = "unknown"

        def __len__(self):
            return 5994

    loader = SimpleNamespace(dataset=SimpleNamespace(ds=OtherData()))
    with pytest.raises(ValueError, match="fingerprint"):
        pre.verify_loaders(loader, loader, ([], []), 32)


def test_occupied_directory_and_escape(tmp_path, monkeypatch):
    monkeypatch.setattr(v1, "BASE", tmp_path)
    folder = pre.destination(tmp_path, "smoke", "existing")
    folder.mkdir(parents=True)
    with pytest.raises(FileExistsError):
        v1.run_v1(run_id="existing")
    assert list(folder.iterdir()) == []
    with pytest.raises(ValueError, match="run ID"):
        pre.destination(tmp_path, "smoke", "../escape")


def test_smoke_ineligible_for_full_audit(tmp_path):
    provenance = dict(run_id=tmp_path.name, config=v1.resolve_config("smoke"))
    (tmp_path / "manifest.json").write_text(json.dumps(dict(status="complete", provenance=provenance)))
    with pytest.raises(ValueError, match="mode"):
        v1.load_v1(tmp_path, "full")


def test_incompatible_two_channel_checkpoint_fails_strict_reload(tmp_path, monkeypatch):
    provenance = dict(run_id=tmp_path.name, config=v1.resolve_config("smoke"),
                      encoder_sha256=pre.ENCODER_SHA, ordered_indices_sha256=pre.INDEX_SHA,
                      dataset_fingerprint=pre.FINGERPRINT)
    path = tmp_path / "best.pt"
    torch.save(dict(provenance=provenance, experiment="v1_rgb_frozen",
                    encoder_checkpoint=pre.ENCODER, frozen=True, decoder_width=128, size=224,
                    normalization={"mean": pre.MEAN, "std": pre.STD},
                    model_state=torch.nn.Conv2d(32, 2, 1).state_dict()), path)
    manifest = dict(status="complete", provenance=provenance, best_sha256=pre.sha256(path))
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(pre, "verify_export", lambda: {})
    monkeypatch.setattr(v1, "build_colorization_model",
                        lambda *args, **kwargs: (torch.nn.Conv2d(32, 3, 1), {}))
    with pytest.raises(RuntimeError, match="size mismatch"):
        v1.load_v1(tmp_path, "smoke")


def test_legacy_call_and_checkpoint_schema(tmp_path, monkeypatch):
    model = torch.nn.Sequential(torch.nn.Conv2d(3, 3, 1), torch.nn.Sigmoid())
    data = [{"input": torch.zeros(1, 3, 4, 4), "target": torch.ones(1, 3, 4, 4)}]
    meta = {"mean": pre.MEAN, "std": pre.STD}
    monkeypatch.setattr(legacy, "build_colorization_model", lambda *a, **kw: (model, meta))
    monkeypatch.setattr(legacy, "load_colorization_loaders", lambda *a, **kw: (data, data))
    _, rows = legacy.run_colorization("legacy.pt", output_dir=tmp_path, epochs=1, device="cpu")
    saved = torch.load(tmp_path / "best.pt", weights_only=True)
    assert set(saved) == {"model_state", "encoder_checkpoint", "frozen", "decoder_width",
                          "size", "normalization", "epoch", "best_val_mae"}
    assert saved["best_val_mae"] == rows[0]["val_mae"]
    model.load_state_dict(saved["model_state"], strict=True)
