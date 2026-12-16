"""Offline regression checks for the project CLI and Phase 2 adapters."""
import json

import numpy as np
import pytest
import torch

from src import cli
from src.evaluation import colorization_benchmark as bench
from src.evaluation import colorization_checkpoint as bridge
from src.evaluation import phase2_cli, phase2_report
from src.evaluation.colorization_metrics import per_image_metrics, summarize_metrics
from src.training import colorization_resnet50 as training
from tests.test_colorization_resnet50_variants import tiny

VERSIONS = ("v1", "v2", "v3", "v4")


@pytest.mark.parametrize("version", VERSIONS)
def test_guarded_training_dispatch(monkeypatch, capsys, version):
    calls = []
    monkeypatch.setattr(training.v1, "run_v1", lambda **kw: calls.append(("v1", kw)))
    monkeypatch.setattr(training, "run", lambda v, **kw: calls.append((v, kw)))
    args = ["train", "--task", "colorization", "--version", version, "--config",
            f"configs/colorization_resnet50_{version}.yaml", "--mode", "full"]
    with pytest.raises(SystemExit, match="allow-full"):
        cli.main(args)
    cli.main([*args, "--allow-full", "--dry-run"])
    assert json.loads(capsys.readouterr().out)["config"]["batch_size"] == 8
    assert not calls
    cli.main([*args, "--allow-full"])
    assert calls == [(version, {"mode": "full", "allow_full": True})]


@pytest.mark.parametrize("version", VERSIONS)
def test_historical_rgb_lab_and_v3_restoration(tmp_path, monkeypatch, version):
    model = tiny(version).eval()
    encoder = tmp_path / "outputs" / "encoder.pt"
    encoder.parent.mkdir()
    norm = dict(mean=bridge.pre.MEAN, std=bridge.pre.STD)
    torch.save(dict(encoder_name="resnet18", state_dict=model.encoder.state_dict(),
                    meta=dict(image_size=32, **norm)), encoder)
    monkeypatch.setattr(bridge.pre, "ROOT", tmp_path)
    fields = {"v1": {}, "v2": dict(loss_name=bridge.V2_LOSS, chroma_weight=.3),
              "v3": dict(experiment="v3_unfrozen_encoder"),
              "v4": dict(experiment="v4_lab_ab")}[version]
    if version == "v3":
        with torch.no_grad():
            model.encoder.bn.running_mean.fill_(.45)
            model.encoder.bn.num_batches_tracked.fill_(19)
            model.encoder.conv.weight.add_(.1)
    path = tmp_path / "best.pt"
    torch.save(dict(model_state=model.state_dict(), encoder_checkpoint=r"C:\old\outputs\encoder.pt",
                    frozen=version != "v3", decoder_width=16, size=32, normalization=norm,
                    epoch=5, best_val_mae=.1, **fields), path)
    def build(*args, **kwargs):
        return tiny(version), {}
    monkeypatch.setattr(bridge, "build_colorization_model", build)
    monkeypatch.setattr("src.models.colorization_lab.build_lab_model", build)
    restored, _, _ = bench.load_model_checkpoint("best.pt", "cpu", version=version)
    if version == "v3":
        bridge.pre.check_state(restored.encoder.state_dict(), model.encoder.state_dict())
    gray = torch.rand(2, 1, 32, 32)
    x = ((gray - torch.tensor(bridge.pre.MEAN)[None, :, None, None])
         / torch.tensor(bridge.pre.STD)[None, :, None, None])
    with torch.no_grad():
        expected = model(x)
        if version == "v4":
            expected = model.rgb_from_ab(expected, gray)
    predict = bench.make_model_predictor(restored, "cpu")
    result = predict({"input": x})
    assert result.shape == (2, 32, 32, 3)
    np.testing.assert_allclose(result, expected.permute(0, 2, 3, 1).numpy(), atol=2e-6)
    with pytest.raises(ValueError, match="Requested"):
        bench.load_model_checkpoint(path, "cpu", version="v1" if version != "v1" else "v4")


@pytest.mark.parametrize("split", [[], ["--split", "test"]])
def test_audit_requires_validation(split):
    with pytest.raises(SystemExit, match="split val"):
        cli.main(["evaluate", "--task", "colorization", "--checkpoint", "unused", *split])


def test_explicit_phase2_split_and_repeated_model_flags():
    parser = phase2_cli.build_parser()
    for task in ("colorization", "caption"):
        with pytest.raises(SystemExit):
            parser.parse_args([task])
    args = parser.parse_args(["colorization", "--model", "V1=a", "--model", "V4=b", "--split", "val"])
    assert args.model == ["V1=a", "V4=b"]
    assert parser.parse_args(["caption", "--run", "A=x", "--split", "val"]).func == phase2_cli.run_caption


@pytest.mark.parametrize("task", ["classification", "caption"])
def test_existing_tasks_are_still_dispatched(monkeypatch, task):
    seen = []
    for cmd in ("predict", "train"):
        monkeypatch.setitem(cli.TASKS[task], cmd, lambda a: seen.append((a.command, a.task)))
    cli.main(["predict", "--task", task, "--checkpoint", "example", "--image", "image.png"])
    cli.main(["train", "--task", task, "--config", "example"])
    assert seen == [("predict", task), ("train", task)]
    assert cli.TASKS["classification"]["search"] is cli._cls_search


def test_finite_rgb_and_separate_psnr():
    target = np.zeros((2, 16, 16, 3))
    output = target.copy()
    output[0], output[1] = .1, .3
    metrics = per_image_metrics(output, target)
    summary = summarize_metrics(metrics, n_boot=20)
    pooled = -10 * np.log10(.05)
    assert summary["psnr_pooled"]["mean"] == pytest.approx(pooled)
    assert summary["psnr"]["mean"] != pytest.approx(pooled)
    section = phase2_report.colorization_section(
        dict(metrics={"V4": summary}, split="val", n_images=2, reference_model="V4", paired_vs={}))
    assert "Mean image PSNR" in section and f"{pooled:.4f}" in section
    for bad in [torch.full((1, 3, 4, 4), float("nan")), torch.zeros(1, 2, 4, 4),
                torch.full((1, 3, 4, 4), 1.01)]:
        with pytest.raises(ValueError, match="finite RGB"):
            bridge.validate_rgb(bad, torch.zeros(1, 3, 4, 4))


def test_fresh_benchmark_output_and_report(tmp_path):
    with pytest.raises(FileExistsError):
        bench.run_colorization_benchmark({"V4": "unused"}, bridge.pre.SPLIT, tmp_path, split="val")
    output = tmp_path / "report.md"
    output.write_text("existing", encoding="utf-8")
    with pytest.raises(SystemExit, match="fresh"):
        phase2_cli.main(["report", "--colorization-dir", str(tmp_path), "--output", str(output)])
    assert output.read_text(encoding="utf-8") == "existing"


@pytest.mark.parametrize("version", VERSIONS)
def test_corrected_metadata_and_version_dispatch(tmp_path, monkeypatch, version):
    cfg = (training.v1.resolve_config("full") if version == "v1"
           else training.config_for(version, "full"))
    method = cfg.get("method", "v1_rgb_frozen")
    pre = bridge.pre
    origin = dict(config=cfg, encoder="resnet50", source_run=pre.SOURCE,
                  dataset="Multimodal-Fatima/CUB_train", classifier_sha256=pre.CLASSIFIER_SHA,
                  split_file_sha256=pre.sha256(pre.ROOT / pre.SPLIT),
                  train_count=5194, val_count=800, mean=pre.MEAN, std=pre.STD)
    if version != "v1":
        origin.update(method=method, version=version)
    ck = dict(model_state={}, encoder_checkpoint=pre.ENCODER, decoder_width=128,
              frozen=cfg["frozen"], epoch=1, best_val_mae=.04, size=224,
              normalization=dict(mean=pre.MEAN, std=pre.STD), experiment=method,
              loss_name=cfg["loss"], provenance=origin)
    folder = tmp_path / version
    folder.mkdir()
    path = folder / "best.pt"
    torch.save(ck, path)
    encoder = tmp_path / "encoder.pt"
    encoder.write_bytes(b"sample")
    monkeypatch.setattr(pre, "ENCODER_SHA", pre.sha256(encoder))
    def restore(run, v, mode, device):
        assert (run, v, mode, device) == (folder, version, "full", "cpu")
        model = tiny(v)
        model.encoder.architecture = "resnet50"
        return model, ck
    monkeypatch.setattr(bridge, "load_run", restore)
    model, _, name = bridge.load_colorizer(path, "cpu", encoder_checkpoint=encoder)
    assert name == version
    rgb = bench.make_model_predictor(model, "cpu")({"input": torch.zeros(1, 3, 32, 32)})
    assert rgb.shape == (1, 32, 32, 3)
    origin["method"] = "wrong_method"
    torch.save(ck, path)
    with pytest.raises(ValueError, match="matching method"):
        bridge.load_colorizer(path, "cpu", encoder_checkpoint=encoder)


def test_prediction_protects_existing_file(tmp_path, monkeypatch):
    from PIL import Image
    from src.evaluation import colorization_inference as inference

    path = tmp_path / "input.png"
    Image.new("RGB", (32, 32), (255, 0, 0)).save(path)
    original = path.read_bytes()
    monkeypatch.setattr(inference, "load_colorizer", lambda *a, **kw: (
        tiny("v1").eval(), {"size": 32, "normalization": {
            "mean": bridge.pre.MEAN, "std": bridge.pre.STD}}, "v1"))
    with pytest.raises(FileExistsError):
        inference.predict_colorization_image(path, path, path, path, device="cpu")
    assert path.read_bytes() == original
