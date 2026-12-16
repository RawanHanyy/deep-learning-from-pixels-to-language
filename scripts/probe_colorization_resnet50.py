"""Sequential single-step CUDA probes. No run directories or saved weights."""
import argparse
import gc
import json
import time

import torch
import torch.nn.functional as F

from src.models.colorization_lab import gray_to_l, lab_to_rgb, rgb_to_lab
from src.training.colorization_resnet50 import (
    as_rgb, check_encoder, config_for, objective, pre, prepare,
)


def grad_norm(grads):
    norms = torch.stack([g.detach().norm() for g in grads])
    assert norms.isfinite().all() and norms.norm() > 0
    return norms.norm().item()


def run_probe(version, batch):
    cfg = config_for(version, batch_size=batch)
    model, export, (train, _), optimizer = prepare(cfg)
    model.train()
    initial = export["state_dict"]
    pre.check_state(model.encoder.state_dict(), initial)
    bn = [m for m in model.encoder.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    assert len(bn) == 53 and all(m.training == (version == "v3") for m in bn)
    decoder = [p for k, p in model.named_parameters() if not k.startswith("encoder.")]
    before = [p.detach().cpu().clone() for p in decoder]
    b = next(iter(train))
    x, y, g = (b[k].cuda() for k in ("input", "target", "gray"))
    torch.testing.assert_close(g, (0.299*y[:, :1]+0.587*y[:, 1:2]+0.114*y[:, 2:]).clamp(0, 1))
    torch.testing.assert_close(x, (g-x.new_tensor(pre.MEAN)[None, :, None, None])
                               / x.new_tensor(pre.STD)[None, :, None, None])
    info = {"version": version, "batch": batch}

    def mark(stage):
        torch.cuda.synchronize()
        info[stage] = [torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()]

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    raw = model(x)
    pred, terms = objective(model, raw, y, g, cfg)
    assert pred.shape == y.shape == (batch, 3, 224, 224)
    assert torch.isfinite(pred).all() and 0 <= pred.min() <= pred.max() <= 1
    assert raw.dtype == torch.float32 and torch.isfinite(terms["loss"])
    mark("forward")
    optimizer.zero_grad(set_to_none=True)
    terms["loss"].backward()
    mark("backward")
    info["decoder_grad"] = grad_norm([p.grad for p in decoder])
    if version == "v3":
        info["encoder_grad"] = grad_norm([p.grad for p in model.encoder.parameters()])
    if cfg["clip"]:
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"], error_if_nonfinite=True)
    optimizer.step()
    mark("step")
    info["seconds"] = time.perf_counter() - start
    info["raw_range"] = [raw.min().item(), raw.max().item()]
    info["loss"] = terms["loss"].item()
    info["decoder_changed"] = sum(not torch.equal(p.detach().cpu(), old)
                                  for p, old in zip(decoder, before))
    info["encoder_changed"] = sum(not torch.equal(p.detach().cpu(), initial[k])
                                  for k, p in model.encoder.named_parameters())
    info["buffers_changed"] = sum(not torch.equal(p.cpu(), initial[k])
                                  for k, p in model.encoder.named_buffers())
    assert info["decoder_changed"] and all(p.isfinite().all() for p in model.parameters())
    check_encoder(model, initial, cfg["frozen"])
    if version == "v2":
        expected = (F.l1_loss(raw, y) + 0.2*F.mse_loss(raw, y)
                    + 0.3*F.l1_loss(raw - raw.mean(1, True), y - y.mean(1, True)))
        assert torch.equal(expected, terms["loss"])
    if version == "v4":
        assert raw.shape == (batch, 2, 224, 224) and -1 <= raw.min() <= raw.max() <= 1
        torch.testing.assert_close(terms["chroma_mae"], F.l1_loss(raw, rgb_to_lab(y)[:, 1:]/128))
        torch.testing.assert_close(pred, lab_to_rgb(torch.cat([gray_to_l(g), raw*128], 1)))
        # Separate diagnostic graph after measuring a normal step.
        model.eval()
        optimizer.zero_grad(set_to_none=True)
        ab = model(x)
        rgb, losses = objective(model, ab, y, g, cfg)
        for key in ("chroma_mae", "mae"):
            info[key + "_grad"] = grad_norm(torch.autograd.grad(
                losses[key], decoder, retain_graph=(key == "chroma_mae")))
        with torch.inference_mode():
            diff = (as_rgb(model, version)(x) - rgb).abs().max().item()
            assert diff < 2e-5
            info["adapter_error"] = diff
    print(json.dumps(info), flush=True)
    return info["step"][1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", choices=("v2", "v3", "v4"))
    parser.add_argument("--max-batch", type=int, choices=(1, 2, 4, 8), default=1)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    for size in (1, 2, 4, 8):
        if size > args.max_batch:
            break
        peak = run_probe(args.version, size)
        gc.collect()
        torch.cuda.empty_cache()
        if 2 * peak > 0.85 * torch.cuda.mem_get_info()[0]:
            print("Headroom limit reached", flush=True)
            break
