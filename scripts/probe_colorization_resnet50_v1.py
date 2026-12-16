"""One real FP32 V1 step per batch size, with no persistent weights or MLflow writes."""
import argparse
import gc
import json
import time

import torch

from src.data.colorization import prepare_colorization_sample
from src.data.image_processing import resize_with_padding, to_pil_image
from src.training import colorization_preflight as pre
from src.training.colorization import v1_loss
from src.training.colorization_resnet50_v1 import prepare_v1, resolve_config


def probe(batch_size):
    cfg = resolve_config("smoke", batch_size)
    model, export, (train, val) = prepare_v1(cfg)
    decoder = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(decoder, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    before = [p.detach().cpu().clone() for p in decoder]
    model.train()
    assert not model.encoder.training and not any(p.requires_grad for p in model.encoder.parameters())
    assert all(not m.training for m in model.encoder.modules() if isinstance(m, torch.nn.BatchNorm2d))
    batch = next(iter(train))
    x, y, gray = (batch[key].cuda() for key in ("input", "target", "gray"))
    assert x.shape == y.shape == (batch_size, 3, 224, 224)
    assert x.dtype == y.dtype == torch.float32
    torch.testing.assert_close(gray, (0.299*y[:, :1] + 0.587*y[:, 1:2] + 0.114*y[:, 2:]).clamp(0, 1))
    mean = x.new_tensor(pre.MEAN)[None, :, None, None]
    std = x.new_tensor(pre.STD)[None, :, None, None]
    torch.testing.assert_close(x, (gray - mean) / std)
    sample = val.dataset[0]
    image = to_pil_image(val.dataset.ds[sample["index"]]["image"])
    inference = prepare_colorization_sample(resize_with_padding(image, 224), pre.MEAN, pre.STD)
    for key in ("input", "gray", "target"):
        assert torch.equal(inference[key], sample[key])
    shapes = []
    def record_shape(module, inputs, output):
        shapes.append(list(output.shape))
    hooks = [layer.register_forward_hook(record_shape) for layer in (
        model.encoder.stem, model.encoder.layer1, model.encoder.layer2,
        model.encoder.layer3, model.encoder.layer4)]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    pred = model(x)
    for hook in hooks:
        hook.remove()
    assert shapes == [[batch_size, c, s, s] for c, s in
                      [(64, 112), (256, 56), (512, 28), (1024, 14), (2048, 7)]]
    assert pred.shape == y.shape and pred.dtype == torch.float32
    assert torch.isfinite(pred).all() and 0 <= pred.min() <= pred.max() <= 1
    loss, _, _ = v1_loss(pred, y)
    assert torch.isfinite(loss)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    assert all(p.grad is None for p in model.encoder.parameters())
    norms = torch.stack([p.grad.norm() for p in decoder])
    assert norms.isfinite().all() and (norms > 0).all()
    opt.step()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    peaks = [torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()]
    pre.check_state(model.encoder.state_dict(), export["state_dict"])
    changes = sum(not torch.equal(p.detach().cpu(), old) for p, old in zip(decoder, before))
    assert changes > 0 and all(torch.isfinite(p).all() for p in decoder)
    print(json.dumps(dict(batch=batch_size, shapes=shapes, seconds=elapsed,
                          allocated=peaks[0], reserved=peaks[1], loss=loss.item(),
                          output_range=[pred.min().item(), pred.max().item()],
                          grad_norm=norms.norm().item(), updated=changes, tensors=len(decoder),
                          trainable=sum(p.numel() for p in decoder),
                          frozen=sum(p.numel() for p in model.encoder.parameters()),
                          buffers=len(list(model.encoder.buffers())))), flush=True)
    return peaks[1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-batch", type=int, choices=(1, 2, 4, 8), default=1)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    for size in (1, 2, 4, 8):
        if size > args.max_batch:
            break
        reserved = probe(size)
        gc.collect()
        torch.cuda.empty_cache()
        if 2 * reserved > 0.85 * torch.cuda.mem_get_info()[0]:
            break
