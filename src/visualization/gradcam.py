"""Class-specific Grad-CAM for classifiers exposing ``gradcam_layer``."""
import torch
import torch.nn.functional as F


class GradCAM:
    """Generate heatmaps without updating weights or parameter gradients.

    Pass normalized floating-point images of shape (B, C, H, W), already on
    the model's device. Targets may be omitted (predicted class), an integer
    for the whole batch, or one integer class index per image.

    Returns (heatmaps, logits): detached tensors on the input device.
    Heatmaps have shape (B, H, W), range [0, 1], and align with the processed
    input, including padding. A map with no positive evidence is all zero.
    """

    def __init__(self, model):
        self.model = model

    def __call__(self, images, targets=None):
        if torch.is_inference_mode_enabled():
            raise RuntimeError("Call GradCAM outside torch.inference_mode()")
        if images.ndim != 4 or images.numel() == 0 or not images.is_floating_point():
            raise ValueError("Expected nonempty floating-point BCHW images")
        if not torch.isfinite(images).all():
            raise ValueError("Input images must be finite")

        states = [(module, module.training) for module in self.model.modules()]
        captured = []

        def capture(module, inputs, output):
            captured.append(output)

        handle = self.model.gradcam_layer.register_forward_hook(capture)
        try:
            self.model.eval()
            with torch.enable_grad():
                # Frozen encoders still need a gradient path through the input.
                x = images.detach().clone().requires_grad_(True)
                logits = self.model(x)
                if logits.ndim != 2 or logits.shape[0] != len(x):
                    raise ValueError("Classifier must return (batch, classes) logits")
                if not torch.isfinite(logits).all():
                    raise ValueError("Classifier logits must be finite")
                if targets is None:
                    target = logits.argmax(dim=1)
                else:
                    target = torch.as_tensor(targets, device=x.device)
                    if target.dtype == torch.bool or target.is_floating_point() or target.is_complex():
                        raise ValueError("Target class indices must be integers")
                    target = target.long()
                    if target.ndim == 0:
                        target = target.repeat(len(x))
                if target.shape != (len(x),) or (target < 0).any() or (target >= logits.shape[1]).any():
                    raise ValueError("Expected one valid target class per image")
                if len(captured) != 1 or not isinstance(captured[0], torch.Tensor) or captured[0].ndim != 4:
                    raise ValueError("Target layer must produce one BCHW feature tensor")

                features = captured[0]
                scores = logits.gather(1, target[:, None]).sum()
                gradients = torch.autograd.grad(scores, features)[0]
                weights = gradients.mean(dim=(2, 3), keepdim=True)
                cam = (weights * features).sum(dim=1, keepdim=True).relu()
                cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
                if not torch.isfinite(cam).all():
                    raise ValueError("Grad-CAM produced non-finite values")
                maximum = cam.flatten(1).amax(dim=1).view(-1, 1, 1, 1)
                cam = cam / maximum.clamp_min(torch.finfo(cam.dtype).tiny)
                return cam[:, 0].detach(), logits.detach()
        finally:
            handle.remove()
            # Restore each module, including intentionally frozen BatchNorm.
            for module, training in states:
                module.training = training
