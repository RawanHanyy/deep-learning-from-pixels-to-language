# Grad-CAM: running and understanding an explanation

Run from the repository root with `.venv` active. You need a trained full
classifier checkpoint (`best.pt`), not the encoder-only checkpoint.

## Explain the predicted class

Replace the example paths with existing files:

```powershell
python -m src.cli gradcam --task classification --checkpoint outputs/runs/YOUR_RUN/best.pt --image path/to/bird.jpg --output outputs/gradcam/YOUR_RUN/bird_predicted
```

The command loads the architecture and weights from the checkpoint. It uses the
saved image size, mean and standard deviation, converts to RGB, resizes with
padding using the shared data code, and disables augmentation.

## Explain a specified class and show ground truth

```powershell
python -m src.cli gradcam --checkpoint outputs/runs/YOUR_RUN/best.pt --image path/to/bird.jpg --target 12 --true-label 12 --output outputs/gradcam/YOUR_RUN/bird_true_class
```

`--target` and `--true-label` are zero-based indices in the checkpoint's
`class_names` list. The target is the class being explained; it does not change
the model's prediction. Ground truth is optional and must come from dataset
metadata. Do not guess it from a filename. Without ground truth, correctness
is stored as null, not assumed. Without a target, explain the predicted class.

For a misclassification, generate predicted-class and true-class explanations
in separate folders and compare them. Use a distinct output folder per model,
image and target: rerunning in the same folder replaces that folder's artifacts.

Optional arguments: `--device cpu`, `--device cuda`, and `--alpha 0.4` (maximum
overlay opacity, between 0 and 1). Default device selection is automatic.

## Outputs

| File | Contents |
| --- | --- |
| `gradcam.png` | Processed input, heatmap, and overlay; prediction, confidence, target and optional true label |
| `overlay.png` | RGB overlay aligned to the resized/padded model input |
| `heatmap.npy` | Floating-point heatmap for further analysis |
| `explanation.json` | Class indices/names, probabilities, optional correctness, input/checkpoint paths, preprocessing and zero-map flag |

Confidence is the model's softmax probability, not a calibrated guarantee.
Colors are normalized separately per image and target, so intensity cannot be
compared as an absolute contribution across different models. The map shows
positive contribution to the selected class score; it is not a segmentation
mask or proof of causal reasoning. A zero map means no positive signal was
retained by Grad-CAM for that input/target and is explicitly marked.

## Checks

```powershell
python -m pytest -q tests/test_gradcam.py tests/test_gradcam_image.py
python -m src.cli gradcam --help
```

These tests use synthetic images and random-weight models. They check the
calculation and saved outputs, not the quality of explanations from trained
bird models. Real checkpoints and representative correct/wrong examples are
still required for the report.
