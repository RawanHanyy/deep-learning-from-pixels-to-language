# From Pixels to Language

[Open the Milestone 1 PDF](output/pdf/milestone_1_classification_report_with_contents.pdf) for the methods, model comparisons, and figures. The [working report](reports/project_report.md) links to the local Grad-CAM galleries.

Evaluation and explainability additions: see [Grad-CAM usage](docs/gradcam_usage.md)
and the [step-by-step work log](docs/evaluation_explainability_progress.md).
Completed transfer evaluation: [results and analysis](docs/transfer_evaluation_results.md).
For the local visual gallery, open `outputs/transfer_evaluation/index.html` after
running the transfer evaluation and report commands documented in that report.

An end-to-end multimodal deep learning project for CSE 485 / CSE 488 at Ain Shams University.

## Project Tasks

1. Image classification using CNNs trained from scratch and transfer learning.
2. Image colorization using a shared visual encoder.
3. Image captioning using a visual encoder and language decoder.

## Technologies

- Python
- PyTorch
- Matplotlib
- MLflow for experiment tracking

## Project Structure

- `configs/`: Model and experiment configurations.
- `notebooks/`: Exploratory experiments and notebooks.
- `src/data/`: Data loading, EDA, preprocessing and augmentation.
- `src/models/`: Model architectures.
- `src/training/`: Training code.
- `src/evaluation/`: Evaluation and benchmarking.
- `src/visualization/`: Visualization and Grad-CAM.
- `src/cli.py`: Training and inference entry point.
- `outputs/`: Generated outputs.
- `reports/`: Reports and documentation.

## Data Pipeline

The project uses the CUB-200-2011 bird dataset for image classification,
colorization, and captioning experiments.

### Dataset

The Hugging Face dataset is loaded from:

- Training: `Multimodal-Fatima/CUB_train` (5,994 images)
- Testing: `Multimodal-Fatima/CUB_test` (5,794 images)

Each image has a class label and a multiline description containing
10 reference captions.

### Reusable Data Modules

The `src/data/` directory contains three reusable modules:

- `caption_processing.py`: Extracts individual captions, builds
  image-linked caption tables, cleans text, and attaches usable
  captions to the corresponding images.

- `image_processing.py`: Converts image inputs to PIL, resizes images
  with aspect-ratio-preserving padding, applies optional caption-aware
  augmentation, and converts images into PyTorch tensors.

- `datasets.py`: Provides `CUBCaptionDataset`, which returns image
  tensors, class labels, image identifiers, and cleaned caption lists.

### Caption Cleaning

The pipeline:

1. Splits multiline descriptions into individual captions.
2. Normalizes unnecessary whitespace.
3. Preserves the original captions for auditing.
4. Flags unresolved Unicode replacement characters (`U+FFFD`).
5. Excludes unresolved corrupted captions from the usable caption lists.
6. Allows manually verified corrections through
   `MANUAL_CAPTION_CORRECTIONS`.

The recorded EDA identified 27 affected training captions and
29 affected test captions.

These are caption-level exclusions, not removals of entire images.
The current correction dictionary is empty pending manual verification.

### Image Preprocessing

Images undergo:

1. Conversion to RGB.
2. Aspect-ratio-preserving resizing to fit within 224 x 224 pixels.
3. Centered padding with RGB color `(127, 127, 127)`.
4. Conversion to float32 tensors in CHW format.
5. Scaling pixel values to [0, 1], followed by optional normalization.

### Training Augmentation

The moderate augmentation preset includes:

- Rotation up to 10 degrees.
- Zoom between 0.90 and 1.10.
- Translation up to 5% of image dimensions.
- Mild brightness, contrast, and saturation changes.
- Occasional Gaussian blur.
- Conditional horizontal flipping.

Horizontal flipping is disabled when captions are unavailable or
contain the whole words "left" or "right".

This restriction is a heuristic and does not guarantee full semantic
consistency between transformed images and captions.

Augmentation is intended for training, not routine validation or testing.

### Validation

The EDA notebook and development tests verify:

- Caption counts and original image-caption relationships.
- Image dimensions, modes, decoding and exact-pixel duplicates.
- Caption cleaning and text integrity.
- Image preprocessing and tensor structure.
- Selected invalid metadata and caption cases.
- Integration of the three reusable data modules.

The modules have been tested with synthetic examples and selected real
CUB images.

The EDA notebook was successfully executed from a restarted kernel
using Run All, with no recorded execution errors.

### EDA Notebook

The analysis and visualizations are located in:

`notebooks/eda/Final-eda.ipynb`

## Setup and Usage

### Environment Setup (Windows PowerShell)

This project was developed and tested using Python 3.12.

From the repository root:

1. Create a virtual environment:

   ```powershell
   py -3.12 -m venv .venv
   ```

2. Activate it:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

3. Install the dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

4. Verify the environment:

   ```powershell
   python -m pip check
   ```

5. Open `notebooks/eda/Final-eda.ipynb` in VS Code and select the
   `.venv` Python kernel.

6. Run the notebook from the beginning. An internet connection may
   be required to download the Hugging Face datasets.

The data-processing modules can be imported from the repository root:

```python
from src.data.caption_processing import extract_captions
from src.data.image_processing import image_to_tensor
from src.data.datasets import CUBCaptionDataset
```

### Milestone 1 training and inference

Run from the repository root with the Python environment activated. The
completed local scratch run used PyTorch 2.6.0 with CUDA 12.4 and matching
torchvision 0.21.0. Use a separate environment for this historical setup to preserve the Stage 5 PyTorch installation. To reproduce that GPU environment on a compatible NVIDIA
system, install the CUDA pair after installing the project dependencies:

```powershell
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip check
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Train the full scratch classifier with the shared split:

```powershell
python -m src.cli train --task classification --config configs/cls_scratch_residual.yaml --set name=scratch_residual_gpu train.device=cuda data.batch_size=16 data.num_workers=0 data.split_file=outputs/splits/split_seed42_val0.15.json train.evaluate_test=false
```

The completed transfer runs have their executed settings in the archived run
directories. Once the archive is extracted under `outputs/runs/`, those
configurations can be passed directly to the CLI:

```powershell
python -m src.cli train --task classification --config outputs/runs/transfer_resnet18_frozen_3/config.yaml
python -m src.cli train --task classification --config outputs/runs/transfer_resnet18_finetune/config.yaml
python -m src.cli train --task classification --config outputs/runs/transfer_resnet50_finetune_4/config.yaml
```

Evaluate the validation-selected scratch checkpoint and run single-image
inference and Grad-CAM. Replace `bird.jpg` with a local image and use the
actual run folder if training assigned a numeric suffix:

```powershell
python -m src.cli evaluate --task classification --checkpoint outputs/runs/scratch_residual_gpu/best.pt --split test --device cpu
python -m src.cli predict --task classification --checkpoint outputs/runs/scratch_residual_gpu/best.pt --image bird.jpg --device cpu
python -m src.cli gradcam --task classification --checkpoint outputs/runs/scratch_residual_gpu/best.pt --image bird.jpg --output outputs/gradcam/bird --device cpu
```

The milestone PDF is saved at `output/pdf/milestone_1_classification_report_with_contents.pdf`.


## Image Colorization — Milestone 2

**The final model is V4 at epoch 12.** All four controlled runs reused the fine-tuned Phase 1 ResNet50 encoder with a new U-Net decoder. The shared split contains 5,194 training images and 800 validation images. All measurements below are from validation. The official test evaluation remains pending.

| Version | Approach | RGB MAE ↓ | Pooled PSNR (dB) ↑ |
|---|---|---:|---:|
| V1 | Frozen RGB | 0.03651522 | 23.6476 |
| V2 | Frozen RGB with centered-channel loss | 0.03639142 | 23.6012 |
| V3 | Fine-tuned encoder with RGB decoder | 0.03774984 | 23.4834 |
| V4 | Frozen encoder with Lab chroma decoder | **0.03421145** | **23.8877** |

[Review the validation benchmark and all seven figures](reports/colorization_resnet50_validation_benchmark.md) without downloading weights or running evaluation.

V4 reconstructs lightness from the grayscale input. It can still miss vivid plumage and predict the wrong background hue. See the [executed notebooks](notebooks/colorization/resnet50/), [controlled results](docs/rawan_resnet50_stage4_full_results.md) and [integration and external benchmark](docs/rawan_resnet50_stage5_integration_results.md). The [original ResNet18 notebooks](notebooks/colorization/) remain available as historical work.

### Run from the repository root in PowerShell

Use the project environment described above. The verified installation uses Python 3.12, PyTorch 2.14.1+cu126 and torchvision 0.29.1+cu126. Keep the existing GPU installation if available. For CPU inference and validation replace `--device cuda` with `--device cpu`. Restore the [local checkpoints and manifests](docs/rawan_resnet50_team_handoff.md) in their original repository-relative folders. The strict loader also checks the Phase 1 classifier at `outputs/runs/transfer_resnet50_finetune_4/best.pt`. For validation, use the shared split and the existing cached CUB_train data. Weights and local tracking databases are excluded from Git.

For inference set `$image` to a local bird photograph. The example uses a local file excluded from Git. Replace it with your own image or export the saved validation input from the [demo](docs/rawan_resnet50_stage5_integration_results.md). The command uses only its grayscale information. The CLI refuses to overwrite existing files. Set `$v` to `v1`, `v2`, `v3` or `v4` to switch checkpoints.

```powershell
$v = 'v4'
$encoder = 'outputs/runs/transfer_resnet50_finetune_4/encoder_best.pt'
$ck = "outputs/colorization/resnet50/$v/full/$v-r50-20261216-01/best.pt"
$image = 'outputs/evaluation/rawan_resnet50_stage5/val_1642.png'
$demo = "outputs/evaluation/demo-$([guid]::NewGuid().ToString('N'))"
.\.venv\Scripts\python.exe -B -m src.cli predict --task colorization --version $v --checkpoint $ck --encoder-checkpoint $encoder --device cuda --image $image --output "$demo/$v.png"
.\.venv\Scripts\python.exe -B -m src.cli evaluate --task colorization --version $v --checkpoint $ck --encoder-checkpoint $encoder --split val --batch-size 8 --device cuda --output "$demo/audit_$v"
```

### Training interface

The command below validates the full configuration without performing an optimizer step. Keep `--dry-run` for the discussion. Only a separately authorized future run should omit it. Full training requires both `--mode full` and `--allow-full`. The corrected runners create unique run directories. They log metrics and checkpoint references to `Rawan_Colorization_ResNet50` in `outputs/colorization/resnet50/mlflow.db`. V1 initializes the experiment if missing. V2–V4 expect it to exist.

```powershell
$v = 'v4'
.\.venv\Scripts\python.exe -B -m src.cli train --task colorization --config "configs/colorization_resnet50_$v.yaml" --version $v --mode full --allow-full --dry-run

# Full training command for reproducibility only. Leave commented for the demo.
# .\.venv\Scripts\python.exe -B -m src.cli train --task colorization --config "configs/colorization_resnet50_$v.yaml" --version $v --mode full --allow-full
```

Use `python -m src.evaluation.phase2_cli colorization --help` for Basmala’s shared validation benchmark. The [Stage 5 guide](docs/rawan_resnet50_stage5_integration_results.md) gives the exact external dependency setup, prediction, audit, benchmark, report and read-only MLflow commands.

## Project Status

- **Milestone 1 — Classification:** Completed. Includes EDA, scratch CNN, transfer learning, evaluation, and Grad-CAM.
- **Milestone 2 — Colorization:** Model development and validation-based selection completed. ResNet50 V4 is locked.
- **Milestone 2 — Captioning:** In progress; final status to be confirmed by the captioning team.
- **Final Integration:** Colorization CLI and validation benchmarking are integrated. Official evaluation and final deliverables remain pending.
