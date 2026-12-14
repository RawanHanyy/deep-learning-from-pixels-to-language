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
torchvision 0.21.0. To reproduce that GPU environment on a compatible NVIDIA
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

The image colorization task reuses the fine-tuned ResNet18 encoder from Milestone 1 as the backbone of a U-Net-style encoder-decoder architecture.

Four colorization experiments were developed and evaluated on the same held-out validation split (800 images):

| Version | Approach | Validation MAE ↓ | PSNR (dB) ↑ |
|---|---|---:|---:|
| V1 | Frozen ResNet18 + RGB decoder | 0.03733 | 23.46 |
| V2 | Frozen ResNet18 + color-aware loss | 0.03761 | 23.33 |
| V3 | Unfrozen ResNet18 + RGB decoder | 0.03792 | 23.42 |
| V4 | Frozen ResNet18 + Lab colorization | **0.03449** | **23.81** |

**Selected Model: V4 — Lab Colorization**

V4 achieved the lowest validation MAE, improving upon V1 by approximately 7.6%. It predicts Lab chroma channels (a and b) while reconstructing brightness from the grayscale input.

All four experiments are preserved in `notebooks/colorization/`, including training notebooks, quality audits, and a final comparison notebook (`09_rawan_colorization_v1_v2_v3_v4_comparison.ipynb`).

The implementation is organized into modular Python files under `src/data/`, `src/models/`, `src/training/`, and `src/evaluation/`.

**Experiment Tracking:** Saved training histories from V1–V4 were retrospectively imported into MLflow using `scripts/backfill_colorization_mlflow.py`. The original experiment results and checkpoints are preserved separately.

**Limitations:** Some predicted colors remain muted, particularly for birds with vivid plumage. This is a known challenge in grayscale image colorization due to ambiguity in the original colors.

**Remaining Integration:** V4 CLI integration, official test-set evaluation, external benchmarking, and final report integration are being coordinated with the team.

Trained checkpoints are stored separately and are not committed to GitHub.

## Project Status

- **Milestone 1 — Classification:** Completed. Includes EDA, scratch CNN, transfer learning, evaluation, and Grad-CAM.
- **Milestone 2 — Colorization:** Model development and validation-based selection completed. V4 (Lab Colorization) selected as the leading model.
- **Milestone 2 — Captioning:** In progress; final status to be confirmed by the captioning team.
- **Final Integration:** CLI integration, official colorization test evaluation, benchmarking, and final report preparation are pending confirmation.

