# From Pixels to Language

An end-to-end multimodal deep learning project for CSE 485 / CSE 488 at Ain Shams University.

## Project Tasks

1. Image classification using CNNs trained from scratch and transfer learning.
2. Image colorization using a shared visual encoder.
3. Image captioning using a visual encoder and language decoder.

## Technologies

- Python
- PyTorch
- Matplotlib
- Experiment tracking (tool to be selected)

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

Model-training and inference commands will be documented when their
implementations are complete.


## Project Status

Milestone 1: EDA and image classification — In progress.
Milestone 2: Image colorization and captioning — Not started.
  