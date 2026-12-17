# Transfer-learning evaluation and explainability

> Phase 1 findings retained. Paths marked local require the separately stored run artifacts. Reproduction commands have not been reverified during cleanup.

## Evaluation protocol

All three checkpoints were evaluated on all 5,794 official CUB test images, with identical class order and test metadata. Inputs use each checkpoint's saved 224-pixel size and ImageNet normalization, shared aspect-ratio-preserving padding, and no augmentation. Inference uses CPU FP32, without AMP. No retraining or test-based model selection was performed.

Validation scores and training costs below come from the teammate's saved summaries; test metrics were independently recomputed from the supplied checkpoints.

Test metadata SHA-256: `a0b48a72c756a173b38101b96f81c94ecac0110a9aa32b2cca8dc871d70d170c`.

## Results

| Model | Test accuracy | Macro precision | Macro recall | Macro F1 | Top-5 | Best validation accuracy* | Parameters* | Training minutes* |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| transfer_resnet18_frozen_3 | 56.44% | 57.55% | 56.83% | 56.56% | 83.88% | 59.75% | 11,279,112 | 73.52 |
| transfer_resnet18_finetune | 71.82% | 72.61% | 72.01% | 71.87% | 91.49% | 75.13% | 11,279,112 | 150.83 |
| transfer_resnet50_finetune_4 | 75.72% | 77.37% | 75.84% | 75.71% | 92.61% | 77.88% | 23,917,832 | 159.63 |

*From the original training summaries; training settings differed between configurations.

Transfer comparison (local `outputs/transfer_evaluation/transfer_comparison.png`)

Macro metrics weight each of the 200 species equally. Macro F1 averages per-species F1 scores; it is not the harmonic mean of the macro precision and macro recall.

## Verification against supplied summaries

- transfer_resnet18_frozen_3: maximum absolute metric difference = 0.00035284833 (metric fractions, not percentages).
- transfer_resnet18_finetune: maximum absolute metric difference = 0.0003451705 (metric fractions, not percentages).
- transfer_resnet50_finetune_4: maximum absolute metric difference = 0 (metric fractions, not percentages).

Small differences may arise from FP32 versus mixed precision and hardware. Large differences require checking preprocessing, dataset identity and checkpoint selection.

## Confusion analysis

### transfer_resnet18_frozen_3

Normalized confusion matrix (local `outputs/transfer_evaluation/transfer_resnet18_frozen_3/confusion_test_normalized.png`)

Largest directional error counts (these are not normalized rates):

| True species | Predicted species | Images |
| --- | --- | ---: |
| Common Tern | Artic Tern | 11 |
| Cape May Warbler | Prairie Warbler | 10 |
| Horned Grebe | Eared Grebe | 10 |
| Pelagic Cormorant | Brandt Cormorant | 10 |
| American Crow | Common Raven | 9 |

Rows in the full matrix represent true species; columns represent predictions. The diagonal contains correct predictions. Full counts, normalized values and class mappings are saved alongside the figure.

### transfer_resnet18_finetune

Normalized confusion matrix (local `outputs/transfer_evaluation/transfer_resnet18_finetune/confusion_test_normalized.png`)

Largest directional error counts (these are not normalized rates):

| True species | Predicted species | Images |
| --- | --- | ---: |
| American Crow | Fish Crow | 11 |
| Common Tern | Artic Tern | 10 |
| Acadian Flycatcher | Yellow bellied Flycatcher | 9 |
| Brandt Cormorant | Pelagic Cormorant | 9 |
| Western Wood Pewee | Olive sided Flycatcher | 9 |

Rows in the full matrix represent true species; columns represent predictions. The diagonal contains correct predictions. Full counts, normalized values and class mappings are saved alongside the figure.

### transfer_resnet50_finetune_4

Normalized confusion matrix (local `outputs/transfer_evaluation/transfer_resnet50_finetune_4/confusion_test_normalized.png`)

Largest directional error counts (these are not normalized rates):

| True species | Predicted species | Images |
| --- | --- | ---: |
| Artic Tern | Common Tern | 15 |
| Forsters Tern | Common Tern | 15 |
| Chuck will Widow | Whip poor Will | 12 |
| Acadian Flycatcher | Least Flycatcher | 11 |
| American Crow | Common Raven | 9 |

Rows in the full matrix represent true species; columns represent predictions. The diagonal contains correct predictions. Full counts, normalized values and class mappings are saved alongside the figure.

## Reviewed Grad-CAM observations

- Frozen ResNet18, correct image 32: the strongest region overlaps the Laysan Albatross chest/neck. This is spatially consistent with using bird features, but does not establish that those features uniquely identify the species.
- Frozen ResNet18, wrong image 62: the predicted-class map peaks at the bottom-right outside the bird, around background/padding. This suggests possible context sensitivity in this example; it does not establish a dataset-wide cause.
- Fine-tuned ResNet18, correct image 30: positive evidence overlaps the bird's body and wings, with some spread into neighboring sky. The prediction is correct despite relatively low softmax confidence (about 31.7%).
- Fine-tuned ResNet18, wrong image 3: the predicted Sooty Albatross map covers the head/upper body, while the true Black-footed Albatross map peaks lower near the body/tail/background. An overlapping bird-region map can accompany an incorrect species decision; localization alone does not guarantee classification accuracy.
- Fine-tuned ResNet50, correct image 32: the highest region overlaps the Laysan Albatross bill/neck area, with 77.3% prediction confidence.
- Fine-tuned ResNet50, wrong image 30: the model predicts Western Grebe at only 13.3% confidence. Both predicted-class and true-class maps have their strongest hotspot in lower background/padding rather than on the bird, illustrating a weakly supported, context-sensitive error in this example.

Zero maps retained in the selected examples:

- transfer_resnet18_frozen_3: 12 of 15 target-specific maps.
- transfer_resnet18_finetune: 1 of 15 target-specific maps.
- transfer_resnet50_finetune_4: 0 of 15 target-specific maps.

These observations concern selected examples only. They are qualitative and have not been scored against bounding boxes or segmentation masks.

## Grad-CAM example gallery

Selection is deterministic: the first five correct and first five wrong predictions in test order, using different true species within each outcome. This avoids choosing only visually appealing heatmaps, but is not a random or representative sample of all species. Wrong predictions include both predicted-class and true-class maps. Ground truth comes directly from official test metadata.

Each figure shows processed input, normalized heatmap and aligned overlay. Intensity is relative within each map. Grad-CAM indicates positive contribution to a class score, not segmentation accuracy or proof of causal reasoning. A zero map indicates no retained positive signal, not a failed prediction.

### transfer_resnet18_frozen_3

**Image 0, correct, target: predicted.** True: Black footed Albatross; predicted: Black footed Albatross; softmax confidence: 85.0%.

Grad-CAM example (local `outputs/transfer_evaluation/transfer_resnet18_frozen_3/examples/correct_0000/predicted/gradcam.png`)

**Image 32, correct, target: predicted.** True: Laysan Albatross; predicted: Laysan Albatross; softmax confidence: 97.1%.

Grad-CAM example (local `outputs/transfer_evaluation/transfer_resnet18_frozen_3/examples/correct_0032/predicted/gradcam.png`)

**Image 60, correct, target: predicted.** True: Sooty Albatross; predicted: Sooty Albatross; softmax confidence: 61.3%.

Grad-CAM example (local `outputs/transfer_evaluation/transfer_resnet18_frozen_3/examples/correct_0060/predicted/gradcam.png`)

**Image 88, correct, target: predicted.** True: Groove billed Ani; predicted: Groove billed Ani; softmax confidence: 36.3%.

Grad-CAM example (local `outputs/transfer_evaluation/transfer_resnet18_frozen_3/examples/correct_0088/predicted/gradcam.png`)

**Image 118, correct, target: predicted.** True: Crested Auklet; predicted: Crested Auklet; softmax confidence: 76.9%.

Grad-CAM example (local `outputs/transfer_evaluation/transfer_resnet18_frozen_3/examples/correct_0118/predicted/gradcam.png`)

**Image 3, wrong, target: predicted.** True: Black footed Albatross; predicted: Sooty Albatross; softmax confidence: 44.1%.

Grad-CAM example (local `outputs/transfer_evaluation/transfer_resnet18_frozen_3/examples/wrong_0003/predicted/gradcam.png`)

**Image 3, wrong, target: true_class.** True: Black footed Albatross; predicted: Sooty Albatross; softmax confidence: 44.1%.

Grad-CAM example (local `outputs/transfer_evaluation/transfer_resnet18_frozen_3/examples/wrong_0003/true_class/gradcam.png`)

**Image 30, wrong, target: predicted.** True: Laysan Albatross; predicted: White Pelican; softmax confidence: 24.5%.

Grad-CAM example (local `outputs/transfer_evaluation/transfer_resnet18_frozen_3/examples/wrong_0030/predicted/gradcam.png`)

**Image 30, wrong, target: true_class.** True: Laysan Albatross; predicted: White Pelican; softmax confidence: 24.5%.

Grad-CAM example (local `outputs/transfer_evaluation/transfer_resnet18_frozen_3/examples/wrong_0030/true_class/gradcam.png`)

**Image 62, wrong, target: predicted.** True: Sooty Albatross; predicted: Black footed Albatross; softmax confidence: 48.9%.

Grad-CAM example (local `outputs/transfer_evaluation/transfer_resnet18_frozen_3/examples/wrong_0062/predicted/gradcam.png`)

**Image 62, wrong, target: true_class.** True: Sooty Albatross; predicted: Black footed Albatross; softmax confidence: 48.9%.

Grad-CAM example (local `outputs/transfer_evaluation/transfer_resnet18_frozen_3/examples/wrong_0062/true_class/gradcam.png`)

**Image 92, wrong, target: predicted.** True: Groove billed Ani; predicted: Fish Crow; softmax confidence: 14.5%.

Grad-CAM example (local `outputs/transfer_evaluation/transfer_resnet18_frozen_3/examples/wrong_0092/predicted/gradcam.png`)

**Image 92, wrong, target: true_class.** True: Groove billed Ani; predicted: Fish Crow; softmax confidence: 14.5%.

Grad-CAM example (local `outputs/transfer_evaluation/transfer_resnet18_frozen_3/examples/wrong_0092/true_class/gradcam.png`)

**Image 121, wrong, target: predicted.** True: Crested Auklet; predicted: Red faced Cormorant; softmax confidence: 35.2%.

Grad-CAM example (local `outputs/transfer_evaluation/transfer_resnet18_frozen_3/examples/wrong_0121/predicted/gradcam.png`)

**Image 121, wrong, target: true_class.** True: Crested Auklet; predicted: Red faced Cormorant; softmax confidence: 35.2%.

Grad-CAM example (local `outputs/transfer_evaluation/transfer_resnet18_frozen_3/examples/wrong_0121/true_class/gradcam.png`)

### transfer_resnet18_finetune

**Image 0, correct, target: predicted.** True: Black footed Albatross; predicted: Black footed Albatross; softmax confidence: 76.1%.

Grad-CAM example (local `outputs/transfer_evaluation/transfer_resnet18_finetune/examples/correct_0000/predicted/gradcam.png`)

**Image 30, correct, target: predicted.** True: Laysan Albatross; predicted: Laysan Albatross; softmax confidence: 31.7%.

Grad-CAM example (local `outputs/transfer_evaluation/transfer_resnet18_finetune/examples/correct_0030/predicted/gradcam.png`)

**Image 60, correct, target: predicted.** True: Sooty Albatross; predicted: Sooty Albatross; softmax confidence: 54.8%.

Grad-CAM example (local `outputs/transfer_evaluation/transfer_resnet18_finetune/examples/correct_0060/predicted/gradcam.png`)

**Image 89, correct, target: predicted.** True: Groove billed Ani; predicted: Groove billed Ani; softmax confidence: 94.1%.

Grad-CAM example (local `outputs/transfer_evaluation/transfer_resnet18_finetune/examples/correct_0089/predicted/gradcam.png`)

**Image 118, correct, target: predicted.** True: Crested Auklet; predicted: Crested Auklet; softmax confidence: 94.4%.

Grad-CAM example (local `outputs/transfer_evaluation/transfer_resnet18_finetune/examples/correct_0118/predicted/gradcam.png`)

**Image 3, wrong, target: predicted.** True: Black footed Albatross; predicted: Sooty Albatross; softmax confidence: 53.3%.

Grad-CAM example (local `outputs/transfer_evaluation/transfer_resnet18_finetune/examples/wrong_0003/predicted/gradcam.png`)

**Image 3, wrong, target: true_class.** True: Black footed Albatross; predicted: Sooty Albatross; softmax confidence: 53.3%.

Grad-CAM example (local `outputs/transfer_evaluation/transfer_resnet18_finetune/examples/wrong_0003/true_class/gradcam.png`)

**Image 33, wrong, target: predicted.** True: Laysan Albatross; predicted: Pacific Loon; softmax confidence: 18.9%.

Grad-CAM example (local `outputs/transfer_evaluation/transfer_resnet18_finetune/examples/wrong_0033/predicted/gradcam.png`)

**Image 33, wrong, target: true_class.** True: Laysan Albatross; predicted: Pacific Loon; softmax confidence: 18.9%.

Grad-CAM example (local `outputs/transfer_evaluation/transfer_resnet18_finetune/examples/wrong_0033/true_class/gradcam.png`)

**Image 62, wrong, target: predicted.** True: Sooty Albatross; predicted: Laysan Albatross; softmax confidence: 44.9%.

Grad-CAM example (local `outputs/transfer_evaluation/transfer_resnet18_finetune/examples/wrong_0062/predicted/gradcam.png`)

**Image 62, wrong, target: true_class.** True: Sooty Albatross; predicted: Laysan Albatross; softmax confidence: 44.9%.

Grad-CAM example (local `outputs/transfer_evaluation/transfer_resnet18_finetune/examples/wrong_0062/true_class/gradcam.png`)

**Image 88, wrong, target: predicted.** True: Groove billed Ani; predicted: Fish Crow; softmax confidence: 87.1%.

Grad-CAM example (local `outputs/transfer_evaluation/transfer_resnet18_finetune/examples/wrong_0088/predicted/gradcam.png`)

**Image 88, wrong, target: true_class.** True: Groove billed Ani; predicted: Fish Crow; softmax confidence: 87.1%.

Grad-CAM example (local `outputs/transfer_evaluation/transfer_resnet18_finetune/examples/wrong_0088/true_class/gradcam.png`)

**Image 123, wrong, target: predicted.** True: Crested Auklet; predicted: Rhinoceros Auklet; softmax confidence: 39.6%.

Grad-CAM example (local `outputs/transfer_evaluation/transfer_resnet18_finetune/examples/wrong_0123/predicted/gradcam.png`)

**Image 123, wrong, target: true_class.** True: Crested Auklet; predicted: Rhinoceros Auklet; softmax confidence: 39.6%.

Grad-CAM example (local `outputs/transfer_evaluation/transfer_resnet18_finetune/examples/wrong_0123/true_class/gradcam.png`)

### transfer_resnet50_finetune_4

**Image 0, correct, target: predicted.** True: Black footed Albatross; predicted: Black footed Albatross; softmax confidence: 67.3%.

Grad-CAM example (local `outputs/transfer_evaluation/transfer_resnet50_finetune_4/examples/correct_0000/predicted/gradcam.png`)

**Image 32, correct, target: predicted.** True: Laysan Albatross; predicted: Laysan Albatross; softmax confidence: 77.3%.

Grad-CAM example (local `outputs/transfer_evaluation/transfer_resnet50_finetune_4/examples/correct_0032/predicted/gradcam.png`)

**Image 60, correct, target: predicted.** True: Sooty Albatross; predicted: Sooty Albatross; softmax confidence: 95.2%.

Grad-CAM example (local `outputs/transfer_evaluation/transfer_resnet50_finetune_4/examples/correct_0060/predicted/gradcam.png`)

**Image 89, correct, target: predicted.** True: Groove billed Ani; predicted: Groove billed Ani; softmax confidence: 82.6%.

Grad-CAM example (local `outputs/transfer_evaluation/transfer_resnet50_finetune_4/examples/correct_0089/predicted/gradcam.png`)

**Image 118, correct, target: predicted.** True: Crested Auklet; predicted: Crested Auklet; softmax confidence: 99.0%.

Grad-CAM example (local `outputs/transfer_evaluation/transfer_resnet50_finetune_4/examples/correct_0118/predicted/gradcam.png`)

**Image 9, wrong, target: predicted.** True: Black footed Albatross; predicted: Pomarine Jaeger; softmax confidence: 31.6%.

Grad-CAM example (local `outputs/transfer_evaluation/transfer_resnet50_finetune_4/examples/wrong_0009/predicted/gradcam.png`)

**Image 9, wrong, target: true_class.** True: Black footed Albatross; predicted: Pomarine Jaeger; softmax confidence: 31.6%.

Grad-CAM example (local `outputs/transfer_evaluation/transfer_resnet50_finetune_4/examples/wrong_0009/true_class/gradcam.png`)

**Image 30, wrong, target: predicted.** True: Laysan Albatross; predicted: Western Grebe; softmax confidence: 13.3%.

Grad-CAM example (local `outputs/transfer_evaluation/transfer_resnet50_finetune_4/examples/wrong_0030/predicted/gradcam.png`)

**Image 30, wrong, target: true_class.** True: Laysan Albatross; predicted: Western Grebe; softmax confidence: 13.3%.

Grad-CAM example (local `outputs/transfer_evaluation/transfer_resnet50_finetune_4/examples/wrong_0030/true_class/gradcam.png`)

**Image 75, wrong, target: predicted.** True: Sooty Albatross; predicted: Cedar Waxwing; softmax confidence: 31.8%.

Grad-CAM example (local `outputs/transfer_evaluation/transfer_resnet50_finetune_4/examples/wrong_0075/predicted/gradcam.png`)

**Image 75, wrong, target: true_class.** True: Sooty Albatross; predicted: Cedar Waxwing; softmax confidence: 31.8%.

Grad-CAM example (local `outputs/transfer_evaluation/transfer_resnet50_finetune_4/examples/wrong_0075/true_class/gradcam.png`)

**Image 88, wrong, target: predicted.** True: Groove billed Ani; predicted: Fish Crow; softmax confidence: 29.2%.

Grad-CAM example (local `outputs/transfer_evaluation/transfer_resnet50_finetune_4/examples/wrong_0088/predicted/gradcam.png`)

**Image 88, wrong, target: true_class.** True: Groove billed Ani; predicted: Fish Crow; softmax confidence: 29.2%.

Grad-CAM example (local `outputs/transfer_evaluation/transfer_resnet50_finetune_4/examples/wrong_0088/true_class/gradcam.png`)

**Image 123, wrong, target: predicted.** True: Crested Auklet; predicted: Pacific Loon; softmax confidence: 17.3%.

Grad-CAM example (local `outputs/transfer_evaluation/transfer_resnet50_finetune_4/examples/wrong_0123/predicted/gradcam.png`)

**Image 123, wrong, target: true_class.** True: Crested Auklet; predicted: Pacific Loon; softmax confidence: 17.3%.

Grad-CAM example (local `outputs/transfer_evaluation/transfer_resnet50_finetune_4/examples/wrong_0123/true_class/gradcam.png`)

## Interpretation and limits

The fine-tuned models can adapt ImageNet features to bird species; the frozen backbone learns only a new head. Differences also reflect epoch counts, learning rates, batch sizes and numerical precision, so this is a comparison of completed configurations rather than a controlled architecture ablation. Test results are single-run estimates without confidence intervals or repeated training seeds.

The scratch-CNN comparison is outside this transfer-only report and remains separate. No external benchmark or tuning comparison is claimed here.

## Reproduction

```powershell
python -m src.evaluation.transfer --checkpoints outputs/runs/transfer_resnet18_frozen_3/best.pt outputs/runs/transfer_resnet18_finetune/best.pt outputs/runs/transfer_resnet50_finetune_4/best.pt
python -m src.evaluation.transfer_report
```
