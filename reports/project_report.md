# Deep Learning from Pixels to Language

> Phase 1 findings retained. Paths marked local require the separately stored run artifacts. Reproduction commands have not been reverified during cleanup.

**Project report draft | 3 November 2026**

## Abstract

This project uses bird images and descriptions to study species classification, image colorization, and image captioning. Classification is the completed experimental milestone. On the official CUB test split, a residual CNN trained from scratch reached 41.34% top-1 accuracy. A frozen ResNet-18 reached 56.44%, while fine-tuned ResNet-18 and ResNet-50 reached 71.82% and 75.72%. This report records the data pipeline, evaluation protocol, model comparisons, and explainability artifacts. Colorization and captioning remain planned milestones.

## 1. Data and preprocessing

CUB provides images from 200 bird species with associated reference captions. The project holds out a stratified 15% validation split from the training data using seed 42 and keeps the official test split separate. The dataset returns the image tensor, species label, image identifier, and cleaned captions. Preprocessing preserves the image aspect ratio through padding. The scratch configuration uses dataset normalization, while the transfer checkpoints use their saved ImageNet normalization.

Caption preprocessing splits multiline descriptions into individual references, retains original text for audit, and excludes unresolved corrupt captions at the caption level. The exploratory analysis identified 27 affected training captions and 29 affected test captions. Horizontal flipping is suppressed when captions are unavailable or contain directional language covered by the preprocessing rule. Manual corrections remain pending verification.

## 2. Classification methods

**Scratch CNN.** The model uses a convolutional stem and five residual stages with widths of 32, 64, 128, 256, and 512 channels. The last stage produces a 512 × 7 × 7 feature map for a 224-pixel input. Global average pooling reduces this map to a vector, and the classification head predicts the 200 species. The run used batch size 16 on CUDA, AdamW, initial peak learning rate 0.001, three epochs of warmup, cosine decay, weight decay 0.05, label smoothing 0.1, and head dropout 0.3. The run completed 60 epochs after resuming from its saved checkpoint. The best validation checkpoint was selected at epoch 57.

**Transfer learning.** The comparison includes a frozen ResNet-18 encoder with a trained classification head, a fine-tuned ResNet-18, and a fine-tuned ResNet-50. This compares fixed pretrained features with task adaptation and a deeper backbone. The configurations differ in more than backbone choice, so their scores reflect complete training recipes.

## 3. Evaluation and results

Validation accuracy is reported from each saved training summary. Test metrics come from evaluating the selected checkpoints on the official test split. The transfer evaluation documents 5,794 images, shared class order, 224-pixel input, no test augmentation, and CPU FP32 inference. The scratch test evaluation used CUDA. Top-5 accuracy counts an image as correct if its true class is among the five highest-scoring predictions. Macro F1 averages class-level F1 scores, weighting each species equally.

| Model | Parameters | Best validation top-1 | Test top-1 | Test top-5 | Test macro precision | Test macro recall | Test macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Residual CNN from scratch | 6,487,464 | 41.75% | 41.34% | 70.07% | 42.25% | 41.57% | 41.34% |
| ResNet-18 frozen | 11,279,112 | 59.75% | 56.44% | 83.88% | 57.55% | 56.83% | 56.56% |
| ResNet-18 fine-tuned | 11,279,112 | 75.13% | 71.82% | 91.49% | 72.61% | 72.01% | 71.87% |
| ResNet-50 fine-tuned | 23,917,832 | 77.88% | 75.72% | 92.61% | 77.37% | 75.84% | 75.71% |

The fine-tuned ResNet-18 gained 15.38 percentage points over the frozen ResNet-18 in test top-1 accuracy. The fine-tuned ResNet-50 scored another 3.90 points higher, with roughly twice the parameters. The scratch CNN ended at 81.48% training accuracy, compared with 41.00% validation accuracy at the same epoch. This gap is consistent with overfitting and motivates testing augmentation and regularization with controlled validation experiments.

Scratch CNN learning curves (local `outputs/runs/scratch_residual_gpu/curves.png`)

## 4. Error analysis and explainability

Confusion matrices show which species are mistaken for each other. Rows represent true species and columns represent predictions. In the transfer evaluation, the frozen ResNet-18 predicted Arctic Tern for 11 Common Tern images, and the fine-tuned ResNet-18 predicted Fish Crow for 11 American Crow images. These examples show why overall accuracy alone is insufficient for a fine-grained classification task.

Scratch CNN normalized test confusion matrix (local `outputs/runs/scratch_residual_gpu/confusion_test_normalized.png`)

The transfer Grad-CAM gallery contains labeled examples for examining image regions that influence predictions. Interpret the heatmaps alongside the image, true species, and predicted species. The scratch model also has a [Grad-CAM gallery](scratch_gradcam_gallery.md) with five correct and five incorrect test images. Each incorrect example has separate maps for the predicted and true classes.

In [image 0](scratch_gradcam_gallery.md#image-0-correct-predicted), the scratch CNN correctly predicts Black-footed Albatross. The hotspot overlaps the extended wing and nearby water. In [image 30](scratch_gradcam_gallery.md#image-30-wrong-predicted), it predicts California Gull for a Laysan Albatross. The predicted-class map peaks in clouds near the right padding edge, while the [true-class map](scratch_gradcam_gallery.md#image-30-wrong-true_class) peaks near the bottom of the image. Both peaks lie away from the bird in that example. These two cases suggest that background can contribute to class scores. Grad-CAM shows relative positive contributions for a selected class, so these maps alone cannot establish what caused the error.

## 5. Team contributions

| Team member | Contribution |
| --- | --- |
| Rana Tarek Ahmed | Exploratory data analysis. Examined class balance, image sizes and formats, exact duplicates, and caption quality. Prepared plots for the data and preprocessing sections. |
| Basmala Hany Mohamed | Scratch CNN. Developed the residual CNN baseline and its training setup, including the shared validation split, checkpointing, and training curves. |
| Rawan Hany Shaker Hussien | Transfer learning. Ran frozen and fine-tuned ResNet-18 and fine-tuned ResNet-50 experiments. Compared grid and random search for ResNet-18 and recorded the trials in MLflow. |
| Mariam Riyad Freeg | Evaluation, explainability, and report writing. Compared all four models on the official test split, prepared metrics and confusion matrices, analyzed Grad-CAM examples, and compiled the milestone report. |
