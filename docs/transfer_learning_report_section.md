# Transfer Learning — Report Section

**Prepared by:** Rawan Hany Shaker   
**Project:** From Pixels to Language  
**Dataset:** CUB-200-2011 (200 bird species)  
**Milestone:** Image Classification

## 1. Goal

The goal of the transfer learning experiments was to investigate whether pretrained convolutional neural networks could improve fine-grained bird classification compared with learning visual features from scratch.

Three configurations were evaluated:

1. ResNet18 with a frozen pretrained backbone.
2. ResNet18 with an unfrozen, fine-tuned backbone.
3. ResNet50 with an unfrozen, fine-tuned backbone.

The experiments aimed to investigate the benefit of adapting pretrained representations, compare model capacity and classification performance, and evaluate hyperparameter optimization using Grid Search and Random Search.

## 2. Architecture

All models were initialized with pretrained ImageNet weights and adapted to classify 200 bird species.

| Configuration | Backbone | Backbone Training | Total Parameters |
|---|---|---|---:|
| ResNet18 Frozen | ResNet18 | Frozen | 11,279,112 |
| ResNet18 Fine-Tuned | ResNet18 | Trainable | 11,279,112 |
| ResNet50 Fine-Tuned | ResNet50 | Trainable | 23,917,832 |

The models used a classification head with dropout of 0.3 and a 200-class output layer.

### Design Decisions

**Pretrained initialization:** ImageNet-pretrained weights provide reusable visual features, reducing dependence on learning all representations from a relatively small fine-grained dataset.

**Frozen backbone:** Freezing the encoder allows the classification head to learn species predictions without updating the pretrained feature extractor.

**Fine-tuning:** Unfreezing the backbone allows pretrained visual representations to adapt to subtle bird-species differences.

**ResNet18 versus ResNet50:** ResNet18 provides a smaller model, while ResNet50 offers greater representational capacity at a higher computational cost.

## 3. Dataset and Training Setup

The experiments used the Hugging Face datasets `Multimodal-Fatima/CUB_train` and `Multimodal-Fatima/CUB_test`.

A 15% validation split was created from the training data using split seed 42. Images were resized to 224 × 224 pixels and processed using the shared default augmentation pipeline and ImageNet normalization.

All models used AdamW optimization, cosine learning-rate scheduling, one warmup epoch, weight decay of 0.01, label smoothing of 0.1, and gradient clipping of 5.0.

### Executed Training Configurations

| Setting | ResNet18 Frozen | ResNet18 Fine-Tuned | ResNet50 Fine-Tuned |
|---|---:|---:|---:|
| Epochs | 15 | 25 | 25 |
| Batch size | 8 | 8 | 2 |
| Initial learning rate | 0.001 | 0.0001 | 0.00005 |
| Weight decay | 0.01 | 0.01 | 0.01 |
| Head dropout | 0.3 | 0.3 | 0.3 |
| Mixed precision | Enabled | Enabled | Disabled |
| Data-loader workers | 0 | 0 | 0 |
| Random seed | 42 | 42 | 42 |

Experiments were performed locally using CUDA-enabled PyTorch on an NVIDIA GTX 1650 GPU with 4 GB VRAM.

These settings reflect the saved execution configurations, which differ from some repository defaults due to hardware constraints.

## 4. Experimental Results

The following results were extracted from the saved `summary.json` files of the three full training experiments.

| Metric | ResNet18 Frozen | ResNet18 Fine-Tuned | ResNet50 Fine-Tuned |
|---|---:|---:|---:|
| Best epoch (1-based) | 15 | 23 | 20 |
| Validation accuracy | 59.75% | 75.13% | **77.88%** |
| Validation macro F1 | 58.69% | 74.67% | **77.57%** |
| Test accuracy | 56.40% | 71.83% | **75.72%** |
| Test top-5 accuracy | 83.91% | 91.53% | **92.61%** |
| Test macro precision | 57.51% | 72.62% | **77.37%** |
| Test macro recall | 56.79% | 72.03% | **75.84%** |
| Test macro F1 | 56.52% | 71.89% | **75.71%** |
| Training time (minutes) | 73.52 | 150.83 | 159.63 |

### Frozen Versus Fine-Tuned ResNet18

Fine-tuned ResNet18 achieved 71.83% test accuracy compared with 56.40% for frozen ResNet18, representing an improvement of approximately 15.43 percentage points.

This suggests that adapting the pretrained backbone is valuable for fine-grained bird classification. However, these experiments also used different learning rates and epoch counts, so the difference cannot be attributed exclusively to freezing versus fine-tuning.

### Fine-Tuned ResNet18 Versus ResNet50

ResNet50 achieved the highest test accuracy at 75.72%, an improvement of approximately 3.88 percentage points over fine-tuned ResNet18.

The larger model also achieved higher macro precision, recall, and F1. Nevertheless, the experiments differed in batch size, learning rate, and numerical precision, which limits a strictly controlled architectural comparison.

## 5. Hyperparameter Tuning

Hyperparameter optimization was conducted on the ResNet18 fine-tuning configuration using both Grid Search and Random Search.

Each search method used two trials with five training epochs per trial. Test evaluation was disabled during search so that configuration selection was based on validation results.

### Grid Search

Search parameters:

- Learning rates: 0.0001 and 0.00005.
- Weight decay: 0.01.

| Trial | Learning Rate | Weight Decay | Best Validation Accuracy |
|---|---:|---:|---:|
| 1 | 0.000100 | 0.010000 | **59.625%** |
| 2 | 0.000050 | 0.010000 | 47.375% |

### Random Search

Search distributions:

- Learning rate: log-uniform between 0.00002 and 0.0002.
- Weight decay: uniform between 0.001 and 0.02.
- Random seed: 42.

| Trial | Learning Rate | Weight Decay | Best Validation Accuracy |
|---|---:|---:|---:|
| 1 | 0.00004738 | 0.019064 | 46.625% |
| 2 | 0.00010790 | 0.012375 | **60.500%** |

### Search Method Comparison

| Metric | Grid Search | Random Search |
|---|---:|---:|
| Number of trials | 2 | 2 |
| Best validation accuracy | 59.625% | **60.500%** |
| Mean validation accuracy | 53.500% | 53.5625% |
| First trial reaching best | 1 | 2 |
| Total training time | 66.41 min | 60.55 min |

Random Search achieved a slightly higher maximum validation accuracy, by 0.875 percentage points.

The experiment was exploratory: the methods sampled different spaces, only two trials were performed per method, and each trial used five epochs. Therefore, these results do not establish that Random Search is generally superior.

The best search configuration was not subsequently evaluated through a new full 25-epoch training run.

## 6. Training Dynamics and Overfitting

### Frozen ResNet18

Both training and validation loss decreased consistently throughout the 15 epochs. Validation accuracy continued improving near the end of training, reaching 59.75%.

The frozen model showed a training–validation performance gap, but no clear increase in validation loss was observed.

**Figure:** `outputs/runs/transfer_resnet18_frozen_3/curves.png`

### Fine-Tuned ResNet18

Training accuracy reached 99.71%, while the best validation accuracy was 75.13%.

Validation accuracy began to plateau as training accuracy continued rising. The widening gap suggests overfitting, with the best checkpoint selected at epoch 23.

**Figure:** `outputs/runs/transfer_resnet18_finetune/curves.png`

### Fine-Tuned ResNet50

Training accuracy reached 99.33%, and the highest validation accuracy reached 77.88%.

Validation loss reached an earlier minimum before increasing slightly, even as training loss continued decreasing. This suggests overfitting despite the model's stronger validation and test performance.

The best checkpoint was selected at epoch 20 based on validation accuracy, not minimum validation loss.

**Figure:** `outputs/runs/transfer_resnet50_finetune_4/curves.png`

The reported final training accuracies and best-checkpoint validation accuracies may refer to different epochs, so their differences should be interpreted as indications of generalization behavior rather than exact same-epoch gaps.

## 7. Implementation Challenges

**CUDA environment:** The environment was configured with CUDA-enabled PyTorch to support GPU-accelerated training.

**GPU memory:** Smaller batch sizes were required to fit training on the available 4 GB GPU.

**Windows data loading:** Setting `num_workers: 0` avoided memory and multiprocessing-related problems.

**ResNet50 numerical stability:** An initial mixed-precision ResNet50 attempt produced non-finite training loss. Full-precision FP32 training resolved the issue in the completed run.

**AMP scheduler interaction:** The training framework was previously adjusted to prevent stepping the learning-rate scheduler when a gradient overflow caused an optimizer step to be skipped.

## 8. Evaluation Metrics

- **Top-1 accuracy:** Percentage of examples for which the predicted class matches the correct class.
- **Top-5 accuracy:** Percentage of examples for which the correct class appears among the model's five highest-ranked predictions.
- **Macro precision:** Unweighted mean of per-class precision across the 200 classes.
- **Macro recall:** Unweighted mean of per-class recall.
- **Macro F1:** Unweighted mean of the per-class F1 scores.

Macro-averaged metrics are important for evaluating performance across species rather than focusing only on overall correct classifications.

## 9. Reproducibility and Saved Artifacts

Each full experiment generated:

- `best.pt` and `last.pt`: model checkpoints.
- `encoder_best.pt`: extracted encoder checkpoint.
- `config.yaml`: actual executed configuration.
- `summary.json`: final evaluation summary.
- `history.json`: epoch-level training history.
- `curves.png`: training and validation plots.
- `predictions_val.npz` and `predictions_test.npz`: evaluation outputs.
- `model_summary.txt`: architecture information.

Full experiment directories:

- `outputs/runs/transfer_resnet18_frozen_3/`
- `outputs/runs/transfer_resnet18_finetune/`
- `outputs/runs/transfer_resnet50_finetune_4/`

Hyperparameter search files:

- `outputs/runs/transfer18_grid.csv`
- `outputs/runs/transfer18_random.csv`
- `outputs/runs/transfer18_search_comparison.png`

Search experiments were also recorded using MLflow.

The large checkpoints and local experiment outputs are not included in the Git repository.

## 10. Known Limitations

1. The frozen and fine-tuned ResNet18 experiments used different learning rates and numbers of epochs.
2. ResNet18 and ResNet50 fine-tuning used different batch sizes and numerical precision.
3. Hyperparameter searches included only two trials per method.
4. Different Grid Search and Random Search spaces prevent a fully controlled method comparison.
5. Tuning used only five epochs per trial.
6. The best tuned configuration was not retrained for a full training budget.
7. Fine-tuned models showed signs of overfitting.
8. Results were not averaged across repeated independent training seeds.
9. The locally generated checkpoints and plots must be preserved separately from the Git repository.

## 11. Conclusion

The transfer learning experiments demonstrated substantial improvements from fine-tuning pretrained networks in the evaluated configurations.

Fine-tuned ResNet50 achieved the highest test accuracy, **75.72%**, and the highest test macro F1, **75.71%**, among the three evaluated models.

Grid Search and Random Search were successfully executed using ResNet18 fine-tuning, with Random Search achieving the best validation accuracy in the small search experiment.

The experiments established a documented pretrained-encoder baseline for subsequent comparisons and downstream project stages.

---

**Prepared by Rawan Hany Shaker**