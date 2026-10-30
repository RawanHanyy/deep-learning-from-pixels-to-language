# CNN trained from scratch — report section (Teammate 2)

> Numbers in **[brackets]** must be filled from your own runs
> (`outputs/runs/*/summary.json`, MLflow). Nothing below is a measured result.

## 1. Goal
Establish a baseline encoder with randomly initialised weights, to be compared
with the pretrained encoders (Teammate 3), and to be reused as the backbone of
colorization and captioning. The encoder is therefore a separate module
(`ScratchCNNEncoder`) behind the `BaseEncoder` interface; the classification
head is a separate, tiny module.

## 2. Architecture (input 3x224x224)
| block | operation | output | params |
|---|---|---|---|
| stem | 3x3 conv s2 + 3x3 conv (BN, ReLU) | 32x112x112 | 10,208 |
| stage1 | 1 residual block, stride 1 | 32x112x112 | 18,560 |
| stage2 | 1 residual block, stride 2 | 64x56x56 | 57,728 |
| stage3 | 2 residual blocks, first stride 2 | 128x28x28 | 525,568 |
| stage4 | 2 residual blocks, first stride 2 | 256x14x14 | 2,099,712 |
| stage5 | 1 residual block, stride 2 | 512x7x7 | 3,673,088 |
| pool + head | global avg pool, dropout, linear | 200 | 102,600 |

Total 6,487,464 parameters (encoder 6,384,864). Reproduce with
`python -m src.cli summary --config configs/cls_scratch_residual.yaml`.

Residual block: `y = ReLU(BN(conv3x3(ReLU(BN(conv3x3(x))))) + shortcut(x))`,
shortcut = identity, or 1x1 conv + BN when stride/width change.

### Design decisions and why
* **Five stages, total stride 32, doubling widths** – the standard recipe; the
  7x7x512 map is what the caption decoder attends over, and the five stage
  outputs (`forward_stages`) are the skip connections of a colorization U-Net.
* **BatchNorm + no conv bias** – stabilises training from random init; the bias is redundant before BN.
* **Residual blocks, zero-initialised last BN gamma** – each block starts as identity, so optimisation of a from-scratch net is easier. Compared against `plain` blocks in the ablation.
* **Kaiming-normal init (fan_out)** – keeps activation variance stable through ReLU layers.
* **Regularisation, because CUB has only ~30 training images per class (~25 after the 15% validation split)**: Dropout2d (0.1) on the two deepest stages, dropout 0.3 before the linear layer, weight decay 0.05 (AdamW, not applied to BN/bias), label smoothing 0.1, augmentation from the shared pipeline, early stopping on validation accuracy.
* **Non-in-place ReLU** – required for safe Grad-CAM hooks.
* **Grad-CAM layer** – output of the last stage (`encoder.gradcam_layer`, 7x7).

## 3. Training setup
AdamW, lr 1e-3, weight decay 0.05, batch 64, 60 epochs, 3 warm-up epochs then cosine decay to 1% of the peak, grad-clip 5, mixed precision on CUDA, seed 42. Model selection on validation accuracy (ties -> lower validation loss); the **test split is only used to report the final numbers** (never for choosing between runs; pick the final scratch model by validation accuracy). Validation = 15% stratified split of the training set (seed 42), mean/std computed on training images only.

## 4. Experiments (fill from your runs)
| run | change vs main | params | best val acc | val macro-F1 | epoch | test acc | test macro-F1 | top-5 |
|---|---|---|---|---|---|---|---|---|
| scratch_residual (main) | – | 6.48M | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] |
| scratch_plain | no skip connections | 6.31M | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] |
| scratch_residual_noaug | no augmentation | 6.48M | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] |
| scratch_residual_conservative | milder augmentation | 6.48M | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] |
| scratch_residual_light | widths halved | 1.65M | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] |
| scratch_residual_deep | blocks 2-2-3-3-2 | 12.78M | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] |
| best of grid search | see tuning |  | [ ] | [ ] |  |  | [ ] |  |
| best of random search | see tuning |  | [ ] | [ ] |  |  | [ ] |  |

Figures: `outputs/runs/<run>/curves.png` (train vs validation loss/accuracy; both losses are plain cross-entropy, so they are comparable — `history.json` also keeps `train_loss_smoothed`, the label-smoothed loss actually optimised),
`outputs/scratch_comparison.png` (all runs).

### Hyper-parameter tuning (required in Milestone 1)
Search space: learning rate, weight decay, head dropout, label smoothing (`configs/search_space_scratch*.yaml`).
Grid = 36 runs, random = 8 runs, both with `train.epochs=25`; selection by **validation** accuracy only
(tuning runs never evaluate the test split). Fill from `compare-search`:

| method | trials | best val acc | mean val acc | first trial at best | total minutes | best params |
|---|---|---|---|---|---|---|
| grid | 36 | [ ] | [ ] | [ ] | [ ] | [ ] |
| random | 8 | [ ] | [ ] | [ ] | [ ] | [ ] |

Figure: `outputs/tuning_comparison.png`. Discuss: did random search get close to grid with far fewer trials, and why
(random search tries more distinct values of the one or two hyper-parameters that matter most).

### Metrics (what each one means)
* **Top-1 accuracy**: share of images whose highest-scoring species is correct. **Top-5**: the true species is among the 5 highest.
* **Macro precision**: for each species, of the images predicted as it, how many were right; averaged over the 200 species.
* **Macro recall**: for each species, of its real images, how many were found; averaged over species.
* **Macro F1**: harmonic mean of the two per species, averaged. All species weigh the same, so it exposes weak classes that accuracy hides.

## 5. What to discuss once you have results
* Gap between train and validation accuracy = overfitting; which ablation narrowed it?
* Did skip connections or depth/width matter at this data size?
* Did augmentation help, and was the milder preset better?
* Why is a scratch model expected to trail a pretrained one on 6k images?
* Failures: anything that diverged, plateaued or overfit early, and what you tried.

## 6. Questions you should be able to answer in the discussion
1. Why zero-init the last BN of each residual branch? 2. Why no weight decay on BN/bias? 3. What does label smoothing do and why use it here? 4. Why is the test set touched only once? 5. Why compute mean/std on training images only? 6. How does Grad-CAM use `gradcam_layer`? 7. How will colorization reuse this encoder (`forward_stages`; `load_encoder(..., in_channels=1)` sums the first conv over RGB)? 8. Why does `drop_last=True` matter with BatchNorm?

## 7. Known limitations
Each run reports test accuracy, so do not choose among ablations by it; the grid/random runs skip test evaluation by design. Augmentation in the shared dataset is not seeded, so runs with the same seed are not bit-identical; the flip rule only checks the words "left"/"right" in captions; the split is a stratified hold-out (no cross-validation); mean/std are estimated on 64x64 thumbnails.
