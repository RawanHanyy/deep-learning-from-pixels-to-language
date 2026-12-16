# Image colorization with the Phase 1 ResNet50 encoder

Rawan Hany Shaker Hussien · Milestone 2 · Validation results

**V4 achieved the lowest RGB mean absolute error on 800 held-out bird photographs.** It reduced error by 20.04% relative to repeating the grayscale input. The main remaining weakness was color fidelity. Even when the reconstruction retained feather detail, vivid plumage often appeared beige or gray.

## Experimental design

We used 5,194 training and 800 validation photographs from the shared CUB_train split. We preserved aspect ratio and centered each image on a 224×224 canvas. A horizontal flip was possible during training only. Each grayscale input and its RGB target came from the same transformed photograph. We repeated grayscale across three channels and used the Phase 1 checkpoint normalization. The RGB target stayed in [0, 1].

Each experiment started from the same fine-tuned ResNet50 classification encoder and a fresh width-128 U-Net decoder. All four runs used 15 epochs, batch size 8, seed 42, FP32 and AdamW with decoder learning rate 0.001 and weight decay 0.0001. We logged each epoch in MLflow. Within a run, we kept the first checkpoint attaining the lowest validation RGB MAE. We applied the same metric to select among the four checkpoints.

- **V1** froze the encoder and its BatchNorm statistics. It predicted RGB directly using L1 + 0.2 MSE.
- **V2** added 0.3 times the L1 distance between centered RGB values. Centering subtracts each pixel’s mean across channels.
- **V3** used the V1 loss and trained the encoder at 0.00001, updating BatchNorm statistics and clipping the joint gradient norm to 5.
- **V4** kept the encoder frozen and predicted the two Lab chroma channels divided by 128. We combined predicted chroma with lightness derived from the input. Training minimized normalized ab L1 + 0.2 reconstructed RGB L1 with gradient clipping at 5.

## Results on the shared validation split

| Model | Epoch | RGB MAE ↓ | Pooled PSNR, dB ↑ | Mean image PSNR, dB | Wins vs gray / 800 | Mean channel range |
|---|---:|---:|---:|---:|---:|---:|
| **V4 · Lab** | **12** | **0.03421145** | **23.8877** | **25.8725** | **557** | 0.08035 |
| V2 · RGB with centered-channel loss | 15 | 0.03639142 | 23.6012 | 25.3734 | 495 | 0.07277 |
| V1 · frozen RGB | 15 | 0.03651522 | 23.6476 | 25.2871 | 484 | 0.08068 |
| V3 · fine-tuned RGB | 11 | 0.03774984 | 23.4834 | 25.1143 | 461 | 0.07700 |
| Repeated gray | — | 0.04278351 | 21.8492 | 24.5770 | — | 0 |

Pooled PSNR converts the overall mean squared RGB error to decibels. Mean image PSNR averages the individual decibel values. This distinction accounts for the two different PSNR values for the same checkpoint.

![Validation error, channel range and paired uncertainty](../reports/figures/colorization_resnet50/validation_comparison.png)

V4 beat V1 on 569 images and lost on 231. The average difference in MAE was −0.002304, with a 95% paired bootstrap interval of [−0.002665, −0.001927] using 2,000 resamples and seed 42. V2’s small advantage over V1 had an interval crossing zero. V3’s training error continued falling after its best validation epoch. Updating every encoder layer did not improve validation error in this run. The intervals describe image sampling for the fitted models. They exclude variation across training seeds and reuse the split used for checkpoint selection.

![V4 training and validation histories](../reports/figures/colorization_resnet50/v4_curves.png)

## What the images show

V4 produced a plausible dark bird against light water in image 15 and recovered much of the blue sky in 2616. The [fixed gallery](../reports/figures/colorization_resnet50/same_images_v1_v2_v3_v4.png) also shows a cost of selecting by average pixel error. V1 recovered stronger yellow plumage in 5448 and 5039. V4’s mean RGB channel range was 0.08035 against a target of 0.11564, or 69.5% of the target. Channel separation describes color strength and cannot establish hue accuracy.

![Largest V4 errors with grayscale input, prediction and original](../reports/figures/colorization_resnet50/v4_largest_errors.png)

The largest V4 errors came from 5039, 2041, 2908 and 453. V4 muted yellow-green foliage, missed red plumage, replaced a green background with blue, and lost the contrast between a blue head and red breast. These errors limit the use of generated colors for identifying bird species.

## Historical comparison

The archived ResNet18 and corrected ResNet50 series used the same validation IDs. All four corrected MAEs fell, by 2.19%, 3.25%, 0.44% and 0.82% respectively. V4’s pooled PSNR rose from 23.8131 to 23.8877 dB, but its wins over gray fell from 570 to 557. The historical batch size of 4 for V3 and V4 changed to 8, affecting optimizer steps and V3 BatchNorm updates. Those two comparisons cannot isolate the backbone effect. Higher classification accuracy alone does not establish better colorization.

We selected **V4 at epoch 12** for subsequent integration. These are validation estimates. The official test split remains reserved. The [full results](rawan_resnet50_stage4_full_results.md) include the per-version historical differences and the [handoff](rawan_resnet50_team_handoff.md) describes the required Lab prediction path.
