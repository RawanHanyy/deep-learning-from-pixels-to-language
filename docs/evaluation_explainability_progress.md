# Evaluation and Explainability - Completed Work Log

This file records completed work in order. It excludes discussion, proposed work,
and unfinished steps. Synthetic checks are distinguished from real-model results.

## 1. Prepared the local environment (plan step 1)

- Used the project folder on the Desktop and branch feature/evaluation-explainability.
- Created and activated a Python 3.12 .venv and installed the project dependencies.
- Verified dependencies: python -m pip check reported no broken requirements.
- Ran the baseline suite: **32 passed in 25.71s** (user verification).

## 2. Reviewed the evaluation flow (plan step 2)

- Inspected src/evaluation/predictions.py, src/evaluation/metrics.py, and
  _cls_evaluate() in src/cli.py.
- Traced checkpoint loading, prediction collection, metric calculation and exports.
- Confirmed existing macro-metric functions and shared Grad-CAM target-layer interfaces.

## 3. Added shared macro-metric summaries (plan step 3)

- Changed src/evaluation/predictions.py to reuse macro_precision_recall_f1()
  inside summarize().
- Added macro_precision, macro_recall, and macro_f1 while preserving
  loss, acc, and top5.
- Selected predicted classes using argmax(dim=1) and included every output class.
- Verification: **32 tests passed in 22.97s**.

## 4. Added persistent evaluation metrics (plan steps 3 and 8)

- Updated src/cli.py to save metrics_val.json or metrics_test.json beside
  the checkpoint, including the split, checkpoint path and prediction-file path.
- Added tests/test_evaluation_output.py.
- Checked known synthetic predictions: accuracy and macro F1 = 2/3;
  macro precision and recall = 0.75.
- Verification: **34 tests passed in 25.27s**.

## 5. Added confusion-matrix exports and plots (plan step 5)

- Added src/visualization/confusion.py and integrated it with evaluation.
- Exported labeled count and row-normalized CSV matrices, matching PNG plots,
  and a class-index/name mapping CSV.
- Checked true-class rows, predicted-class columns, count totals, empty-class
  normalization and 200-class plotting. Visually inspected a synthetic plot.
- Verification: **35 tests passed in 25.96s**; user also confirmed the focused
  **3 tests passed in 13.37s**.
- These checks used synthetic data, not trained-model evaluation results.

## 6. Implemented core Grad-CAM (plan step 6)

- Added src/visualization/gradcam.py and tests/test_gradcam.py.
- Implemented target-logit gradients, spatial gradient averaging, weighted
  feature-map summation, ReLU, resizing and per-image normalization.
- Supported predicted-class and explicit targets, including frozen encoders.
- Preserved weights, existing parameter gradients and module modes; cleaned up hooks.
- Checked analytically known class-specific maps, zero maps, invalid targets,
  scratch CNN, ResNet18 and ResNet50 architectures, frozen/trainable backbones.
- Verification: **13 focused tests passed in 11.76s**; user confirmed
  **13 passed in 10.50s**; full suite **48 passed in 25.90s**.
- Architecture tests used random weights and synthetic images, without downloads.

## 7. Added Grad-CAM overlays and CLI (plan steps 6 and 8)

- Added src/visualization/gradcam_image.py, tests/test_gradcam_image.py,
  and docs/gradcam_usage.md; updated src/cli.py and README links.
- Added python -m src.cli gradcam with checkpoint, image, output folder,
  optional target, ground-truth label, device and opacity arguments.
- Used saved checkpoint image size/normalization and shared RGB resize/padding.
- Saved gradcam.png, overlay.png, heatmap.npy, and explanation.json.
- Included prediction, softmax confidence, target and optional true class/correctness.
- Visually inspected a generated synthetic figure; zero maps leave the overlay unchanged.
- Verified actual synthetic checkpoint loading and prediction/preprocessing consistency.
- Verification: **3 integration tests passed in 11.59s**; full suite
  **51 passed in 29.42s**; whitespace check passed.

## 8. Received and inventoried transfer-learning files (2026-11-02; plan step 4)

- Downloaded transfer_learning_models_backup.zip to the Downloads folder
  (603,300,638 bytes) from the teammate-shared OneDrive link.
- Inspected all 21 archive entries and read the three metric summaries.
- Confirmed three run folders: transfer_resnet18_frozen_3,
  transfer_resnet18_finetune, and transfer_resnet50_finetune_4.
- Each contains best.pt, encoder_best.pt, config.yaml, summary.json,
  history.json, curves.png, and model_summary.txt.
- These summaries contain teammate-recorded results; this inventory did not
  independently recompute their metrics.

## 9. Extracted and verified the transfer checkpoints (2026-11-02; plan step 4)

- Checked extraction paths and confirmed no existing target files would be overwritten.
- Extracted all 21 files into outputs/runs/, preserving the original run names.
- Successfully loaded each best.pt through the project classifier loader.
- Verified 200 class names in matching order, image size 224, mean
  [0.485, 0.456, 0.406], and standard deviation [0.229, 0.224, 0.225].
- Verified the saved configurations use the official CUB train/test datasets,
  split seed 42, validation fraction 0.15 and no debugging subset.
- Confirmed the available PyTorch environment reports CUDA unavailable.

## 10. Loaded the official test dataset (2026-11-02; plan step 4)

- Downloaded/cached Multimodal-Fatima/CUB_test and verified all 5,794 test images.
- Read its 200-class label mapping and recorded dataset metadata in
  outputs/transfer_evaluation/dataset_info.json.
- Confirmed all three checkpoints use the same class ordering as the test set.

## 11. Implemented reproducible transfer evaluation and gallery workflow (plan steps 4-8)

- Added src/evaluation/transfer.py to evaluate the three checkpoints with saved
  preprocessing, no augmentation, full test coverage and FP32 inference.
- Added deterministic selection of distinct true species for correct/wrong examples.
- Reused loaded models for Grad-CAM through explain_loaded_image(), avoiding
  repeated checkpoint loading while producing predicted/true-class explanations.
- Added two example-selection tests in tests/test_transfer_evaluation.py.
- Verification: 53 tests passed in 38.60s. The dependency multiprocess emitted
  a resource-tracker cleanup warning after successful test completion; exit code 0.
- Moved dataset loading to a lazy import so importing selection helpers does not
  initialize the external dataset library unnecessarily.

## 12. Evaluated frozen ResNet18 and generated real explanations (plan steps 4, 5 and 7)

- Independently evaluated all 5,794 official test images using FP32 CPU inference.
- Measured accuracy 56.4377%, macro precision 57.5473%, macro recall 56.8259%,
  macro F1 56.5601%, and top-5 accuracy 83.8799%.
- Saved predictions, metric JSON, count/normalized confusion matrices and plots
  under outputs/transfer_evaluation/transfer_resnet18_frozen_3/.
- Generated five correct and five wrong examples across distinct true classes;
  wrong examples have both predicted-class and true-class heatmaps (15 figures).
- Visually inspected real examples: correct image 32 highlights the bird's chest
  and neck; wrong image 62 highlights a bottom-right background/padding region.
  Image 3 has an all-zero positive-evidence map, explicitly labeled as such.
- Preserved zero maps instead of replacing them with more attractive examples.
- Original summary accuracy was 56.4032%; the new result differs by approximately
  0.0345 percentage points. Original run used mixed precision; this evaluation uses FP32.
- Focused regression after the loaded-model reuse change: 5 tests passed in 12.85s.

## 13. Evaluated fine-tuned ResNet18 (plan steps 4, 5 and 7)

- Independently evaluated all 5,794 official test images using saved preprocessing
  and FP32 CPU inference.
- Measured accuracy 71.8157%, macro precision 72.6073%, macro recall 72.0112%,
  macro F1 71.8721%, and top-5 accuracy 91.4912%.
- Saved metrics, predictions and confusion exports under
  outputs/transfer_evaluation/transfer_resnet18_finetune/.
- Generated 15 labeled explanation figures: five correct predicted-class maps
  and five wrong examples with predicted-class and true-class maps.
- Original summary accuracy was 71.8329%; the recomputed accuracy differs by
  approximately -0.0173 percentage points under this FP32 evaluation.

## 14. Evaluated fine-tuned ResNet50 (plan steps 4, 5 and 7)

- Independently evaluated all 5,794 official test images with saved preprocessing
  and FP32 CPU inference.
- Measured accuracy 75.7163%, macro precision 77.3717%, macro recall 75.8367%,
  macro F1 75.7095%, and top-5 accuracy 92.6130%.
- Recomputed metrics match the original ResNet50 summary exactly.
- Saved predictions, metrics, confusion matrices/plots, and 15 labeled Grad-CAM
  figures under outputs/transfer_evaluation/transfer_resnet50_finetune_4/.
- Visually inspected correct image 32: strongest evidence overlaps the bill/neck.
  Wrong image 30 peaks in lower background/padding for both predicted and true
  target classes, with low prediction confidence (13.3%).
- Completed all three transfer-model evaluations and 45 target-specific figures:
  5 correct and 5 wrong examples per model, with two targets for each wrong image.

## 15. Built the transfer comparison and analysis report (plan steps 5, 7 and 8)

- Added src/evaluation/transfer_report.py and executed it on all completed outputs.
- Saved the three-model comparison table in outputs/transfer_evaluation/transfer_results.csv,
  a comparison chart, and a browsable index.html with all model heatmaps.
- Wrote docs/transfer_evaluation_results.md with protocol, metrics, top confusion
  pairs, inspected-example interpretation, full gallery, limitations and reproduction commands.
- Clearly distinguished independently recomputed test scores from the original
  training/validation summaries; recorded precision-related differences.
- Kept zero positive-evidence maps in the gallery and documented selection bias:
  first distinct-species examples in dataset order, rather than a random sample.
- Linked the completed report from README.md.

## 16. Verified the completed transfer outputs (plan steps 3 and 8)

- Cross-checked accuracy, macro precision/recall/F1 and confusion counts against
  scikit-learn for each of the three saved prediction sets; all matched within
  numerical tolerance.
- Confirmed 5,794 predictions per model, complete sequential test indices,
  matching true-label arrays and 5,794 total confusion counts per model.
- Saved verification evidence in outputs/transfer_evaluation/verification.json.
- Verified all 45 gallery figure paths, finite 224x224 heatmaps in [0,1],
  target labels and correct/wrong flags, and every local image/link in index.html.
- Visually inspected the comparison chart and selected real Grad-CAM figures
  from all three configurations.
- Final full code test run: 53 passed in 43.04s.
- The evaluation process exited successfully (code 0). The external multiprocess
  library emitted a shutdown cleanup warning after all results were saved;
  independent artifact checks verified the completed outputs.

## 17. Enabled GPU support for scratch-CNN training (2026-11-02; plan step 1)

- User verified NVIDIA GeForce RTX 2060 with 6 GB VRAM and driver 555.97.
- Replaced CPU-only PyTorch with PyTorch 2.6.0+cu124 and matching torchvision
  0.21.0 using the official CUDA 12.4 package index.
- User verified CUDA available: True and GPU name NVIDIA GeForce RTX 2060.
- Full project test suite after the environment change: 53 passed in 25.73s.
- This changes the local runtime from the repository's torch==2.14.1 pin;
  the requirements file has not been edited. Reinstalling that file as-is
  would replace this GPU setup. Previous transfer metrics were computed in
  the earlier CPU environment and are preserved with their original protocol.

## 18. Completed the scratch-CNN GPU smoke test (2026-11-02)

- User ran the smoke configuration with train.device=cuda and data.num_workers=0.
- Downloaded and prepared the official training dataset (5,994 images).
- Completed two epochs with the small 110,592-parameter model and 200-image
  training subset. Epoch logs reported approximately 9 and 8 seconds.
- Run output: outputs/runs/smoke_3/. Best epoch: first epoch (saved index 0).
- Training/evaluation summary was saved successfully; reported training duration
  was approximately 0.293 minutes, excluding initial dataset download/setup.
- The small validation/test subsets each reported 1.52% accuracy. This is a
  pipeline check only, not a final baseline or a comparison with the transfer models.
- A multiprocess resource-tracker cleanup warning appeared after the completed
  summary. It did not prevent saving the run outputs.

## 19. Verified saved progress from the interrupted full scratch run

- Inspected actual last.pt files after the user reported a cuDNN execution error.
- Confirmed outputs/runs/scratch_residual_gpu_2/last.pt loads successfully on CPU
  and contains 19 completed epochs, optimizer/scheduler state and training history.
- Confirmed its validation-selected best checkpoint is from epoch 17, with
  validation accuracy 17.00%. This is partial training, not a finished baseline.
- Distinguished it from scratch_residual_gpu/ (7 saved epochs) and the newly
  created scratch_residual_gpu_3/ folder, which had no saved epoch at inspection.

## 20. Verified the completed scratch CNN training (2026-11-03)

- Confirmed the completed run is `outputs/runs/scratch_residual_gpu/`.
- Verified 60 completed epochs and the saved validation-selected checkpoint at
  epoch 57, with 41.75% validation accuracy.

## 21. Verified scratch test evaluation and Grad-CAM outputs

- Verified evaluation on 5,794 official CUB test images. The test metadata hash
  matches the transfer evaluations.
- Recorded 41.34% top-1 accuracy, 70.07% top-5 accuracy, 42.25% macro precision,
  41.57% macro recall, and 41.34% macro F1.
- Confirmed saved predictions, confusion matrices, and 15 Grad-CAM figures
  covering five correct and five incorrect predictions.
- Inspected image 0 and both target maps for image 30 and added observations to
  the project report.

## 22. Completed the four-model comparison in the project report

- Added test macro precision and recall for the scratch CNN and all three
  transfer models using their saved evaluation metrics.
- Linked the scratch gallery examples used in the error analysis.

## 23. Built and checked the Milestone 1 PDF (2026-11-03)

- Consolidated the 13 rubric topics into a nine-page classification report.
- Embedded saved EDA plots, MLflow evidence, test results, confusion and Grad-CAM figures.
- Distinguished completed tuning trials from scratch configurations with no completed results.
- Added exact setup, training, evaluation, prediction and Grad-CAM commands to the README.
- Rendered and visually inspected all nine pages.
- Saved the deliverable as `output/pdf/milestone_1_classification_report.pdf`.

## 24. Revised the report cover and team attribution

- Added the course title, course codes, faculty logo, and instructor names from
  the project brief to a new cover page.
- Updated the contribution table with the team names and assigned work.
- Removed the standalone References and Reproduction sections from the PDF.
- Updated the README to name MLflow and link the milestone PDF.
