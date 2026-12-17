# Final repository cleanup review

**Review state.** Local branch `rawan/final-repository-cleanup` started at PR #24 merge `053a854b3d7c444aa841f3d06e960ba42c96f983`. Before any removal, Git reported that exact SHA for [the remote archive](https://github.com/RawanHanyy/deep-learning-from-pixels-to-language/tree/archive/rawan-resnet18-colorization) and [main](https://github.com/RawanHanyy/deep-learning-from-pixels-to-language/tree/main). The archive captures all tracked files at the original paths. Ignored experiments and databases stay on the original machine. No cleanup commit, push or merge has been made.

**Selected model.** ResNet50 V4, epoch 12, validation MAE 0.03421145, pooled PSNR 23.8877 dB and SSIM 0.94589. See the [controlled report](rawan_resnet50_colorization_report_section.md), [benchmark with figures](../reports/colorization_resnet50_validation_benchmark.md) and [team handoff](team_integration_changes.md). No training, hyperparameter search, full benchmark or official data access occurred during cleanup.

## Structure and Git summary

Of 207 tracked files, 154 are unchanged. The tracked diff covers 53 paths, 376 insertions and 5,431 deletions. There are 15 modifications and 38 removals from the working tree. These removals comprise 21 archived items, five placeholders and 12 redundant copies. The other two consolidation paths hold the canonical parser and legacy wrapper. The two new review documents are `docs/team_integration_changes.md` and `docs/rawan_final_repository_cleanup_results.md`. They are untracked and excluded from those diff counts. The proposed submission has 171 files.

| Location | Contents after cleanup |
|---|---|
| Root | README, Git policies and core requirements |
| `configs/`, `scripts/` | 19 recipes and six reproduction or diagnostic scripts |
| `notebooks/` | Nine executed colorization notebooks under `colorization/resnet50/` plus three classification and EDA notebooks |
| `src/`, `tests/` | Shared data, models, training, CLI, evaluation, visualization and 20 root test/support files |
| `phase2_evaluation_basmala/` | Guide, optional dependencies, both launchers and CLI compatibility wrapper |
| `docs/`, `reports/` | Published results, 15 corrected colorization figures, historical context, submission guidance and team attribution |
| `output/`, `outputs/` | Milestone 1 PDF, shared split and EDA destination marker. Local generated artifacts remain ignored. |

## Dependencies and behavior checks

Previously the root entry point imported the nested parser, whose handlers resolved root modules from the project root. Now the root parser imports the root evaluators directly. The nested CLI re-exports its public handlers. The canonical parser matches the previous nested Git blob. No root metrics, report algorithms, checkpoint loaders, training code, search code or tests changed. A first check from within the old toolkit exposed a circular import. The wrapper now clears the two temporary namespace packages in that launch mode. The repeated checks passed.

| Check | Result |
|---|---|
| Parser and dispatch | Before and after, identical help hashes, handler names and parsed sample arguments for caption, colorization and report. Both evaluators rejected omitted splits. The main CLI help hash was unchanged. |
| Invocation paths | Identical help for all three subcommands via root module, legacy module, direct legacy script and module launched inside the toolkit. Run actual evaluations from the repository root for relative paths. |
| Report and protection | Both APIs regenerated the numerical section from the saved JSON in isolated temporary directories. SHA-256 `c0e3ac3ad69b92f7652f0d11a26dde3e102a9808e007815d86904187379c40b5` before and after. Both refused replacement. Regression fixtures checked fresh benchmark output and image protection. The published report also contains figures and attribution. |
| Inference | On saved validation image 1642 all four ResNet18 and four ResNet50 CPU outputs had identical before/after tensor hashes and finite RGB shape [1,224,224,3]. All corrected parameters and buffers matched the saved states. V3 BatchNorm and V4 input-derived lightness passed fixture checks. |
| Imports and configuration | Parsed Python modules and YAML mappings, imported root evaluation modules and resolved all four full recipes with dry runs only. Parsed the README task examples. No live classification or caption training. |
| Launchers | PowerShell parser and Git Bash syntax check passed before and after. Combined caption and colorization execution remains unverified. |
| Tests | Focused 93 passed in 22.24 s. Root 149 passed and one optional skip in 30.91 s. Zero failures and no coverage loss versus Stage 5. The only skip was the missing pycocoevalcap comparison. The isolated scikit-image package was enabled. |
| Documentation | Replaced 117 links to ignored outputs with labeled local paths across seven documents. Retained published figures and linked the archival comparison. Checked repository-relative Markdown file destinations against the proposed tracked tree. External websites, fresh-machine installs and independent reproduction of historical commands remain unverified. |

Run the root tests from the activated project environment with `python -B -m pytest tests -q -rs -p no:cacheprovider`. The focused subset used the following paths with the same flags.

```text
tests/test_colorization_cli.py
tests/test_colorization_resnet50_report.py
tests/test_colorization.py
tests/test_colorization_resnet50.py
tests/test_colorization_resnet50_variants.py
tests/test_colorization_v3.py
tests/test_colorization_v4.py
tests/test_transfer_learning.py
tests/test_colorization_metrics.py
tests/test_phase2_benchmark.py
```

## Integrity evidence

The following before and after outputs matched exactly. Each group digest is SHA-256 of concatenated lowercase file SHA-256 strings in sorted path order. Groups overlap. The 12 retained notebooks exclude the nine archived notebooks and notebook caches. The 221-file check covers local colorization, runs, split and sharing inventories, excluding test-named files and test directories. The tracking group includes root and corrected MLflow databases and artifact trees. The four selected checkpoint hashes were verified against the original selection record. The corrected V4 SHA-256 is `8004025297adbc89379098470b055d070e73422182ff6a94da74c0bd68fe2200`. Dataset caches were left untouched and outside the hash scan to avoid official data.

```text
All corrected outputs (91, '85bc7be7265bf707c795dac6a3d9a7ffcc94a76d6196e0b98cd9ae355988e201')
Full + audit + comparison (47, '1c5d82144b36ba1844302732d0824f44c20ecf3f5244357508c127779470babe')
Corrected notebooks (9, '384ab595fd868f78eeebc1e26b1e0e241873ab8ab140e03ced5229fe21e76c37')
Figures (8, 'b010472f5ecd52bcf94b58b8d87ffa5a5750f3be3f9fbc316b6f932f8ae3178b')
all colorization and other local training files (221, '5655cd69ecbd6b85e116536d2746c8a716fa8b30adf24c7a357d82d98565a275')
all retained notebooks (12, '411bdd8f3ec56e06152866bf498501cc33bbbcef4a2310069441907c581e5cf8')
tracking files (68, 'ffd446c4f2fc47c13996587fd499999ecf0eb037643433353b39ac4ba6e4c441')
Selected v4 0.03421144992491463
MLflow [('FINISHED', 8)]
executed cells 52
outputs/evaluation/rawan_resnet50_stage5 (41, 'bb3479b4e2a63df2e0dc825ec5672af7dbbaf01074b0786df6af1c8617661acd')
reports/figures/colorization_resnet50_stage5 (7, '05bc4692d77f992a8d9b294a89dddade069f7d2f59ce26d314cf4fb986960c2b')
```

## Before submission

1. Review the changes and team handoff before authorizing publication. Preserve the archive and full Git history.
2. Confirm caption inference, evaluation, external comparison, tracking and frozen encoder evidence with Mariam. Complete the team’s final evaluation only when approved. Phase 1 training and evaluation construct the official loader even with validation selected. Do not run them during a validation-only demonstration.
3. Verify the environment and artifact paths on the delivery machine. Supply and test the authorized Google Drive link to all models. No link or caption scores have been assumed.
4. Finalize the PDF with original failures, selection criteria, experiment tracking, Phase 1 tuning comparison, benchmarks, limitations and credited contributions. Record the end-to-end demonstration and prepare `TeamXX.zip` for LMS submission. Phase 2 optimization is optional.

## Complete file inventory

All paths below are relative to the original repository. The reasons describe the decisions for each approved category. The [archived tree](https://github.com/RawanHanyy/deep-learning-from-pixels-to-language/tree/archive/rawan-resnet18-colorization) retains superseded work.

### ARCHIVE · 21

| File | Reason |
|---|---|
| `configs/colorization_baseline.yaml` | Placeholder REPLACE_WITH_YOUR_RUN encoder. Unsupported as a corrected recipe. |
| `configs/colorization_v4.yaml` | Historical missing encoder location and file-valued output directory. Preserve legacy loader compatibility. |
| `docs/rawan_colorization_audit.md` | Legacy quality findings and failures. |
| `docs/rawan_colorization_report_section.md` | Original results and selection rationale. Link directly from the active historical comparison. |
| `docs/rawan_colorization_setup.md` | Earlier RGB setup and paths. |
| `docs/rawan_colorization_v3_setup.md` | Legacy fine-tuning instructions. |
| `docs/rawan_colorization_v4_setup.md` | Legacy Lab instructions and paths. |
| `notebooks/colorization/01_rawan_colorization.ipynb` | Original ResNet18 V1 training. Preserve the original notebook with outputs in 10 of 10 code cells. |
| `notebooks/colorization/02_rawan_colorization_v1_quality_audit.ipynb` | Original ResNet18 V1 audit. Preserve the original notebook with outputs in 4 of 4 code cells. |
| `notebooks/colorization/03_rawan_colorization_v2.ipynb` | Original ResNet18 V2 training. Preserve the original notebook with outputs in 8 of 9 code cells. |
| `notebooks/colorization/04_rawan_colorization_v2_quality_audit.ipynb` | Original ResNet18 V2 audit. Preserve the original notebook with outputs in 4 of 4 code cells. |
| `notebooks/colorization/05_rawan_colorization_v3.ipynb` | Original ResNet18 V3 training. Preserve the original notebook with outputs in 5 of 6 code cells. |
| `notebooks/colorization/06_rawan_colorization_v3_quality_audit.ipynb` | Original ResNet18 V3 audit. Preserve the original notebook with outputs in 4 of 4 code cells. |
| `notebooks/colorization/07_rawan_colorization_v4.ipynb` | Original ResNet18 V4 training. Preserve the original notebook with outputs in 5 of 5 code cells. |
| `notebooks/colorization/08_rawan_colorization_v4_quality_audit.ipynb` | Original ResNet18 V4 audit. Preserve the original notebook with outputs in 3 of 3 code cells. |
| `notebooks/colorization/09_rawan_colorization_v1_v2_v3_v4_comparison.ipynb` | Original ResNet18 V1–V4 comparison. Preserve the original notebook with outputs in 7 of 7 code cells. |
| `reports/figures/colorization/01_validation_mae_curves.png` | Original ResNet18 validation mae curves. Keep available through the archive. |
| `reports/figures/colorization/02_validation_psnr_curves.png` | Original ResNet18 validation psnr curves. Keep available through the archive. |
| `reports/figures/colorization/03_training_rgb_mae_curves.png` | Original ResNet18 training rgb mae curves. Keep available through the archive. |
| `reports/figures/colorization/04_final_model_comparison.png` | Original ResNet18 final model comparison. Keep available through the archive. |
| `scripts/backfill_colorization_mlflow.py` | Retrospective importer hardcodes four transfer18 runs. Archive the tool with its instructions, leave all databases intact. |

### REMOVE · 5

| File | Reason |
|---|---|
| `configs/.gitkeep` | Zero-byte placeholder. Other tracked files already keep this directory in Git. |
| `notebooks/eda/.gitkeep` | Zero-byte placeholder. Other tracked files already keep this directory in Git. |
| `phase2_evaluation_basmala/reports/phase2_evaluation_section.md` | Identical empty report heading. No results. Preserve the real Stage 5 report. |
| `reports/.gitkeep` | Zero-byte placeholder. Other tracked files already keep this directory in Git. |
| `reports/phase2_evaluation_section.md` | Heading only. It blocks the fresh-file report command. Update template and retire both copies together. |

### CONSOLIDATE · 14

| File | Reason |
|---|---|
| `phase2_evaluation_basmala/reports/basmala_evaluation_template.md` | Byte-identical to `reports/basmala_evaluation_template.md`. Retain the root copy, remove this duplicate after checking callers. |
| `phase2_evaluation_basmala/src/evaluation/caption_benchmark.py` | Byte-identical to `src/evaluation/caption_benchmark.py`. Retain the root copy, remove this duplicate after checking callers. |
| `phase2_evaluation_basmala/src/evaluation/caption_metrics.py` | Byte-identical to `src/evaluation/caption_metrics.py`. Retain the root copy, remove this duplicate after checking callers. |
| `phase2_evaluation_basmala/src/evaluation/caption_open_baselines.py` | Byte-identical to `src/evaluation/caption_open_baselines.py`. Retain the root copy, remove this duplicate after checking callers. |
| `phase2_evaluation_basmala/src/evaluation/caption_runtime.py` | Byte-identical to `src/evaluation/caption_runtime.py`. Retain the root copy, remove this duplicate after checking callers. |
| `phase2_evaluation_basmala/src/evaluation/colorization_benchmark.py` | Old RGB-only loader and unrestricted fallback. Keep Stage 5 root RGB/Lab benchmark and all original metric definitions. Check external callers before retiring. |
| `phase2_evaluation_basmala/src/evaluation/colorization_metrics.py` | Byte-identical to `src/evaluation/colorization_metrics.py`. Retain the root copy, remove this duplicate after checking callers. |
| `phase2_evaluation_basmala/src/evaluation/colorization_open_baselines.py` | Byte-identical to `src/evaluation/colorization_open_baselines.py`. Retain the root copy, remove this duplicate after checking callers. |
| `phase2_evaluation_basmala/src/evaluation/phase2_cli.py` | Live parser and dispatch. Move implementation to the root first, then make this a compatibility re-export for existing imports. Keep Basmala attribution. |
| `phase2_evaluation_basmala/src/evaluation/phase2_report.py` | Superseded report formatting. Retain root caption section and distinct pooled and per-image PSNR. Check a saved report before retiring this copy. |
| `phase2_evaluation_basmala/tests/test_caption_metrics.py` | Byte-identical to `tests/test_caption_metrics.py`. Retain the root copy, remove this duplicate after checking callers. |
| `phase2_evaluation_basmala/tests/test_colorization_metrics.py` | Byte-identical to `tests/test_colorization_metrics.py`. Retain the root copy, remove this duplicate after checking callers. |
| `phase2_evaluation_basmala/tests/test_phase2_benchmark.py` | Byte-identical to `tests/test_phase2_benchmark.py`. Retain the root copy, remove this duplicate after checking callers. |
| `src/evaluation/phase2_cli.py` | Replace the root forwarding import with the nested parser and its existing public functions in one change. Avoid circular imports. |

### UPDATE · 13

| File | Reason |
|---|---|
| `README.md` | Add one task index with environment, artifact paths, train, predict and validation commands. Link corrected notebooks, locked V4 and archived history. Separate historical CUDA setup. |
| `docs/rawan_resnet50_migration_plan.md` | Preserve the original assessment with a historical status banner and direct archive references for old notebook, recipe, report and import paths. |
| `docs/rawan_resnet50_stage2_v1_results.md` | Fix 3 local-only Markdown targets in the original. Identify smoke evidence and link the completed series. |
| `docs/rawan_resnet50_stage3_results.md` | Fix 4 local-only Markdown targets in the original. Label the pending decision as historical and link the full run. |
| `docs/rawan_resnet50_stage4_full_results.md` | Fix 31 local-only Markdown targets in the original. Preserve the original numbers and link tracked figures. Document separate weights. |
| `docs/rawan_resnet50_stage5_integration_results.md` | Retain measured results and original integration authorship. Annotate later parser consolidation and point to historical files on the archive branch. |
| `docs/rawan_resnet50_team_handoff.md` | Fix 13 local-only Markdown targets in the original. Replace the V4-only, RGB-only and missing-root-CLI claims with Stage 5 status. |
| `docs/transfer_evaluation_results.md` | Fix 49 local-only Markdown targets in the original. Keep Phase 1 evidence. Mark unavailable generated assets local-only or use verified tracked equivalents. |
| `phase2_evaluation_basmala/docs/basmala_evaluation_guide.md` | Describe the canonical root modules, retain authorship and clarify that tuning is optional. |
| `phase2_evaluation_basmala/requirements_eval_optional.txt` | Keep optional caption dependencies. Point to the root scikit-image pin to avoid conflicting installation guidance. |
| `reports/basmala_evaluation_template.md` | Keep the team report outline. Remove assumptions of tuned runs, point to measured results and require a fresh generated report destination. |
| `reports/project_report.md` | Fix 2 local-only Markdown targets in the original. Keep Phase 1 evidence. Mark unavailable generated assets local-only or use verified tracked equivalents. |
| `reports/scratch_gradcam_gallery.md` | Fix 15 local-only Markdown targets in the original. Keep Phase 1 evidence. Mark unavailable generated assets local-only or use verified tracked equivalents. |

### KEEP · 154

| File | Reason |
|---|---|
| `.gitattributes` | Git tracking, file handling or artifact exclusion policy. |
| `.gitignore` | Git tracking, file handling or artifact exclusion policy. |
| `configs/caption_baseline.yaml` | Preserve captioning encoder, split and decoder settings. |
| `configs/cls_scratch_plain.yaml` | Preserve Phase 1 cls scratch plain settings for reproducibility. |
| `configs/cls_scratch_residual.yaml` | Preserve Phase 1 cls scratch residual settings for reproducibility. |
| `configs/cls_scratch_residual_conservative.yaml` | Preserve Phase 1 cls scratch residual conservative settings for reproducibility. |
| `configs/cls_scratch_residual_deep.yaml` | Preserve Phase 1 cls scratch residual deep settings for reproducibility. |
| `configs/cls_scratch_residual_light.yaml` | Preserve Phase 1 cls scratch residual light settings for reproducibility. |
| `configs/cls_scratch_residual_noaug.yaml` | Preserve Phase 1 cls scratch residual noaug settings for reproducibility. |
| `configs/cls_scratch_smoke.yaml` | Preserve Phase 1 cls scratch smoke settings for reproducibility. |
| `configs/cls_transfer_resnet18_finetune.yaml` | Preserve Phase 1 cls transfer resnet18 finetune settings for reproducibility. |
| `configs/cls_transfer_resnet18_frozen.yaml` | Preserve Phase 1 cls transfer resnet18 frozen settings for reproducibility. |
| `configs/cls_transfer_resnet50_finetune.yaml` | Preserve Phase 1 cls transfer resnet50 finetune settings for reproducibility. |
| `configs/colorization_resnet50_v1.yaml` | Active controlled recipe V1 checked by the CLI and runner. |
| `configs/colorization_resnet50_v2.yaml` | Active controlled recipe V2 checked by the CLI and runner. |
| `configs/colorization_resnet50_v3.yaml` | Active controlled recipe V3 checked by the CLI and runner. |
| `configs/colorization_resnet50_v4.yaml` | Active controlled recipe V4 checked by the CLI and runner. |
| `configs/search_space_scratch.yaml` | Preserve Phase 1 search space scratch settings for reproducibility. |
| `configs/search_space_scratch_grid.yaml` | Preserve Phase 1 search space scratch grid settings for reproducibility. |
| `configs/search_space_transfer.yaml` | Preserve Phase 1 search space transfer settings for reproducibility. |
| `configs/search_space_transfer_random.yaml` | Preserve Phase 1 search space transfer random settings for reproducibility. |
| `docs/evaluation_explainability_progress.md` | Preserve evaluation explainability progress as project evidence. |
| `docs/figures/mlflow_grid_search.png` | Preserve mlflow grid search as project evidence. |
| `docs/figures/mlflow_random_search.png` | Preserve mlflow random search as project evidence. |
| `docs/gradcam_usage.md` | Preserve gradcam usage as project evidence. |
| `docs/rawan_resnet50_colorization_report_section.md` | Preserve rawan resnet50 colorization report section as project evidence. |
| `docs/scratch_cnn_report_section.md` | Preserve scratch cnn report section as project evidence. |
| `docs/transfer_learning_guide.md` | Preserve transfer learning guide as project evidence. |
| `docs/transfer_learning_report_section.md` | Preserve transfer learning report section as project evidence. |
| `notebooks/colab_run_scratch.ipynb` | Preserve Phase 1 colab run scratch evidence. Outside the historical colorization scope. |
| `notebooks/colorization/resnet50/01_rawan_colorization.ipynb` | Corrected V1 training. Preserve all 5 executed code cells and outputs without resaving. |
| `notebooks/colorization/resnet50/02_rawan_colorization_v1_quality_audit.ipynb` | Corrected V1 audit. Preserve all 6 executed code cells and outputs without resaving. |
| `notebooks/colorization/resnet50/03_rawan_colorization_v2.ipynb` | Corrected V2 training. Preserve all 5 executed code cells and outputs without resaving. |
| `notebooks/colorization/resnet50/04_rawan_colorization_v2_quality_audit.ipynb` | Corrected V2 audit. Preserve all 6 executed code cells and outputs without resaving. |
| `notebooks/colorization/resnet50/05_rawan_colorization_v3.ipynb` | Corrected V3 training. Preserve all 5 executed code cells and outputs without resaving. |
| `notebooks/colorization/resnet50/06_rawan_colorization_v3_quality_audit.ipynb` | Corrected V3 audit. Preserve all 6 executed code cells and outputs without resaving. |
| `notebooks/colorization/resnet50/07_rawan_colorization_v4.ipynb` | Corrected V4 training. Preserve all 5 executed code cells and outputs without resaving. |
| `notebooks/colorization/resnet50/08_rawan_colorization_v4_quality_audit.ipynb` | Corrected V4 audit. Preserve all 6 executed code cells and outputs without resaving. |
| `notebooks/colorization/resnet50/09_rawan_colorization_v1_v2_v3_v4_comparison.ipynb` | Corrected V1–V4 comparison. Preserve all 8 executed code cells and outputs without resaving. |
| `notebooks/eda/Final-eda.ipynb` | Preserve Phase 1 Final-eda evidence. Outside the historical colorization scope. |
| `notebooks/eda/eda-phase1.ipynb` | Preserve Phase 1 eda-phase1 evidence. Outside the historical colorization scope. |
| `output/pdf/milestone_1_classification_report_with_contents.pdf` | Published Milestone 1 classification PDF linked from README. |
| `outputs/eda/.gitkeep` | Preserves the tracked EDA destination under ignore rules. |
| `outputs/splits/split_seed42_val0.15.json` | Shared train/validation index contract. |
| `phase2_evaluation_basmala/scripts/run_phase2_evaluation.ps1` | Existing combined launcher. Preserve its path, explicit split and fresh-output guard. Check syntax and root CLI references after consolidation. |
| `phase2_evaluation_basmala/scripts/run_phase2_evaluation.sh` | Existing combined launcher. Preserve its path, explicit split and fresh-output guard. Check syntax and root CLI references after consolidation. |
| `reports/colorization_resnet50_validation_benchmark.md` | Preserve colorization resnet50 validation benchmark as project evidence. |
| `reports/figures/colorization_resnet50/same_images_v1_v2_v3_v4.png` | Published Stage 4 controlled run evidence for same images v1 v2 v3 v4. Preserve bytes and links. |
| `reports/figures/colorization_resnet50/v1_curves.png` | Published Stage 4 controlled run evidence for v1 curves. Preserve bytes and links. |
| `reports/figures/colorization_resnet50/v2_curves.png` | Published Stage 4 controlled run evidence for v2 curves. Preserve bytes and links. |
| `reports/figures/colorization_resnet50/v3_curves.png` | Published Stage 4 controlled run evidence for v3 curves. Preserve bytes and links. |
| `reports/figures/colorization_resnet50/v4_curves.png` | Published Stage 4 controlled run evidence for v4 curves. Preserve bytes and links. |
| `reports/figures/colorization_resnet50/v4_error_and_color_analysis.png` | Published Stage 4 controlled run evidence for v4 error and color analysis. Preserve bytes and links. |
| `reports/figures/colorization_resnet50/v4_largest_errors.png` | Published Stage 4 controlled run evidence for v4 largest errors. Preserve bytes and links. |
| `reports/figures/colorization_resnet50/validation_comparison.png` | Published Stage 4 controlled run evidence for validation comparison. Preserve bytes and links. |
| `reports/figures/colorization_resnet50_stage5/colorization_gallery_best.png` | Published Stage 5 benchmark evidence for colorization gallery best. Preserve bytes and links. |
| `reports/figures/colorization_resnet50_stage5/colorization_gallery_largest_ab_error.png` | Published Stage 5 benchmark evidence for colorization gallery largest ab error. Preserve bytes and links. |
| `reports/figures/colorization_resnet50_stage5/colorization_gallery_washed_out.png` | Published Stage 5 benchmark evidence for colorization gallery washed out. Preserve bytes and links. |
| `reports/figures/colorization_resnet50_stage5/colorization_gallery_wrong_hue.png` | Published Stage 5 benchmark evidence for colorization gallery wrong hue. Preserve bytes and links. |
| `reports/figures/colorization_resnet50_stage5/colorization_metrics.png` | Published Stage 5 benchmark evidence for colorization metrics. Preserve bytes and links. |
| `reports/figures/colorization_resnet50_stage5/colorization_training_curves.png` | Published Stage 5 benchmark evidence for colorization training curves. Preserve bytes and links. |
| `reports/figures/colorization_resnet50_stage5/colorization_vs_grey.png` | Published Stage 5 benchmark evidence for colorization vs grey. Preserve bytes and links. |
| `requirements.txt` | Canonical environment and verified scikit-image pin. |
| `scripts/check_caption_encoder.py` | Reproduction or contract check for check caption encoder. Retain without executing it. |
| `scripts/check_data_contract.py` | Reproduction or contract check for check data contract. Retain without executing it. |
| `scripts/probe_colorization_resnet50.py` | Reproduction or contract check for probe colorization resnet50. Retain without executing it. |
| `scripts/probe_colorization_resnet50_v1.py` | Reproduction or contract check for probe colorization resnet50 v1. Retain without executing it. |
| `scripts/run_resnet50_series.py` | Reproduction or contract check for run resnet50 series. Retain without executing it. |
| `scripts/run_scratch_experiments.sh` | Reproduction or contract check for run scratch experiments. Retain without executing it. |
| `src/__init__.py` | Package boundary or exports. Empty Python initializers can affect imports and discovery. |
| `src/cli.py` | Rana’s command dispatch and Rawan’s V1–V4 integration. Keep all task registrations. Public API includes build_parser, main. |
| `src/data/__init__.py` | Package boundary or exports. Empty Python initializers can affect imports and discovery. |
| `src/data/caption_batches.py` | Retain root data implementation for caption batches. Public API includes CaptionExampleDataset, collate_caption_batch. |
| `src/data/caption_processing.py` | Retain root data implementation for caption processing. Public API includes extract_captions, build_caption_table. |
| `src/data/caption_vocab.py` | Retain root data implementation for caption vocab. Public API includes tokenize, CaptionVocabulary. |
| `src/data/colorization.py` | Shared paired grayscale/RGB preprocessing and loaders. Public API includes prepare_colorization_sample, CUBColorizationDataset. |
| `src/data/datasets.py` | Retain root data implementation for datasets. Public API includes CUBCaptionDataset. |
| `src/data/eda/__init__.py` | Package boundary or exports. Empty Python initializers can affect imports and discovery. |
| `src/data/image_processing.py` | Retain root data implementation for image processing. Public API includes AugmentationConfig, to_pil_image. |
| `src/evaluation/__init__.py` | Package boundary or exports. Empty Python initializers can affect imports and discovery. |
| `src/evaluation/caption_benchmark.py` | Retain root evaluation implementation for caption benchmark. Public API includes load_predictions, assert_same_images. |
| `src/evaluation/caption_inference.py` | Retain root evaluation implementation for caption inference. Public API includes predict_validation_image, predict_local_image. |
| `src/evaluation/caption_metrics.py` | Retain root evaluation implementation for caption metrics. Public API includes ngram_counts, prepare. |
| `src/evaluation/caption_open_baselines.py` | Retain root evaluation implementation for caption open baselines. Public API includes blip_captions. |
| `src/evaluation/caption_runtime.py` | Retain root evaluation implementation for caption runtime. Public API includes load_train_captions, encode_images. |
| `src/evaluation/caption_test.py` | Retain root evaluation implementation for caption test. Public API includes load_saved_models, load_cleaned_test_data. |
| `src/evaluation/colorization_audit.py` | V1–V3 CLI validation audit and common audit helpers. Public API includes psnr_from_mse, per_image_metrics. |
| `src/evaluation/colorization_benchmark.py` | Retain root evaluation implementation for colorization benchmark. Public API includes evaluate_systems, choose_failures. |
| `src/evaluation/colorization_checkpoint.py` | Retain root evaluation implementation for colorization checkpoint. Public API includes repo_path, checkpoint_version. |
| `src/evaluation/colorization_inference.py` | Retain root evaluation implementation for colorization inference. Public API includes predict_colorization_image. |
| `src/evaluation/colorization_metrics.py` | Retain root evaluation implementation for colorization metrics. Public API includes rgb_to_lab, lab_to_rgb. |
| `src/evaluation/colorization_open_baselines.py` | Retain root evaluation implementation for colorization open baselines. Public API includes make_zhang_predictor. |
| `src/evaluation/colorization_resnet50_comparison.py` | Retain root evaluation implementation for colorization resnet50 comparison. Public API includes full_inputs, paired_vs_v1. |
| `src/evaluation/colorization_resnet50_report.py` | Retain root evaluation implementation for colorization resnet50 report. Public API includes read_history, learning_curves. |
| `src/evaluation/colorization_v4_audit.py` | RGBAdapter and V4 validation audit required by corrected inference. Public API includes RGBAdapter, run_v4_validation_audit. |
| `src/evaluation/inference.py` | Retain root evaluation implementation for inference. Public API includes predict_image. |
| `src/evaluation/metrics.py` | Retain root evaluation implementation for metrics. Public API includes confusion_matrix, macro_precision_recall_f1. |
| `src/evaluation/phase2_report.py` | Retain root evaluation implementation for phase2 report. Public API includes caption_section, colorization_section. |
| `src/evaluation/predictions.py` | Retain root evaluation implementation for predictions. Public API includes collect_predictions, topk_accuracy. |
| `src/evaluation/transfer.py` | Retain root evaluation implementation for transfer. Public API includes EvaluationImages, select_examples. |
| `src/evaluation/transfer_report.py` | Retain root evaluation implementation for transfer report. Public API includes build_report. |
| `src/models/__init__.py` | Package boundary or exports. Empty Python initializers can affect imports and discovery. |
| `src/models/base.py` | Retain root models implementation for base. Public API includes BaseEncoder. |
| `src/models/caption_decoder.py` | Retain root models implementation for caption decoder. Public API includes CaptionDecoder. |
| `src/models/checkpoint.py` | Shared restricted encoder loading for transferred models. Public API includes save_encoder, load_encoder. |
| `src/models/classifier.py` | Retain root models implementation for classifier. Public API includes ClassificationHead, Classifier. |
| `src/models/colorization.py` | Active RGB builder and DecodeBlock used by Lab. Public API includes DecodeBlock, ColorizationUNet. |
| `src/models/colorization_lab.py` | Selected V4 requires the Lab head and grayscale-derived RGB reconstruction. Public API includes rgb_to_lab, lab_to_rgb. |
| `src/models/pretrained_resnet.py` | Retain root models implementation for pretrained resnet. Public API includes PretrainedResNetEncoder, ResNet18Encoder. |
| `src/models/registry.py` | Retain root models implementation for registry. Public API includes register_encoder, build_encoder. |
| `src/models/scratch_cnn.py` | Retain root models implementation for scratch cnn. Public API includes ConvBNAct, PlainBlock. |
| `src/models/summary.py` | Retain root models implementation for summary. Public API includes count_parameters, describe_classifier. |
| `src/training/__init__.py` | Package boundary or exports. Empty Python initializers can affect imports and discovery. |
| `src/training/captioning.py` | Retain root training implementation for captioning. Public API includes overfit_caption_batch, build_caption_data. |
| `src/training/classification.py` | Retain root training implementation for classification. Public API includes run_classification. |
| `src/training/colorization.py` | Corrected V1 calls fit_v1. Corrected runners import seed_everything and v1_loss. Public API includes seed_everything, run_colorization. |
| `src/training/colorization_preflight.py` | Retain root training implementation for colorization preflight. Public API includes report_epoch, sha256. |
| `src/training/colorization_resnet50.py` | Retain root training implementation for colorization resnet50. Public API includes config_for, build_initial. |
| `src/training/colorization_resnet50_v1.py` | Retain root training implementation for colorization resnet50 v1. Public API includes resolve_config, prepare_v1. |
| `src/training/colorization_v2.py` | Corrected V2 imports centered_channel_l1. Public API includes centered_channel_l1, seed_everything. |
| `src/training/colorization_v3.py` | Corrected V3 imports make_optimizer and rgb_loss. Preserve encoder and BatchNorm tests. Public API includes make_optimizer, rgb_loss. |
| `src/training/colorization_v4.py` | Corrected V4 uses lab_loss and CLI preserves the authorized historical runner. Public API includes lab_loss, run_colorization_v4. |
| `src/training/config.py` | Retain root training implementation for config. Public API includes load_yaml_text, read_yaml. |
| `src/training/loaders.py` | Retain root training implementation for loaders. Public API includes load_hf_datasets, build_metadata. |
| `src/training/search.py` | Retain root training implementation for search. Public API includes sample_points, run_search. |
| `src/training/tracking.py` | Retain root training implementation for tracking. Public API includes ExperimentTracker, NullTracker. |
| `src/training/trainer.py` | Retain root training implementation for trainer. Public API includes build_optimizer, build_scheduler. |
| `src/training/utils.py` | Retain root training implementation for utils. Public API includes set_seed, worker_init_fn. |
| `src/visualization/__init__.py` | Package boundary or exports. Empty Python initializers can affect imports and discovery. |
| `src/visualization/colorization.py` | Legacy notebooks use this reusable visualization API. No demonstrated benefit from removing it. Public API includes show_colorization. |
| `src/visualization/confusion.py` | Retain root visualization implementation for confusion. Public API includes save_confusion_outputs. |
| `src/visualization/curves.py` | Retain root visualization implementation for curves. Public API includes plot_history, plot_run_comparison. |
| `src/visualization/gradcam.py` | Retain root visualization implementation for gradcam. Public API includes GradCAM. |
| `src/visualization/gradcam_image.py` | Retain root visualization implementation for gradcam image. Public API includes explain_image, explain_loaded_image. |
| `tests/__init__.py` | Test package or fixture discovery infrastructure. |
| `tests/conftest.py` | Test package or fixture discovery infrastructure. |
| `tests/test_caption_metrics.py` | Root regression coverage for caption metrics. Preserve collection and fixtures. |
| `tests/test_colorization.py` | Root regression coverage for colorization. Preserve collection and fixtures. |
| `tests/test_colorization_cli.py` | Root regression coverage for colorization cli. Preserve collection and fixtures. |
| `tests/test_colorization_metrics.py` | Root regression coverage for colorization metrics. Preserve collection and fixtures. |
| `tests/test_colorization_resnet50.py` | Root regression coverage for colorization resnet50. Preserve collection and fixtures. |
| `tests/test_colorization_resnet50_report.py` | Root regression coverage for colorization resnet50 report. Preserve collection and fixtures. |
| `tests/test_colorization_resnet50_variants.py` | Root regression coverage for colorization resnet50 variants. Preserve collection and fixtures. |
| `tests/test_colorization_v3.py` | Root regression coverage for colorization v3. Preserve collection and fixtures. |
| `tests/test_colorization_v4.py` | Root regression coverage for colorization v4. Preserve collection and fixtures. |
| `tests/test_data_modules.py` | Root regression coverage for data modules. Preserve collection and fixtures. |
| `tests/test_evaluation_output.py` | Root regression coverage for evaluation output. Preserve collection and fixtures. |
| `tests/test_gradcam.py` | Root regression coverage for gradcam. Preserve collection and fixtures. |
| `tests/test_gradcam_image.py` | Root regression coverage for gradcam image. Preserve collection and fixtures. |
| `tests/test_phase2_benchmark.py` | Root regression coverage for phase2 benchmark. Preserve collection and fixtures. |
| `tests/test_pipeline.py` | Root regression coverage for pipeline. Preserve collection and fixtures. |
| `tests/test_scratch_cnn.py` | Root regression coverage for scratch cnn. Preserve collection and fixtures. |
| `tests/test_transfer_evaluation.py` | Root regression coverage for transfer evaluation. Preserve collection and fixtures. |
| `tests/test_transfer_learning.py` | Root regression coverage for transfer learning. Preserve collection and fixtures. |
