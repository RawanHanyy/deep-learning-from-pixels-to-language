# ResNet50 colorization handoff for Rana and Basmala

16 December 2026 • Rawan • Validation only

**Selected model** — V4, epoch 12, `outputs/colorization/resnet50/v4/full/v4-r50-20261216-01/best.pt`. SHA-256 `8004025297adbc89379098470b055d070e73422182ff6a94da74c0bd68fe2200`. The [validation decision](../outputs/colorization/resnet50/comparison/r50-20261216-01/validation_model_selection.json) records all four hashes. Keep this controlled comparison separate from tuning. The official test set remains unused.

## Local artifacts

Resolve paths from the repository root. The checkpoints are local files outside Git. Each sibling `audit_vN/` contains the 800 validation rows, summary, gallery selection and diagnostics. Preserve these directories.

| Version | Checkpoint | History | Manifest |
|---|---|---|---|
| V1 | [`outputs/colorization/resnet50/v1/full/v1-r50-20261216-01/best.pt`](../outputs/colorization/resnet50/v1/full/v1-r50-20261216-01/best.pt) | [`outputs/colorization/resnet50/v1/full/v1-r50-20261216-01/history.csv`](../outputs/colorization/resnet50/v1/full/v1-r50-20261216-01/history.csv) | [`outputs/colorization/resnet50/v1/full/v1-r50-20261216-01/manifest.json`](../outputs/colorization/resnet50/v1/full/v1-r50-20261216-01/manifest.json) |
| V2 | [`outputs/colorization/resnet50/v2/full/v2-r50-20261216-01/best.pt`](../outputs/colorization/resnet50/v2/full/v2-r50-20261216-01/best.pt) | [`outputs/colorization/resnet50/v2/full/v2-r50-20261216-01/history.csv`](../outputs/colorization/resnet50/v2/full/v2-r50-20261216-01/history.csv) | [`outputs/colorization/resnet50/v2/full/v2-r50-20261216-01/manifest.json`](../outputs/colorization/resnet50/v2/full/v2-r50-20261216-01/manifest.json) |
| V3 | [`outputs/colorization/resnet50/v3/full/v3-r50-20261216-01/best.pt`](../outputs/colorization/resnet50/v3/full/v3-r50-20261216-01/best.pt) | [`outputs/colorization/resnet50/v3/full/v3-r50-20261216-01/history.csv`](../outputs/colorization/resnet50/v3/full/v3-r50-20261216-01/history.csv) | [`outputs/colorization/resnet50/v3/full/v3-r50-20261216-01/manifest.json`](../outputs/colorization/resnet50/v3/full/v3-r50-20261216-01/manifest.json) |
| V4 | [`outputs/colorization/resnet50/v4/full/v4-r50-20261216-01/best.pt`](../outputs/colorization/resnet50/v4/full/v4-r50-20261216-01/best.pt) | [`outputs/colorization/resnet50/v4/full/v4-r50-20261216-01/history.csv`](../outputs/colorization/resnet50/v4/full/v4-r50-20261216-01/history.csv) | [`outputs/colorization/resnet50/v4/full/v4-r50-20261216-01/manifest.json`](../outputs/colorization/resnet50/v4/full/v4-r50-20261216-01/manifest.json) |

## Shared inference contract

- Start with the 200-class Phase 1 ResNet50 export at `outputs/runs/transfer_resnet50_finetune_4/encoder_best.pt` (SHA-256 `09fdbb8c8159a0fc708019bf135f4cbd63415fbde5c7e9f76bf421911d526c75`). Its five feature widths are 64, 256, 512, 1024 and 2048. All decoders have width 128 and four bilinear skip blocks.
- Use `outputs/splits/split_seed42_val0.15.json` and the ordered 800 validation IDs from `Multimodal-Fatima/CUB_train`, fingerprint `a25369cc2e51165b`. Use `src.data.image_processing.resize_with_padding` on RGB with Lanczos scaling, preserved aspect ratio, 224×224 centered canvas and fill (127, 127, 127). Disable augmentation for inference.
- Use `src.data.colorization.prepare_colorization_sample`. Keep RGB and grayscale in [0, 1]. Compute 0.299R + 0.587G + 0.114B, repeat on three channels, subtract (0.485, 0.456, 0.406) and divide by (0.229, 0.224, 0.225). The normalized FP32 input has shape [B, 3, 224, 224].
- V1, V2 and V3 emit sigmoid RGB in [0, 1]. V1 and V2 freeze the encoder. **V3 requires strict restoration of the entire saved model**, including the fine-tuned encoder parameters, running statistics and BatchNorm counters. Reapplying Phase 1 weights afterward destroys the learned state.
- V4 freezes the encoder. Its tanh output has shape [B, 2, 224, 224] and represents ab/128. Recover grayscale by reversing standardization and averaging the replicated channels. Convert gray to L, scale ab by 128 and reconstruct clamped RGB via `rgb_from_ab`. Target colors are unavailable at inference.

The following existing Python API works on these full run directories. Pass the actual model folder and version. The returned adapter supplies channel-first RGB to the audits.

```python
from pathlib import Path
from src.training.colorization_resnet50 import load_run, as_rgb

folder = Path("outputs/colorization/resnet50/v4/full/v4-r50-20261216-01")
model, checkpoint = load_run(folder, "v4", "full", device="cuda")
predict_rgb = as_rgb(model, "v4").eval()
```

## Rana · CLI and optional optimization

**Rerun with new paths.** Existing V4 prediction uses `predict_colorization_image` and `load_lab_checkpoint`. Supply the selected checkpoint, verified encoder and a fresh output path. The active V4 evaluation handler calls `run_v4_validation_audit`. Explicitly choose `--split val`, the shared split file, both checkpoints and a new audit directory. Verify pixel agreement against the adapter on a validation image. These CLI integration checks remain pending. The four controlled models need no further training.

**Compatibility work.** The active `src/cli.py` handlers support V4 only. Consolidate duplicate train/evaluate definitions and task entries before wiring V1–V3. Route RGB prediction/evaluation through the RGB builder and audit. Retain separate Lab handling for V4. Validate version, method and head shape against metadata and fail explicitly on a mismatch. Keep historical ResNet18 loading functional. Adapt the CLI configuration schema to the four `configs/colorization_resnet50_vN.yaml` recipes and dedicated runners. V1 uses a separate runner and has no version field. Resolve the full budget explicitly and allocate a unique output directory per run. The legacy V4 YAML references a missing encoder and treats a filename as an output directory. The baseline YAML has a placeholder. Substituting a new YAML into the active handler alone will not enable all versions.

**Optional study.** No corrected colorization tuning was performed. The root search entry point serves classification. If a tuned result is needed, connect Rana's actual colorization objective separately and rerun the study with this encoder, split and validation metric. Record trial seeds, parameters, checkpoints and histories in dedicated directories and separate tracking runs. Recheck the chosen trial on validation and report it separately from V1–V4. Historical tuned weights cannot stand in for a corrected study.

## Basmala · benchmark and reporting

**Rerun after compatibility checks.** The current RGB builder can handle the three RGB architectures. Verify their new checkpoint paths, strict loading, shared normalization and reference predictions before a validation benchmark. Existing RGB metrics need no backbone-specific rewrite. Pass validation explicitly, select the reference explicitly, use fresh output paths and record sampled training IDs for any learned baselines. The current driver can hold several models at once, so check memory on the 4 GiB device.

**Required changes.** `src/evaluation/colorization_benchmark.py::load_model_checkpoint` always builds an RGB head. For `experiment == "v4_lab_ab"`, load the Lab checkpoint and wrap it with `src.evaluation.colorization_v4_audit.RGBAdapter`, or use the verified helper above. The V4 final convolution has two channels. Strict RGB loading expects three. Convert the reconstructed result to finite [B, H, W, 3] RGB in [0, 1] for the benchmark. Add regression checks for V3 state retention and V4 grayscale-derived reconstruction. Keep strict source and checkpoint checks.

The repository root lacks `src/evaluation/phase2_cli.py`. The nested `phase2_evaluation_basmala/src/evaluation/phase2_cli.py` exists. Agree on a root entry point or call the root Python benchmark API after the adapter work. Avoid the nested launchers and implicit split defaults because they can select test data or write shared reports. In `phase2_report.py`, label the mean of per-image PSNR separately from pooled PSNR. Use the pooled value for comparison with notebook 09. No team implementation changed in Stage 4.
