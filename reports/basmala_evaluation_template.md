# Evaluation section - what to write once the numbers exist

> Writing template. Use the [verified report invocation](../docs/rawan_resnet50_stage5_integration_results.md) with a new destination. Caption results remain pending.

`python -m src.evaluation.phase2_cli report ...` produces the tables and per-comparison sentences from the
result files using a fresh output filename. Add these short interpretive paragraphs using those numbers:

**Captioning**
1. Protocol: shared split, official test set once, identical references/tokenizer/metric code (see guide).
2. Where the model sits between the generic-caption baseline, the nearest-training-image baseline and the human row.
3. Only compare a tuned run if one exists. Phase 2 tuning is optional.
4. What the attribute scores and `caption_failures.json` reasons say (missed colours? repetition? low diversity?).
5. Published numbers are context only (different split / encoder / pretraining).

**Colorization**
1. Same protocol; all versions (V1–V4) vs grey, mean-colour and colour-by-lightness baselines.
2. Which version is best on ab RMSE / SSIM, and whether the gain over the best baseline is clear.
3. Washed-out vs wrong-hue failures from the galleries; colourfulness gap.
4. [Measured ECCV16 reference](colorization_resnet50_validation_benchmark.md) and why it is not equal-data.
