# Evaluation section - what to write once the numbers exist

`python -m src.evaluation.phase2_cli report ...` produces the tables and per-comparison sentences from the
result files (`reports/phase2_evaluation_section.md`). Add these short interpretive paragraphs using those numbers:

**Captioning**
1. Protocol: shared split, official test set once, identical references/tokenizer/metric code (see guide).
2. Where the model sits between the generic-caption baseline, the nearest-training-image baseline and the human row.
3. Baseline vs Optuna-tuned: use the paired CIDEr-D interval (clear or not clear).
4. What the attribute scores and `caption_failures.json` reasons say (missed colours? repetition? low diversity?).
5. Published numbers are context only (different split / encoder / pretraining).

**Colorization**
1. Same protocol; all versions (V1..V4, tuned) vs grey, mean-colour and colour-by-lightness baselines.
2. Which version is best on ab RMSE / SSIM, and whether the gain over the best baseline is clear.
3. Washed-out vs wrong-hue failures from the galleries; colourfulness gap.
4. Open-source reference (if run) and why it is not equal-data.
