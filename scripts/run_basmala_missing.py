"""One command for everything Basmala's part still needed.

Run from the repository root (project environment active):

    python scripts/run_basmala_missing.py --caption-run-dir outputs/runs/<mariam_run> --device cuda

It needs Mariam's finished caption run folder (best.pt, vocabulary, config - the
folder produced by ``src.training.captioning``) and, for the test-set steps, the
internet (Hugging Face dataset; BLIP weights). Steps:

 1. captioning on the VALIDATION split   (dry run, safe to repeat)
 2. captioning on the OFFICIAL TEST split, once, with the nearest-training-image
    baseline, the generic-caption baseline and (unless --skip-blip) zero-shot BLIP
 3. generated-vs-reference examples + image grid
 4. external classification benchmark
 5. the Markdown section for the report

Each step runs on its own; a failing step is reported and the others continue.
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def check_run_dir(run_dir: Path) -> list[str]:
    problems = []
    if not run_dir.is_dir():
        return [f"run folder not found: {run_dir}"]
    if not (run_dir / "best.pt").is_file():
        problems.append("best.pt is missing (the trained caption checkpoint)")
    return problems


def step(name, fn, results):
    print(f"\n=== {name} ===", flush=True)
    t = time.time()
    try:
        fn()
        results.append((name, "ok", time.time() - t))
    except SystemExit as exc:           # argparse / CLI errors
        results.append((name, f"failed: {exc}", time.time() - t))
        print(f"  ! {name}: {exc}")
    except Exception as exc:  # noqa: BLE001 - keep going, report at the end
        traceback.print_exc()
        results.append((name, f"failed: {exc}", time.time() - t))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--caption-run-dir", type=Path, required=True, help="Mariam's caption run folder")
    p.add_argument("--label", default="mariam_caption_model")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, default=Path("outputs/evaluation"))
    p.add_argument("--report", type=Path, default=None,
                   help="Markdown file to write (default: reports/basmala_missing_evaluation_<timestamp>.md)")
    p.add_argument("--classification-csv", default="outputs/transfer_evaluation/transfer_results.csv")
    p.add_argument("--published-json", default=None)
    p.add_argument("--skip-val", action="store_true")
    p.add_argument("--skip-test", action="store_true")
    p.add_argument("--skip-blip", action="store_true")
    p.add_argument("--skip-retrieval", action="store_true")
    p.add_argument("--force-test", action="store_true",
                   help="re-run the official test evaluation even if results already exist")
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--dry-run", action="store_true", help="only check inputs and print the plan")
    a = p.parse_args(argv)

    problems = check_run_dir(a.caption_run_dir)
    if problems:
        print("Cannot start:")
        for x in problems:
            print("  -", x)
        print("Ask Mariam for the run folder (best.pt + vocabulary + config).")
        return 2

    from src.evaluation import phase2_cli
    from src.evaluation import caption_examples, classification_external_benchmark as clsx
    from src.evaluation import basmala_missing_report as rep

    run_arg = f"{a.label}={a.caption_run_dir}"
    val_dir, test_dir = a.out / "caption_val", a.out / "caption_test"
    ex_dir, cls_dir = a.out / "caption_examples", a.out / "classification_external"
    report = a.report or Path("reports") / f"basmala_missing_evaluation_{time.strftime('%Y%m%d_%H%M%S')}.md"

    if a.dry_run:
        print(f"run folder OK: {a.caption_run_dir}\nval  -> {val_dir}\ntest -> {test_dir}\n"
              f"examples -> {ex_dir}\nclassification -> {cls_dir}\nreport -> {report}")
        return 0

    results: list = []

    if not a.skip_val:
        step("captioning - validation", lambda: phase2_cli.main(
            ["caption", "--split", "val", "--run", run_arg, "--output", str(val_dir),
             "--device", a.device, "--bootstrap", str(a.bootstrap)]), results)

    if not a.skip_test:
        if (test_dir / "caption_summary.json").is_file() and not a.force_test:
            print(f"\n(test results already exist in {test_dir}; use --force-test to redo)")
        else:
            args = ["caption", "--split", "test", "--run", run_arg, "--output", str(test_dir),
                    "--device", a.device, "--gallery", "--bootstrap", str(a.bootstrap)]
            if not a.skip_retrieval:
                args.append("--with-retrieval")
            if not a.skip_blip:
                args.append("--with-blip")
            step("captioning - official test (+ baselines)", lambda: phase2_cli.main(args), results)

    def examples():
        split_dir = test_dir if (test_dir / "caption_summary.json").is_file() else val_dir
        name = "predictions_test.json" if split_dir is test_dir else "predictions_val.json"
        preds = a.caption_run_dir / name
        loader = None
        if split_dir is test_dir:
            try:
                from src.evaluation import caption_runtime as rt
                loader = rt.load_test_images()[1]
            except Exception as exc:  # noqa: BLE001
                print(f"  (images unavailable, text-only grid: {exc})")
        info = caption_examples.export_examples(preds, ex_dir, image_loader=loader)
        print("  ", info)
    step("generated vs reference examples", examples, results)

    step("classification external benchmark", lambda: clsx.run(
        a.classification_csv, a.published_json, str(cls_dir)), results)

    def report_step():
        cap = test_dir if (test_dir / "caption_summary.json").is_file() else val_dir
        label = "official test" if cap is test_dir else "validation"
        print("  report ->", rep.build(str(cap), str(ex_dir), str(cls_dir), str(report), label))
    step("report section", report_step, results)

    print("\n=== summary ===")
    for name, status, sec in results:
        print(f"{'OK ' if status == 'ok' else 'ERR'} {name:<45} {status if status != 'ok' else ''} ({sec:.0f}s)")
    return 0 if all(s == "ok" for _, s, _ in results) else 1


if __name__ == "__main__":
    sys.exit(main())
