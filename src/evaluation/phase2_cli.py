"""Run Basmala's Phase 2 CLI from the repository root using the root evaluators."""
from phase2_evaluation_basmala.src.evaluation.phase2_cli import (
    build_parser, evaluate_caption_cli, evaluate_colorization_cli, main,
    run_caption, run_colorization, run_report,
)

__all__ = ["build_parser", "evaluate_caption_cli", "evaluate_colorization_cli",
           "main", "run_caption", "run_colorization", "run_report"]

if __name__ == "__main__":
    main()
