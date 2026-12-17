"""Compatibility entry point for Basmala's original evaluation toolkit."""
import sys
from pathlib import Path

# Direct script invocation and module execution from the old toolkit directory.
if __package__ in (None, "", "src.evaluation"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
if __name__ == "__main__" and __package__ == "src.evaluation":
    # Running -m inside the toolkit preloads its two namespace packages.
    # Let Python resolve the real project packages before importing the CLI.
    for name in ("src.evaluation", "src"):
        if getattr(sys.modules.get(name), "__file__", None) is None:
            sys.modules.pop(name, None)

from src.evaluation.phase2_cli import (
    build_parser, evaluate_caption_cli, evaluate_colorization_cli, main,
    run_caption, run_colorization, run_report,
)

__all__ = ["build_parser", "evaluate_caption_cli", "evaluate_colorization_cli",
           "main", "run_caption", "run_colorization", "run_report"]

if __name__ == "__main__":
    main()
