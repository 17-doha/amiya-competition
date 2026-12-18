"""Score saved outputs (ADI2, chrF++, diagnostics). Reads results/ only, never runs an LLM."""

import argparse
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from evalkit.scoring import score_all  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default=os.path.join(PROJECT_ROOT, "results"))
    parser.add_argument("--scores-dir", default=os.path.join(PROJECT_ROOT, "scores"))
    parser.add_argument("--models", nargs="+", help="only score these model folders")
    parser.add_argument("--skip-adi2", action="store_true", help="only chrF++ and diagnostics (no ALDi/NADI download)")
    parser.add_argument("--smoke-test", action="store_true", help="use results_smoke/ and scores_smoke/")
    args = parser.parse_args()
    if args.smoke_test:
        args.results_dir = os.path.join(PROJECT_ROOT, "results_smoke")
        args.scores_dir = os.path.join(PROJECT_ROOT, "scores_smoke")
    summaries = score_all(args.results_dir, args.scores_dir, args.models, args.skip_adi2)
    print(f"Scored {len(summaries)} result files -> {args.scores_dir}")


if __name__ == "__main__":
    main()
