"""Create manual review CSVs (50 random prompt/output pairs per model and prompt mode)."""

import argparse
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from evalkit.review import make_review_sheets  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default=os.path.join(PROJECT_ROOT, "results"))
    parser.add_argument("--review-dir", default=os.path.join(PROJECT_ROOT, "review"))
    parser.add_argument("--sample-size", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    if args.smoke_test:
        args.results_dir = os.path.join(PROJECT_ROOT, "results_smoke")
        args.review_dir = os.path.join(PROJECT_ROOT, "review_smoke")
    for path in make_review_sheets(args.results_dir, args.review_dir, args.sample_size, args.seed):
        print("wrote", path)


if __name__ == "__main__":
    main()
