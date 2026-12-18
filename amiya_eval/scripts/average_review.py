"""Average the fluency and adherence columns you filled in the review CSVs."""

import argparse
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from evalkit.review import average_review_scores  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-dir", default=os.path.join(PROJECT_ROOT, "review"))
    args = parser.parse_args()
    table = average_review_scores(args.review_dir)
    print(table.round(2).to_string(index=False))
    table.to_csv(os.path.join(args.review_dir, "review_averages.csv"), index=False)


if __name__ == "__main__":
    main()
