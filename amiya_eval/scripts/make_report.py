"""Write reports/report.md and reports/report.csv from scores/, and print a short summary."""

import argparse
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from evalkit.report import best_model_summary, build_table, format_markdown, load_scores, usefulness_flags  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores-dir", default=os.path.join(PROJECT_ROOT, "scores"))
    parser.add_argument("--report-dir", default=os.path.join(PROJECT_ROOT, "reports"))
    parser.add_argument("--fallback-threshold", type=float, default=20.0, help="English fallback %% that triggers a flag")
    parser.add_argument("--parrot-threshold", type=float, default=20.0, help="parroting %% that triggers a flag")
    parser.add_argument("--smoke-test", action="store_true", help="use scores_smoke/ and reports_smoke/")
    args = parser.parse_args()
    if args.smoke_test:
        args.scores_dir = os.path.join(PROJECT_ROOT, "scores_smoke")
        args.report_dir = os.path.join(PROJECT_ROOT, "reports_smoke")

    table = build_table(load_scores(args.scores_dir))
    os.makedirs(args.report_dir, exist_ok=True)
    table.to_csv(os.path.join(args.report_dir, "report.csv"), index=False, encoding="utf-8-sig")
    best = best_model_summary(table)
    flags = usefulness_flags(table, args.fallback_threshold, args.parrot_threshold)
    markdown = "# Egyptian Arabic evaluation (AL-QASIDA dev data)\n\nAll numbers are percentages unless noted.\n\n"
    markdown += format_markdown(table) + "\n" + best + "\n" + flags
    with open(os.path.join(args.report_dir, "report.md"), "w", encoding="utf-8") as report_file:
        report_file.write(markdown)
    print(best)
    print(flags)
    print(f"Wrote {args.report_dir}/report.md and report.csv")


if __name__ == "__main__":
    main()
