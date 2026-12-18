"""Build the comparison table (Markdown + CSV) from scores/*.json."""

import glob
import json
import os
from typing import Dict, List, Optional, Tuple

import pandas as pd

from evalkit.tasks import ALL_TASKS

# Shorter column names so the Markdown table stays readable.
TASK_SHORT_NAMES = {
    task.task_id: task.task_id.replace("mt_", "").replace("mono_", "").replace("xling_", "") for task in ALL_TASKS
}

DIAGNOSTIC_COLUMNS = [
    "Latin %",
    "EN fallback %",
    "MSA marker %",
    "MSA /100w",
    "Parrot %",
    "Empty %",
    "Repeat %",
    "Len words",
    "Len chars",
]
# Diagnostics where a LOWER number is better.
LOWER_IS_BETTER = ["Latin %", "EN fallback %", "MSA marker %", "MSA /100w", "Parrot %", "Empty %", "Repeat %"]

# summary["diagnostics"] key -> table column
DIAGNOSTIC_KEY_TO_COLUMN = {
    "has_latin": "Latin %",
    "english_fallback": "EN fallback %",
    "has_msa_marker": "MSA marker %",
    "msa_markers_per_100_words": "MSA /100w",
    "parroting": "Parrot %",
    "empty": "Empty %",
    "repetitive": "Repeat %",
    "length_words": "Len words",
    "length_chars": "Len chars",
}


def load_scores(scores_dir: str) -> List[dict]:
    """Read every scores/<model>/<mode>/<task>.json summary."""
    summaries = []
    for path in sorted(glob.glob(os.path.join(scores_dir, "*", "*", "*.json"))):
        if path.endswith("adi2_cache.json"):
            continue
        with open(path, encoding="utf-8") as summary_file:
            summaries.append(json.load(summary_file))
    return summaries


def weighted_mean(values_and_weights: List[Tuple[Optional[float], int]]) -> Optional[float]:
    """Mean of per-task values weighted by the number of prompts. Missing values are ignored."""
    usable = [(value, weight) for value, weight in values_and_weights if value is not None]
    total_weight = sum(weight for _, weight in usable)
    if total_weight == 0:
        return None
    return sum(value * weight for value, weight in usable) / total_weight


def build_table(summaries: List[dict]) -> pd.DataFrame:
    """One row per (model, prompt mode): ADI2 per task, chrF++ per direction, pooled diagnostics."""
    rows: Dict[Tuple[str, str], dict] = {}
    pooled: Dict[Tuple[str, str], Dict[str, List[Tuple[Optional[float], int]]]] = {}
    for summary in summaries:
        key = (summary["model"], summary["prompt_mode"])
        row = rows.setdefault(key, {"model": key[0], "prompt_mode": key[1]})
        buckets = pooled.setdefault(key, {})
        task_name = TASK_SHORT_NAMES[summary["task"]]
        if summary["adi2"] is not None:
            row[f"ADI2 {summary['kind']}:{task_name}"] = summary["adi2"]
            buckets.setdefault("adi2", []).append((summary["adi2"], summary["n"]))
        if summary["chrf_pp"] is not None:
            row[f"chrF++ {task_name}"] = summary["chrf_pp"]
        for diagnostic_key, value in summary["diagnostics"].items():
            buckets.setdefault(diagnostic_key, []).append((value, summary["n"]))

    for key, buckets in pooled.items():
        rows[key]["ADI2 mean"] = weighted_mean(buckets.get("adi2", []))
        for diagnostic_key, column in DIAGNOSTIC_KEY_TO_COLUMN.items():
            rows[key][column] = weighted_mean(buckets.get(diagnostic_key, []))

    table = pd.DataFrame(list(rows.values()))
    if table.empty:
        return table
    adi2_columns = sorted(c for c in table.columns if c.startswith("ADI2 ") and c != "ADI2 mean")
    chrf_columns = sorted(c for c in table.columns if c.startswith("chrF++"))
    ordered = ["model", "prompt_mode", "ADI2 mean"] + adi2_columns + chrf_columns + DIAGNOSTIC_COLUMNS
    return table[ordered].sort_values(["model", "prompt_mode"]).reset_index(drop=True)


def format_markdown(table: pd.DataFrame) -> str:
    """Markdown table; numbers rounded to one decimal, missing values shown as '-'."""
    if table.empty:
        return "_No scores found._\n"
    lines = ["| " + " | ".join(table.columns) + " |", "|" + "|".join("---" for _ in table.columns) + "|"]
    for _, row in table.iterrows():
        cells = []
        for column in table.columns:
            value = row[column]
            if isinstance(value, float):
                cells.append("-" if pd.isna(value) else f"{value:.1f}")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def best_model_summary(table: pd.DataFrame) -> str:
    """For each metric, the best (model, prompt mode). Higher is better except for the 'bad' diagnostics."""
    higher_is_better = [c for c in table.columns if c.startswith("ADI2 ") or c.startswith("chrF++")]
    lines = ["## Best per metric", ""]
    for column in higher_is_better + LOWER_IS_BETTER:
        if column not in table.columns or table[column].dropna().empty:
            continue
        is_higher_better = column in higher_is_better
        best_index = table[column].idxmax() if is_higher_better else table[column].idxmin()
        row = table.loc[best_index]
        direction = "highest" if is_higher_better else "lowest"
        lines.append(f"- **{column}** ({direction}): {row['model']} / {row['prompt_mode']} = {row[column]:.1f}")
    return "\n".join(lines) + "\n"


def usefulness_flags(table: pd.DataFrame, fallback_threshold: float = 20.0, parrot_threshold: float = 20.0) -> str:
    """Flag rows with an at-or-above-median ADI2 whose English fallback or parroting rate is also high."""
    lines = ["## Flags: high dialect score, low usefulness", ""]
    if "ADI2 mean" not in table.columns or table["ADI2 mean"].dropna().empty:
        lines.append("_No ADI2 scores available._")
        return "\n".join(lines) + "\n"
    median_adi2 = table["ADI2 mean"].median()
    flagged = 0
    for _, row in table.iterrows():
        if pd.isna(row["ADI2 mean"]) or row["ADI2 mean"] < median_adi2:
            continue
        reasons = []
        if not pd.isna(row["EN fallback %"]) and row["EN fallback %"] >= fallback_threshold:
            reasons.append(f"English fallback {row['EN fallback %']:.1f}%")
        if not pd.isna(row["Parrot %"]) and row["Parrot %"] >= parrot_threshold:
            reasons.append(f"parroting {row['Parrot %']:.1f}%")
        if reasons:
            flagged += 1
            lines.append(
                f"- WARNING {row['model']} / {row['prompt_mode']}: ADI2 {row['ADI2 mean']:.1f} "
                f"(median {median_adi2:.1f}) but " + " and ".join(reasons)
            )
    if flagged == 0:
        lines.append(
            f"_None (ADI2 >= median {median_adi2:.1f} together with English fallback >= {fallback_threshold:.0f}% "
            f"or parroting >= {parrot_threshold:.0f}%)._"
        )
    return "\n".join(lines) + "\n"
