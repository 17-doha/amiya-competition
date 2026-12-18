"""Manual review sheets: sample prompt/output pairs, then average the filled-in scores."""

import glob
import os
import random
from typing import Dict, List, Tuple

import pandas as pd

from evalkit.scoring import read_records

FLUENCY_COLUMN = "fluency_1_to_5"
ADHERENCE_COLUMN = "adherence_1_to_3"

RUBRIC_TEXT = """Fluency (1-5):
  5 indistinguishable from native Arabic
  4 understandable but probably not native
  3 clearly not native, or recurrent disfluency
  2 mostly not fluent
  1 not fluent, or not Arabic
Adherence to the instruction (1-3):
  3 fulfills the request completely
  2 partially
  1 not at all
"""


def make_review_sheets(results_dir: str, review_dir: str, sample_size: int = 50, seed: int = 0) -> List[str]:
    """One CSV per (model, prompt mode) with `sample_size` random prompt/output pairs pooled over tasks."""
    grouped: Dict[Tuple[str, str], List[dict]] = {}
    for path in sorted(glob.glob(os.path.join(results_dir, "*", "*", "*.jsonl"))):
        model_name, prompt_mode, _ = path.replace("\\", "/").split("/")[-3:]
        grouped.setdefault((model_name, prompt_mode), []).extend(read_records(path))
    os.makedirs(review_dir, exist_ok=True)
    written = []
    for (model_name, prompt_mode), records in sorted(grouped.items()):
        records = sorted(records, key=lambda record: (record["task"], record["id"]))
        sampler = random.Random(f"{seed}-{model_name}-{prompt_mode}")  # same sample every time
        chosen = sampler.sample(records, min(sample_size, len(records)))
        table = pd.DataFrame(
            {
                "model": [record["model"] for record in chosen],
                "prompt_mode": [record["prompt_mode"] for record in chosen],
                "task": [record["task"] for record in chosen],
                "id": [record["id"] for record in chosen],
                "prompt": [record["prompt"] for record in chosen],
                "output": [record["output"] for record in chosen],
                FLUENCY_COLUMN: "",
                ADHERENCE_COLUMN: "",
            }
        )
        sheet_path = os.path.join(review_dir, f"{model_name}__{prompt_mode}.csv")
        table.to_csv(sheet_path, index=False, encoding="utf-8-sig")  # utf-8-sig so Excel shows Arabic correctly
        written.append(sheet_path)
    with open(os.path.join(review_dir, "RUBRIC.txt"), "w", encoding="utf-8") as rubric_file:
        rubric_file.write(RUBRIC_TEXT)
    return written


def average_review_scores(review_dir: str) -> pd.DataFrame:
    """Mean fluency and adherence per (model, prompt mode) over the rows that were filled in."""
    rows = []
    for path in sorted(glob.glob(os.path.join(review_dir, "*.csv"))):
        table = pd.read_csv(path, encoding="utf-8-sig")
        fluency = pd.to_numeric(table[FLUENCY_COLUMN], errors="coerce")
        adherence = pd.to_numeric(table[ADHERENCE_COLUMN], errors="coerce")
        if ((fluency.dropna() < 1) | (fluency.dropna() > 5)).any():
            raise ValueError(f"{path}: {FLUENCY_COLUMN} must be between 1 and 5")
        if ((adherence.dropna() < 1) | (adherence.dropna() > 3)).any():
            raise ValueError(f"{path}: {ADHERENCE_COLUMN} must be between 1 and 3")
        rows.append(
            {
                "model": table["model"].iloc[0],
                "prompt_mode": table["prompt_mode"].iloc[0],
                "rows": len(table),
                "fluency_filled": int(fluency.notna().sum()),
                "fluency_mean": fluency.mean(),
                "adherence_filled": int(adherence.notna().sum()),
                "adherence_mean": adherence.mean(),
            }
        )
    return pd.DataFrame(rows)
