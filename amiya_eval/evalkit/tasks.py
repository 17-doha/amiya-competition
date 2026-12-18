"""Task definitions for the Egyptian Arabic evaluation (AL-QASIDA dev data only)."""

import os
import random
from dataclasses import dataclass
from typing import List, Optional

import pandas as pd

DIALECT_CODE = "egy"

# (task id, task kind, relative CSV path inside AL-QASIDA's data directory, MT direction)
# Paths follow AL-QASIDA's data_processing/data layout (see eval/data_organizers.py).
_TASK_TABLE = [
    ("mono_habibi", "mono", "mono/music/habibi/egy.csv", None),
    ("mono_madar26", "mono", "mono/btec/madar26/egy.csv", None),
    ("mono_flores", "mono", "mono/wiki/flores/egy.csv", None),
    ("mono_nadi2023", "mono", "mono/tweets/nadi2023/egy.csv", None),
    ("xling_hehe", "xling", "xling/hehe/egy.csv", None),
    ("xling_okapi", "xling", "xling/okapi/egy.csv", None),
    ("xling_sharegpt", "xling", "xling/sharegpt/egy.csv", None),
]
for _genre_dir, _genre_name in (("wiki/flores", "flores"), ("btec/madar26", "madar26")):
    for _direction in ("eng-egy", "egy-eng", "msa-egy", "egy-msa"):
        _TASK_TABLE.append((f"mt_{_genre_name}_{_direction}", "mt", f"bi/{_genre_dir}/{_direction}.csv", _direction))


@dataclass(frozen=True)
class Task:
    """One evaluation task (one CSV of prompts)."""

    task_id: str
    kind: str  # "mono", "xling" or "mt"
    relative_path: str
    mt_direction: Optional[str]  # e.g. "eng-egy"; None for mono and xling

    @property
    def target(self) -> str:
        """Language the output should be in: 'egy', 'msa' or 'eng'."""
        if self.mt_direction is None:
            return DIALECT_CODE
        return self.mt_direction.split("-")[1]

    @property
    def expects_arabic_output(self) -> bool:
        return self.target != "eng"

    @property
    def uses_dialect_scoring(self) -> bool:
        """ADI2 is only defined when the output is supposed to be Egyptian Arabic."""
        return self.target == DIALECT_CODE


ALL_TASKS: List[Task] = [Task(*row) for row in _TASK_TABLE]
TASKS_BY_ID = {task.task_id: task for task in ALL_TASKS}


@dataclass
class PromptItem:
    """One prompt of a task. `item_id` is the row position after optional subsampling."""

    item_id: int
    prompt: str
    reference: Optional[str]  # only MT tasks have references


def load_task_items(
    task: Task,
    data_dir: str,
    max_prompts: int = 0,
    seed: int = 0,
) -> Optional[List[PromptItem]]:
    """Read a task CSV. Returns None when the file is missing.

    max_prompts > 0 keeps only that many prompts, chosen by a seeded random sample
    (never "the first N", which could favour one part of a file).
    """
    csv_path = os.path.join(data_dir, task.relative_path)
    if not os.path.exists(csv_path):
        return None
    table = pd.read_csv(csv_path)
    prompts = table["prompt"].astype(str).tolist()
    references = table["completion"].astype(str).tolist() if "completion" in table.columns else [None] * len(prompts)
    row_positions = list(range(len(prompts)))
    if 0 < max_prompts < len(prompts):
        row_positions = sorted(random.Random(seed).sample(row_positions, max_prompts))
    return [PromptItem(item_id=position, prompt=prompts[position], reference=references[position]) for position in row_positions]
