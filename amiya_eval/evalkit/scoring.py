"""Score saved JSONL outputs. Never runs an LLM; reads results/ only.

Per (model, prompt mode, task) one JSON file is written to scores/.
"""

import glob
import hashlib
import json
import os
from typing import Dict, List, Optional

from sacrebleu.metrics import CHRF

from evalkit.diagnostics import output_diagnostics
from evalkit.tasks import TASKS_BY_ID, Task
from evalkit.vendor.alqasida_adi2 import ADI2Scorer

DIAGNOSTIC_KEYS = [
    "has_latin",
    "english_fallback",
    "has_msa_marker",
    "msa_markers_per_100_words",
    "parroting",
    "empty",
    "repetitive",
    "length_words",
    "length_chars",
]


def read_records(jsonl_path: str) -> List[dict]:
    """Read a results file; if an id appears twice (after a resume) the last one wins."""
    records_by_id: Dict[int, dict] = {}
    with open(jsonl_path, encoding="utf-8") as jsonl_file:
        for line in jsonl_file:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            records_by_id[record["id"]] = record
    return [records_by_id[record_id] for record_id in sorted(records_by_id)]


def corpus_chrf(outputs: List[str], references: List[str], word_order: int) -> float:
    """sacrebleu chrF (word_order=0) or chrF++ (word_order=2), on the 0-100 scale."""
    hypotheses = [text.strip() for text in outputs]
    cleaned_references = [text.strip() for text in references]
    return CHRF(word_order=word_order).corpus_score(hypotheses, [cleaned_references]).score


def text_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def mean(values: List[float]) -> Optional[float]:
    return sum(values) / len(values) if values else None


def score_adi2(outputs: List[str], scorer: ADI2Scorer, cache_path: str) -> List[Dict[str, float]]:
    """ADI2 parts for every output, with an on-disk cache so re-scoring is quick."""
    cache: Dict[str, Dict[str, float]] = {}
    if os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as cache_file:
            cache = json.load(cache_file)
    all_scores = []
    for output in outputs:
        key = text_hash(output)
        if key not in cache:
            cache[key] = scorer.score_text(output)
        all_scores.append(cache[key])
    with open(cache_path, "w", encoding="utf-8") as cache_file:
        json.dump(cache, cache_file)
    return all_scores


def score_results_file(
    jsonl_path: str,
    scores_dir: str,
    adi2_scorer: Optional[ADI2Scorer],
) -> Optional[dict]:
    """Score one results file and write its summary JSON. Returns the summary."""
    model_name, prompt_mode, file_name = jsonl_path.replace("\\", "/").split("/")[-3:]
    task_id = file_name[: -len(".jsonl")]
    task: Optional[Task] = TASKS_BY_ID.get(task_id)
    if task is None:
        print(f"  [skip] unknown task id in {jsonl_path}")
        return None
    records = read_records(jsonl_path)
    if not records:
        return None
    outputs = [record["output"] for record in records]
    prompts = [record["prompt"] for record in records]

    out_dir = os.path.join(scores_dir, model_name, prompt_mode)
    os.makedirs(out_dir, exist_ok=True)
    summary: dict = {"model": model_name, "prompt_mode": prompt_mode, "task": task_id, "kind": task.kind, "n": len(records)}

    # ADI2 (only when the output is supposed to be Egyptian Arabic)
    summary["adi2"] = summary["aldi"] = summary["nadi_prob"] = summary["lid_arabic_share"] = None
    if task.uses_dialect_scoring and adi2_scorer is not None:
        parts = score_adi2(outputs, adi2_scorer, os.path.join(out_dir, f"{task_id}.adi2_cache.json"))
        summary["adi2"] = 100 * mean([p["score"] for p in parts])
        summary["aldi"] = 100 * mean([p["dialectness"] for p in parts])
        summary["nadi_prob"] = 100 * mean([p["prob"] for p in parts])
        summary["lid_arabic_share"] = 100 * mean([float(p["lid"]) for p in parts])

    # chrF++ (and plain chrF for comparison with AL-QASIDA's own numbers)
    summary["chrf_pp"] = summary["chrf"] = None
    if task.kind == "mt":
        references = [record["reference"] for record in records]
        summary["chrf_pp"] = corpus_chrf(outputs, references, word_order=2)
        summary["chrf"] = corpus_chrf(outputs, references, word_order=0)

    # Diagnostics (percent of outputs, except length and markers per 100 words)
    per_output = [output_diagnostics(output, prompt) for output, prompt in zip(outputs, prompts)]
    diagnostics = {}
    for key in DIAGNOSTIC_KEYS:
        value = mean([row[key] for row in per_output])
        is_share = key not in ("msa_markers_per_100_words", "length_words", "length_chars")
        diagnostics[key] = 100 * value if is_share else value
    # Latin letters are expected (and fine) when the target is English.
    if not task.expects_arabic_output:
        diagnostics["has_latin"] = None
        diagnostics["english_fallback"] = None
        diagnostics["has_msa_marker"] = None
        diagnostics["msa_markers_per_100_words"] = None
    # "Fell back to English" is only meaningful for cross-lingual prompts (English prompt, Arabic answer wanted).
    if task.kind != "xling":
        diagnostics["english_fallback"] = None
    summary["diagnostics"] = diagnostics
    summary["truncated_prompts"] = sum(1 for record in records if record.get("prompt_truncated"))

    with open(os.path.join(out_dir, f"{task_id}.json"), "w", encoding="utf-8") as summary_file:
        json.dump(summary, summary_file, ensure_ascii=False, indent=2)
    return summary


def score_all(
    results_dir: str,
    scores_dir: str,
    model_names: Optional[List[str]] = None,
    skip_adi2: bool = False,
) -> List[dict]:
    """Score every results/<model>/<mode>/<task>.jsonl file."""
    paths = sorted(glob.glob(os.path.join(results_dir, "*", "*", "*.jsonl")))
    if model_names:
        paths = [path for path in paths if path.replace("\\", "/").split("/")[-3] in model_names]
    adi2_scorer = None if skip_adi2 else ADI2Scorer(target_country="egy")
    summaries = []
    for path in paths:
        print(f"Scoring {path}", flush=True)
        summary = score_results_file(path, scores_dir, adi2_scorer)
        if summary:
            summaries.append(summary)
    return summaries
