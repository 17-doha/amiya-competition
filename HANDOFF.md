# AMIYA 2027 (Egyptian Arabic): handoff

Written for: a Claude Code session (or a person) continuing this project with no memory of the previous one.

## Goal
Compare candidate base models (<= 10B parameters, closed data track) for Egyptian Arabic ("egy" in AL-QASIDA, ISO "arz") using AL-QASIDA's own scoring and **dev data only**. Evaluation only: no training code, no external LLM APIs, no data outside the AL-QASIDA dev data.

## Layout
- `amiya_eval/` is the project. Start with `amiya_eval/README.md`, which has the exact commands, metric definitions and every default chosen.
- `amiya_eval/evalkit/`: library (`prompts.py`, `inference.py`, `scoring.py`, `diagnostics.py`, `report.py`, `review.py`, `vendor/` = code copied from AL-QASIDA).
- `amiya_eval/scripts/`: entry points (`run_inference.py`, `score.py`, `make_report.py`, `make_review_sheets.py`, `average_review.py`, `prepare_mt_data.py`, `verify_models.py`).
- `amiya_eval/configs/models.yaml`: candidate models.
- `al-qasida/` is NOT in this repo. Clone it next to `amiya_eval/`: `git clone --depth 1 https://github.com/JHU-CLSP/al-qasida.git al-qasida`
- Secrets: the Hugging Face token is read from the `HF_TOKEN` environment variable only. Locally it sits in an untracked `.env` at the repo root. Never commit it or print it.

## Status
Built and tested:
- Four prompt modes, resumable JSONL inference (Hugging Face backend; vLLM backend written but untested), ADI2 scoring (vendored AL-QASIDA logic), chrF++, diagnostics, report, manual-review sheets.
- 16 unit tests pass (`pytest`). The full smoke test (`--smoke-test`, Qwen2.5-0.5B, 5 prompts/task) ran end to end: inference, scoring, report and review sheets.

**NOT done: there are no real model results yet.** The only outputs are the Qwen2.5-0.5B smoke test (not committed). Attempts on the laptop (RTX 3050 Ti, 4 GB VRAM, 15.7 GB RAM) failed for ALLaM, Fanar and Falcon-H1 with `NotImplementedError: Cannot copy out of meta tensor` (bitsandbytes 4-bit plus CPU offload does not work for 7-9B models on 4 GB). Llama, Aya and Jais-2 were queued after them and never ran. A 7-9B model needs a GPU with >= 16 GB (fp16 7B) or a T4 with 4-bit.

## Data situation
- Shipped by AL-QASIDA and available: monolingual HABIBI (100 prompts); cross-lingual hehe (2,421), okapi (106), sharegpt (100).
- Built by `scripts/prepare_mt_data.py` (FLORES-200 **dev** only, 200 rows per direction): `eng-egy`, `egy-eng`, `msa-egy`, `egy-msa`.
- Missing: MADAR-26/BTEC (needs a registration download from NYU; put `MADAR.corpus.Cairo.tsv` and `MADAR.corpus.MSA.tsv` in `al-qasida/data_processing/bitexts/MADAR.Parallel-Corpora-Public-Version1.1-25MAR2021/MADAR_Corpus/`, then rerun `prepare_mt_data.py`). NADI-2023 tweets need X scraping (not attempted). Those tasks are skipped with a message.

## Model ids (verified with a token on 2026-12-15)
- Exist: `meta-llama/Llama-3.1-8B-Instruct` (gated, manual), `CohereLabs/aya-expanse-8b` (gated, auto), `inception42/Jais-2-8B-Chat` (gated, auto), `humain-ai/ALLaM-7B-Instruct-preview`, `QCRI/Fanar-1-9B-Instruct`, `tiiuae/Falcon-H1-7B-Instruct`.
- **`tiiuae/Falcon-H1-Arabic-7B-Instruct` does not exist** (RepositoryNotFoundError even with a token). The general Falcon-H1-7B-Instruct is the stand-in (disabled by default in the YAML). Ask the user for the real Arabic Falcon repo id if they have it.

## Known caveats (also in the README)
1. The repo's "Egyptian" 5-shot prefix is the same text for dza/syr/sau/egy and only 1 of its 5 examples is Egyptian. It is the only allowed shot data, so it is used as is. Shots exist for the monolingual task only; we reuse them for cross-lingual prompts and do not use shots for MT.
2. AL-QASIDA reports plain chrF (word_order 0); we report chrF++ (word_order 2) as the task asks, and also store plain chrF in `scores/*.json`.
3. AL-QASIDA flattens newlines in prompts, which damages the MT prompt; we keep them.
4. `transformers==4.57.1` is pinned (AL-QASIDA's 4.50 is too old for Falcon-H1).
5. On Windows, run Python with `PYTHONUTF8=1` (AL-QASIDA's formatter opens files without an encoding).

## Next steps (in order)
1. Get a GPU with >= 16 GB (the user plans Colab Pro and will say when). On Colab: clone this repo, clone `al-qasida` beside `amiya_eval`, `pip install -r amiya_eval/requirements.txt`, set `HF_TOKEN` from Colab secrets, run `python scripts/prepare_mt_data.py`, then `python scripts/verify_models.py`.
2. Run each model: `python scripts/run_inference.py --models <name> --quantization 4bit` (drop `--quantization` for 7B in fp16 on a 16 GB card). Use `--max-prompts 100` first to check timing; the full `hehe` set is 2,421 prompts per prompt mode.
3. `python scripts/score.py`, then `python scripts/make_report.py` and `python scripts/make_review_sheets.py`.
4. Read the report's "Flags" section: a high ADI2 with high English fallback or parroting means high dialect score but low usefulness.
5. The user fills the manual review sheets (`review/*.csv`) and runs `python scripts/average_review.py`.
6. If a model fails to load, report it honestly; do not substitute silently.

## Rules from the user to keep following
- Evaluation only, AL-QASIDA dev data only, no external LLM API calls.
- Plain, descriptive names, type hints, short docstrings, beginner-friendly code.
- Ask a question only when truly blocked; otherwise choose a default and note it in the README.
