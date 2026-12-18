# Models to try and scores table

Status (2026-12-18): **no real model has been evaluated yet.** All score cells are empty and are filled from `reports/report.csv` after `score.py` and `make_report.py` run. Do not read a ranking from this file until they are filled.

## Models

All are 10B parameters or smaller (AMIYA 2027 closed track). Evaluated on AL-QASIDA dev data only.

| Priority | Name in YAML | Hugging Face id | Access | Planned setup | Status |
|---|---|---|---|---|---|
| 1 | gemma-4-e2b-it | `google/gemma-4-E2B-it` | open | Colab T4, fp16 (about 10 GB) | not run |
| 1 | gemma-4-e4b-it | `google/gemma-4-E4B-it` | open | Colab T4, 4-bit (about 16 GB in bf16, so it does not fit unquantized) | not run |
| 2 | llama-3.1-8b-instruct | `meta-llama/Llama-3.1-8B-Instruct` | gated, manual approval | organizers' baseline; needs 4-bit on a T4 | not run |
| 2 | jais-2-8b-chat | `inception42/Jais-2-8B-Chat` | gated, auto approval | needs a recent transformers | not run |
| 2 | aya-expanse-8b | `CohereLabs/aya-expanse-8b` | gated, auto approval | 4-bit on a T4 | not run |
| 2 | allam-7b-instruct-preview | `humain-ai/ALLaM-7B-Instruct-preview` | open | fp16 or 4-bit | not run |
| 2 | fanar-1-9b-instruct | `QCRI/Fanar-1-9B-Instruct` | open | 4-bit on a T4 | not run |
| 3 | falcon-h1-arabic-7b-instruct | `tiiuae/Falcon-H1-Arabic-7B-Instruct` | unknown | the id does not exist; the real id is needed | blocked |
| 3 | falcon-h1-7b-instruct | `tiiuae/Falcon-H1-7B-Instruct` | open | stand-in for the Arabic Falcon; disabled in YAML | not run |

Not candidates: Gemma 4 12B, 26B-A4B and 31B are over the 10B limit.

Earlier laptop attempts (RTX 3050 Ti, 4 GB) for ALLaM, Fanar and Falcon-H1 failed with `Cannot copy out of meta tensor`. This was a hardware limit and says nothing about model quality.

## Scores table (to fill)

Metrics: ADI2 and chrF++ are 0-100, higher is better. EN fallback, Parrot and Empty are percentages, lower is better.

### Monolingual and cross-lingual (best prompt mode per model, or one row per mode)

| Model | Prompt mode | ADI2 mono (HABIBI) | ADI2 cross (hehe) | ADI2 cross (okapi) | ADI2 cross (sharegpt) | EN fallback % | Parrot % | MSA markers % | Empty % |
|---|---|---|---|---|---|---|---|---|---|
| gemma-4-e2b-it | | | | | | | | | |
| gemma-4-e4b-it | | | | | | | | | |
| llama-3.1-8b-instruct | | | | | | | | | |
| jais-2-8b-chat | | | | | | | | | |
| aya-expanse-8b | | | | | | | | | |
| allam-7b-instruct-preview | | | | | | | | | |
| fanar-1-9b-instruct | | | | | | | | | |
| falcon-h1 (Arabic or general) | | | | | | | | | |

### Translation (FLORES-200 dev, zero-shot)

| Model | eng-egy chrF++ | eng-egy ADI2 | msa-egy chrF++ | msa-egy ADI2 | egy-eng chrF++ | egy-msa chrF++ |
|---|---|---|---|---|---|---|
| gemma-4-e2b-it | | | | | | |
| gemma-4-e4b-it | | | | | | |
| llama-3.1-8b-instruct | | | | | | |
| jais-2-8b-chat | | | | | | |
| aya-expanse-8b | | | | | | |
| allam-7b-instruct-preview | | | | | | |
| fanar-1-9b-instruct | | | | | | |
| falcon-h1 (Arabic or general) | | | | | | |

MADAR-26 (BTEC) translation tasks are skipped until the Cairo and MSA files are downloaded.

### Best model per metric (to fill)

| Metric | Best model | Score |
|---|---|---|
| ADI2 monolingual | | |
| ADI2 cross-lingual | | |
| chrF++ eng-egy | | |
| chrF++ msa-egy | | |
| Lowest EN fallback | | |
| Lowest parroting | | |

### Flagged rows

Models with ADI2 at or above the median but EN fallback or parroting at 20% or more: none yet.

## Notes
- Runs use `--max-prompts 100` first, a seeded subsample per task, so every model sees the same prompts. With 100 prompts per task the scores are noisy.
- The Gemma 4 models are multimodal and new; they may need a newer transformers than the pinned 4.57.1, and may overflow in fp16. See `colab_gemma_e2b_e4b.ipynb`.
