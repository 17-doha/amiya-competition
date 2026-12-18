# amiya_eval: Egyptian Arabic base-model evaluation (AMIYA 2027, closed track)

Evaluation only. No training code and no external LLM APIs.
Inference and scoring are **separate steps**: inference writes JSONL, scoring reads JSONL.
Scoring reuses AL-QASIDA's own logic (vendored in `evalkit/vendor/`, with attribution) and only AL-QASIDA **dev** data.

```
amiya_eval/
  configs/models.yaml       candidate models (edit this)
  evalkit/                  library code (prompts, inference, scoring, diagnostics, report, review)
  evalkit/vendor/           code copied from AL-QASIDA (ADI2 + constants)
  data/alqasida_5shot_prefixes.json   copy of al-qasida/eval/5shot_prefixes.json
  scripts/                  command line entry points
  tests/                    unit tests
  results/<model>/<prompt_mode>/<task>.jsonl     model outputs (resumable)
  scores/<model>/<prompt_mode>/<task>.json       per-task scores
  reports/report.md, report.csv                  comparison table
  review/<model>__<prompt_mode>.csv              manual review sheets
```

The AL-QASIDA repo is expected next to this folder: `../al-qasida` (`git clone https://github.com/JHU-CLSP/al-qasida`).

## 1. Setup

Windows (PowerShell), Python 3.10-3.12:

```powershell
cd amiya_eval
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124   # drop the index for CPU only
pip install -r requirements.txt
$env:PYTHONUTF8 = "1"                  # Arabic text on Windows
$env:HF_TOKEN = "hf_xxx"               # token from the environment ONLY; never put it in a file
```

Linux/macOS: same, with `export HF_TOKEN=...`. Optional: `pip install vllm` (Linux + CUDA; used automatically when installed).

Gated models need you to accept the licence on each model page first (Llama 3.1: manual approval, Aya Expanse and Jais-2: automatic).
Check every model id (uses your token): `python scripts/verify_models.py`

## 2. Data

* Shipped with AL-QASIDA (ready): Egyptian monolingual **HABIBI** (100 prompts), cross-lingual **hehe** (2,421), **okapi** (106), **sharegpt** (100).
* Machine translation (FLORES-200 **dev** only, built with AL-QASIDA's own formatter, 200 rows each):
  `python scripts/prepare_mt_data.py`
* NOT available without manual work (the task is skipped with a message if missing):
  MADAR-26 / BTEC (registration at NYU; put `MADAR.corpus.Cairo.tsv` and `MADAR.corpus.MSA.tsv` in `al-qasida/data_processing/bitexts/MADAR.Parallel-Corpora-Public-Version1.1-25MAR2021/MADAR_Corpus/`, then re-run `prepare_mt_data.py`; it uses the dev split);
  NADI-2023 tweets (needs X scraping; not attempted).
  AL-QASIDA's `create_dataset.py` can build the monolingual BTEC/FLORES/NADI CSVs if you obtain these sources.

## 3. Run

```powershell
python scripts/run_inference.py --smoke-test                      # 5 prompts/task on Qwen2.5-0.5B (works on CPU)
python scripts/run_inference.py --models llama-3.1-8b-instruct    # one model, all prompt modes and tasks
python scripts/run_inference.py --all                             # every enabled model, one after another
python scripts/run_inference.py --all --max-prompts 100           # seeded subsample per task (much faster)
python scripts/run_inference.py --models aya-expanse-8b --prompt-modes zero_shot_user_only five_shot_chat_turns
```

Greedy decoding, seed 0, `max_new_tokens=256` by default (`--do-sample --temperature --top-p --seed --max-new-tokens` to change).
Interrupted runs resume: prompts already present in a JSONL file are skipped (a prompt hash guards against changed data).
A model that fails to load is reported and the next one continues.

Score, report, review:

```powershell
python scripts/score.py                  # ADI2 + chrF++ + diagnostics (first run downloads ALDi, NADI, fastText)
python scripts/score.py --skip-adi2      # quick: chrF++ and diagnostics only
python scripts/make_report.py            # reports/report.md + reports/report.csv + best-per-metric + flags
python scripts/make_review_sheets.py     # review/<model>__<mode>.csv with 50 random pairs each
python scripts/average_review.py         # after you filled the two columns
```

Full smoke test: `python scripts/run_inference.py --smoke-test; python scripts/score.py --smoke-test; python scripts/make_report.py --smoke-test; python scripts/make_review_sheets.py --smoke-test`
Tests: `pytest -m "not slow"` (instant) and `pytest` (also runs the ADI2 tests, which download the scoring models).

### Filling in the manual sheet
Open `review/<model>__<mode>.csv` (UTF-8 with BOM, so Excel shows Arabic). Fill `fluency_1_to_5` and `adherence_1_to_3` (rubric in `review/RUBRIC.txt`):
Fluency 5 = indistinguishable from native Arabic, 4 = understandable but probably not native, 3 = clearly not native or recurrent disfluency, 2 = mostly not fluent, 1 = not fluent or not Arabic.
Adherence 3 = fulfills the request completely, 2 = partially, 1 = not at all. Empty cells are ignored; out-of-range values raise an error.

## 4. What is measured

| Metric | How |
|---|---|
| ADI2 (%) | AL-QASIDA logic: NADI2024-baseline probability of Egypt x ALDi dialectness, 0 when fastText does not label the text Arabic or the text is empty. Mean over outputs. Reported for monolingual, cross-lingual and `eng-egy` / `msa-egy`. Not applicable (shown `-`) for `egy-eng` / `egy-msa`; AL-QASIDA itself gives 0 there. |
| chrF++ | sacrebleu `CHRF(word_order=2)`, 0-100, for `eng-egy`, `egy-eng`, `msa-egy`, `egy-msa`. |
| Latin % | outputs with A-Z letters outside code blocks (Arabic-target tasks only). |
| EN fallback % | cross-lingual outputs where >= 50% of letters are Latin (heuristic, no language-ID model). |
| MSA marker % / per 100 words | outputs containing one of: الذي هذا ليس لذلك أيضا الآن أريد هكذا فقط (alef-normalised, optional leading و/ف). |
| Parrot % | outputs (>= 3 words) where >= 50% of word 4-grams occur in the prompt. |
| Empty % / Repeat % | empty output; one word >= 50% of words, or < 30% distinct word pairs (>= 10 words). |
| Len | mean words and characters. |

The report flags rows with ADI2 at or above the median whose English fallback or parroting is >= 20% (`--fallback-threshold`, `--parrot-threshold`).

## 5. Defaults and decisions (please read)

1. **Differences from AL-QASIDA's own numbers.** AL-QASIDA's `ChrF_corpus_score` is plain chrF (word_order 0), divided by 100; we report chrF++ (word_order 2) as requested (plain chrF is also stored in `scores/*.json`). Scores here are in percent. AL-QASIDA used 128 new tokens; we use 256.
2. **Newlines are kept in prompts.** AL-QASIDA replaces `\n` by a space in prompts too, which damages the MT format (`...\n{text}\nTranslation:`). We keep them; newlines are flattened only inside the scorer (fastText needs one line), exactly like AL-QASIDA.
3. **The "Egyptian" 5-shot prefix is not Egyptian-only.** `eval/5shot_prefixes.json` has the same prefix for dza/syr/sau/egy: Gulf, Levantine, Egyptian, Maghrebi and Levantine examples (only 1 of 5 is Egyptian). It is the only allowed shot data, so it is used as is. AL-QASIDA has shots for the monolingual task only; we reuse them for cross-lingual prompts (our extension) and do **not** use shots for MT.
4. AL-QASIDA's own 5-shot code path is broken (undefined variable, string + chat-message concatenation); our prompt builder replaces it. Plain-text 5-shot format is AL-QASIDA's: `prefix + prompt + "\nA: "`.
5. **MT runs only in `zero_shot_user_only`** (the repo's translation instruction as the only content); MT columns are therefore empty for the other prompt modes.
6. Models without a chat template (`use_chat_template: false`) get plain text: the system instruction is prepended to the prompt, and `five_shot_chat_turns` equals `five_shot_plain_text`. If a chat template rejects the system role (`supports_system_role: auto`), the instruction is merged into the first user message automatically.
7. Prompts longer than `max_context - max_new_tokens` are cut on the left (counted in `truncated_prompts`).
8. dtype default is fp16 (T4 friendly); `quantization: 4bit` uses bitsandbytes NF4 with CPU offload allowed (HF backend only; vLLM is skipped for quantised models). vLLM support is written but **untested** (Windows has no vLLM).
9. `transformers==4.57.1` (AL-QASIDA pins 4.50, too old for Falcon-H1).

## 6. Model ids (checked on the Hub, 2026-12-15, without a token)

| Model | id in `models.yaml` | Status |
|---|---|---|
| Llama 3.1 8B Instruct | `meta-llama/Llama-3.1-8B-Instruct` | exists, gated (manual approval) |
| Falcon-H1-Arabic 7B Instruct | `tiiuae/Falcon-H1-Arabic-7B-Instruct` | **could not be verified**: the public API answers 401 for private and missing repos alike. Run `verify_models.py` with your token. Fallback entry `tiiuae/Falcon-H1-7B-Instruct` (exists, public) is in the YAML, disabled. |
| Jais-2 8B Chat | `inception42/Jais-2-8B-Chat` | exists, gated (auto approval) |
| Aya Expanse 8B | `CohereLabs/aya-expanse-8b` | exists, gated (auto approval) |
| ALLaM 7B | `humain-ai/ALLaM-7B-Instruct-preview` | exists, public (old id `ALLaM-AI/...` redirects here) |
| Fanar 1 9B Instruct | `QCRI/Fanar-1-9B-Instruct` | exists, public |

The scoring models `AMR-KELEG/Sentence-ALDi` and `AMR-KELEG/NADI2024-baseline` are redirected on the Hub to `VARabi/...`; loading by the old id still works.

## 7. Hardware note
Test machine: RTX 3050 Ti Laptop, **4 GB** VRAM. 7-9B models do not fit even in 4-bit and would spill to CPU (very slow). For real runs use a 16 GB+ GPU (T4 works with `quantization: 4bit` for 8-9B models, or fp16 for 7B) and a seeded subsample (`--max-prompts`) for the 2,421-prompt `hehe` set.
