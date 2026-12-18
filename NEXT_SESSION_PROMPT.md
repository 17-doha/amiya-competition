# Prompt to paste into the next Claude Code session

```
You are continuing an existing project: an evaluation-only module that compares candidate base models
(<= 10B parameters) for Egyptian Arabic for the AMIYA 2027 shared task, using the AL-QASIDA benchmark
(https://github.com/JHU-CLSP/al-qasida) and ONLY its dev data.

First read, in this order: HANDOFF.md, amiya_eval/README.md, amiya_eval/configs/models.yaml.
Do not rebuild anything that already exists. Run `pytest -m "not slow"` inside amiya_eval to confirm the
environment works before changing anything.

State: the pipeline (prompt modes, resumable JSONL inference, ADI2 + chrF++ + diagnostics scoring, report,
manual review sheets) is built and tested, but there are NO real model results yet because the previous
machine had a 4 GB GPU. Your job is to produce them:
1. Set up on the GPU machine I tell you about (HANDOFF.md, "Next steps"): clone al-qasida next to amiya_eval,
   install requirements, read HF_TOKEN from the environment only (never print it, never write it to a file or commit it).
2. Run scripts/prepare_mt_data.py and scripts/verify_models.py.
3. Run the models in configs/models.yaml one at a time, first with --max-prompts 100 to check timing, then fuller runs
   if time allows. If a model fails to load, say so plainly and move on; never substitute silently.
4. Score, build the report, build the review sheets, and give me a short summary: best model per metric, and any
   model with high ADI2 but high English fallback or parroting.

Rules: evaluation only (no training code), AL-QASIDA dev data only, no external LLM APIs, plain descriptive names,
type hints, short docstrings. Ask a question only if truly blocked; otherwise choose a sensible default and note it in
the README. Report outcomes faithfully, including failures. Commit with small, clear messages; do not push to any
repo other than the one I name.

Open items to ask me about: the real Hugging Face id of Falcon-H1-Arabic 7B (the guessed id does not exist),
and whether I have downloaded MADAR-26 (Cairo and MSA files).
```
