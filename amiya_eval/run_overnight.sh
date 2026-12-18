#!/bin/bash
# Overnight run on models that need no token. Resumable: re-run to continue.
cd "$(dirname "$0")"
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python
$PY scripts/run_inference.py --models allam-7b-instruct-preview fanar-1-9b-instruct falcon-h1-7b-instruct \
    --quantization 4bit --max-prompts 20 --batch-size 4
$PY scripts/score.py
$PY scripts/make_report.py
$PY scripts/make_review_sheets.py
echo OVERNIGHT-DONE
