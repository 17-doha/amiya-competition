#!/bin/bash
# Runs every candidate model on the laptop (4-bit, small sample). Token is read from ../.env, never printed.
cd "$(dirname "$0")"
set -a; . <(tr -d '\r' < ../.env); set +a
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python
$PY scripts/verify_models.py
$PY scripts/run_inference.py --models allam-7b-instruct-preview fanar-1-9b-instruct falcon-h1-7b-instruct aya-expanse-8b llama-3.1-8b-instruct jais-2-8b-chat \
    --quantization 4bit --max-prompts 20 --batch-size 2
$PY scripts/score.py
$PY scripts/make_report.py
$PY scripts/make_review_sheets.py
echo ALL-DONE
