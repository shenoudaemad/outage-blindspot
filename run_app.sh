#!/usr/bin/env bash
# Creates a virtualenv on first run, installs requirements, starts the app on http://127.0.0.1:7860
cd "$(dirname "$0")"
[ -d .venv ] || python3 -m venv .venv
. .venv/bin/activate
pip install -q -r requirements.txt
python app.py
