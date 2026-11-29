#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p .work
export PYTHONHASHSEED=42
python -u scripts/reproduce_main_results.py 2>&1 | tee .work/experiment.log
