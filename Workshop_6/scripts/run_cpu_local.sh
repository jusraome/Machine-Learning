#!/usr/bin/env bash
# Turnkey runner for Workshop 6 on local 8-core CPU machine (cpu_local profile)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv/bin/python"

echo "=== [1/6] Device & Profile Check (cpu_local) ==="
"$PY" -m src.device --profile cpu_local --device cpu

echo "=== [2/6] Phase 1: Medical Preprocessing & Baselines ==="
"$PY" -m src.medical_preprocessing --profile cpu_local

echo "=== [3/6] Phase 2: Zero-Shot, Transfer & 4 Ablations ==="
"$PY" -m src.transfer --profile cpu_local --mode all

echo "=== [4/6] Phase 3: Optuna Bayesian Tuning ==="
"$PY" -m src.tune_optuna --profile cpu_local

echo "=== [5/6] Phase 4: Final Test Evaluation & Fairness Audit ==="
"$PY" -m src.evaluate_medical --profile cpu_local

echo "=== [6/6] Phase 5: Clinical XAI & Failure Modes ==="
"$PY" -m src.interpretability --profile cpu_local

echo "=== Running Pipeline Guards ==="
".venv/bin/pytest" tests/test_pipeline_guards.py -q
