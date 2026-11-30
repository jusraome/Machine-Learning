#!/usr/bin/env bash
# Turnkey runner for Workshop 6 on AMD Radeon RX 9060 XT (gfx1200) with ROCm/HIP
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv/bin/python"

export PYTORCH_HIP_ALLOC_CONF="expandable_segments:True"
export HSA_ENABLE_SDMA="0"

echo "=== [1/6] Device & Profile Check (rocm_rx9060xt) ==="
"$PY" -m src.device --profile rocm_rx9060xt --device rocm

echo "=== [2/6] Phase 1: Medical Preprocessing & Baselines ==="
"$PY" -m src.medical_preprocessing --profile rocm_rx9060xt

echo "=== [3/6] Phase 2: Zero-Shot, Transfer & 4 Ablations ==="
"$PY" -m src.transfer --profile rocm_rx9060xt --mode all --device rocm

echo "=== [4/6] Phase 3: Optuna Bayesian Tuning (40 trials, BF16 AMP) ==="
"$PY" -m src.tune_optuna --profile rocm_rx9060xt --device rocm

echo "=== [5/6] Phase 4: Final Test Evaluation & Fairness Audit ==="
"$PY" -m src.evaluate_medical --profile rocm_rx9060xt --device rocm

echo "=== [6/6] Phase 5: Clinical XAI & Failure Modes ==="
"$PY" -m src.interpretability --profile rocm_rx9060xt --device rocm

echo "=== Running Pipeline Guards ==="
".venv/bin/pytest" tests/test_pipeline_guards.py -q
