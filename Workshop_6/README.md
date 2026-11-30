# Workshop No. 6 — Medical Domain Adaptation & Clinical Integration (Group 8)

Adaptation, transfer audit, hyperparameter polishing, clinical evaluation, explainability (XAI), and deployment assessment of Group 8's character-level language models (`Workshop_1`–`Workshop_5`, originally trained on `flwrlabs/shakespeare`) on public, de-identified clinical transcriptions and medication notes (**MTSamples**).

---

## Headline Held-Out Test Results (`N_test = 336`, Zero Data Leakage)

| Model / Stage | Domain / Task | Accuracy | F1-Macro | Sensitivity | Specificity | AUC-ROC | ECE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `W2 CharTransformer` (Original) | Shakespeare LM | 49.50% | 0.2579 | — | — | 0.9535 | — |
| `W2 CharTransformer` (**Zero-Shot**) | MTSamples Medical LM | 34.46% | 0.1270 | — | — | — | — |
| **`W2→W6 Medical LM`** (Fine-Tuned) | MTSamples Medical LM | **47.09%** (Top-5: **79.83%**) | 0.2218 | — | — | PPL: **6.28** (BPC **2.651**) | — |
| `sklearn Calibrated LinearSVC` | MTSamples 6-Specialty | 90.48% | 0.8969 | 89.11% | 97.92% | 0.9849 | 0.0403 |
| `Calibrated Neural-Lexical Fusion` | MTSamples 6-Specialty | 90.77% | 0.9059 | 90.87% | 98.00% | 0.9841 | 0.0531 |
| **`W2→W6 Polished Transformer` (Optuna + 3-Seed Ens.)** | **MTSamples 6-Specialty** | **91.96%** (95% CI: 89.0–94.6%) | **0.9079** | **90.93%** | **98.34%** | **0.9784** (PR-AUC **0.9379**) | **0.0471** |

- **High-Acuity Clinical Triage (DCA):** `AUC-ROC = 0.9724`, `PR-AUC = 0.9735`, `Brier = 0.0579`, positive Net Benefit across `p_t ∈ [0.05, 0.80]`.
- **Data Integrity:** SHA-256 deduplication removed **2,011 cross-specialty duplicates** from MTSamples (`train=1,572`, `val=336`, `test=336`, 0% hash overlap).
- **Vocabulary Surgery:** Dosage `<UNK>` rate reduced from **12.93%** (`W1 vocab.json`) to **0.0000%** (`medical_vocab.json`, preserving indices `0..75` 1:1).
- **Honest Negative Results:** `W3 DQN` (reward hacking, `mean_log_prob` collapsed `-0.992 → -1.949`, excludes digits) and `W5 GANs` (mode collapse/gibberish, degraded accuracy `49.29% → 48.75%`) were excluded for clinical safety.

---

## Dual Hardware Configurations

Workshop 6 includes two dedicated, reproducible hardware profiles under `configs/`:

### 1. Local CPU Machine (`cpu_local`)
Optimized for an 8-core CPU / 14 GiB RAM laptop (`configs/cpu_local.json`):
```bash
cd Workshop_6
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch
.venv/bin/python -m pip install -r requirements.txt

# Run full pipeline end-to-end:
./scripts/run_cpu_local.sh
```

### 2. AMD Radeon RX 9060 XT (`rocm_rx9060xt`, `gfx1200` ROCm/HIP)
Optimized for **AMD Radeon RX 9060 XT (`gfx1200`, 16 GB VRAM)** with native **BF16 AMP**, 12 targeted windows, larger batch sizes (`128`/`1024`), and a full 40-trial Optuna sweep (`configs/rocm_rx9060xt.json`):
```bash
cd Workshop_6
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# Install AMD ROCm PyTorch for gfx1200 FIRST:
python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "torch[device-gfx1200]"
python -m pip install -r requirements.txt

# Verify ROCm GPU and run full pipeline:
python -m src.device --profile rocm_rx9060xt --device rocm
./scripts/run_rocm_rx9060xt.sh
```

---

## Verification, Quality Gates & LaTeX Report

```bash
cd Workshop_6
# 1. Automated anti-leakage, PHI, vocab & dosage-invariance contract tests
.venv/bin/pytest tests/test_pipeline_guards.py -v

# 2. Linting
.venv/bin/ruff check src/ tests/

# 3. Compile LaTeX final report (20–30 pages excl. references, 29 verified DOI citations)
cd document && ../.tools/tectonic group8_medical_final_report.tex
```

## Key Deliverables
- **Final Report (LaTeX + PDF):** [`document/group8_medical_final_report.tex`](document/group8_medical_final_report.tex) → [`document/group8_medical_final_report.pdf`](document/group8_medical_final_report.pdf)
- **Verified Bibliography (29 DOIs):** [`document/references.bib`](document/references.bib)
- **Checkpoints (`weights_only=True`):** `checkpoints/transformer_polished_best.pt`, `checkpoints/medical_lm_finetuned.pt`
- **Clinical Metrics & Audits:** `reports/metrics/` (`test_evaluation_clinical.json`, `ablations.csv`, `optuna_results.json`, `hidden_stratification_test.csv`, `failure_modes.json`, `master_comparison_w1_w6.csv`)
- **Figures & XAI Panels:** `reports/figures/` and `reports/figures/xai/` (12 Integrated Gradients + Attention heatmaps)
- **Release Tag Ready:** `v1.0-medical-final`
