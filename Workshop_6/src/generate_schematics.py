"""Generate publication-ready architecture & clinical deployment schematics for Workshop 6."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

from src.config import FIGURES_DIR, ensure_dirs


def _box(ax, x, y, w, h, title, body, fc="#ebf8ff", ec="#2b6cb0", title_c="#1a365d"):
    rect = mpatches.FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.03", facecolor=fc, edgecolor=ec, linewidth=1.8
    )
    ax.add_patch(rect)
    ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", fontsize=9.2, fontweight="bold", color=title_c)
    ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center", fontsize=7.6, color="#2d3748")


def _arrow(ax, x1, y1, x2, y2, color="#4a5568"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.8, color=color))


def plot_transfer_architecture() -> None:
    fig, ax = plt.subplots(figsize=(12.5, 5.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.6)
    ax.axis("off")
    ax.set_title(
        "Workshop 6 Transfer Architecture: W2 CharTransformer → Clinical Multi-Window & Neural-Lexical Fusion",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )

    _box(ax, 0.2, 2.7, 2.0, 1.35, "1. Clinical Note (MTSamples)", "SHA-256 Deduplicated\nHIPAA PHI Scrubbed\nPreserves 0-9, mg, mL, /, %", "#f7fafc", "#4a5568")
    _box(ax, 2.6, 2.7, 2.2, 1.35, "2. Surgical Vocab Expansion", "W1 Base (0..75) Preserved 1:1\n+ Clinical Chars (0,8,9,/,%)\nDosage <UNK>: 12.93% → 0.00%", "#ebf8ff", "#2b6cb0")
    _box(ax, 5.2, 2.7, 2.3, 1.35, "3. W2 Pretrained Backbone", "2-Layer CharTransformer (d=128)\n4 Targeted 80-Char Windows\nBidirectional Attn + Char/Win Pool", "#e6fffa", "#2c7a7b")
    _box(ax, 2.6, 0.6, 2.2, 1.35, "4. Clinical Context (Train-Only)", "Char(3-5)+Word(1-2) TF-IDF\nTruncatedSVD (128d)\n+ 14 Dosage/Unit Regex Feats", "#faf5ff", "#6b46c1")
    _box(ax, 5.2, 0.6, 2.3, 1.35, "5. Polished Fusion Head", "Optuna TPE + 3-Seed Ensemble\nTemp Scaling Calibration (Val)\n+ Calibrated LinearSVC/LogReg", "#fff5f5", "#c53030")
    _box(ax, 7.9, 1.65, 1.9, 1.45, "6. Clinical Decision", "6-Specialty Triage\nHigh-Acuity Risk (DCA)\nAttn + Integrated Grad XAI", "#f0fff4", "#2f855a")

    _arrow(ax, 2.22, 3.38, 2.58, 3.38)
    _arrow(ax, 4.82, 3.38, 5.18, 3.38)
    _arrow(ax, 1.2, 2.68, 2.58, 1.28)
    _arrow(ax, 6.35, 2.68, 6.35, 1.98)
    _arrow(ax, 4.82, 1.28, 5.18, 1.28)
    _arrow(ax, 7.52, 1.45, 7.88, 2.25)
    _arrow(ax, 7.52, 3.20, 7.88, 2.55)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "architecture_transfer_w2_w6.png", dpi=220)
    plt.close(fig)


def plot_clinical_monitoring() -> None:
    fig, ax = plt.subplots(figsize=(12.5, 4.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.8)
    ax.axis("off")
    ax.set_title(
        "Clinical Deployment, Human-in-the-Loop Governance & Drift Monitoring Architecture (HIPAA / FDA PCCP)",
        fontsize=11.2,
        fontweight="bold",
        pad=10,
    )

    _box(ax, 0.2, 1.9, 1.75, 1.3, "EHR Clinical Note", "HL7 FHIR / Dictation\nEncrypted TLS 1.3\nHIPAA BAA Boundary", "#f7fafc", "#4a5568")
    _box(ax, 2.2, 1.9, 1.75, 1.3, "PHI Scrubber Gate", "Safe Harbor Regex\nDosage Token Guard\n<UNK> Rate Check", "#ebf8ff", "#2b6cb0")
    _box(ax, 4.2, 1.9, 1.85, 1.3, "W6 Clinical Engine", "Calibrated Fusion\nScreening vs Confirm\nOperating Thresholds", "#fff5f5", "#c53030")
    _box(ax, 6.3, 1.9, 1.75, 1.3, "XAI Clinician UI", "Window & Char Attn\nIntegrated Gradients\nConfidence & Alert", "#f0fff4", "#2f855a")
    _box(ax, 8.3, 1.9, 1.5, 1.3, "Human Sign-Off", "Physician / PharmD\nOverride Logging\nSafety Escalation", "#fefcbf", "#b7791f")

    _box(ax, 2.2, 0.25, 5.85, 1.1, "Continuous Production Monitoring & Drift Detection (FDA SaMD PCCP)", "Data Drift: PSI > 0.20, KS-Test p < 0.01, <UNK> > 1.5%   |   Calibration Drift: Rolling ECE > 0.06, Brier Spike\nFairness Guard: Subgroup Sensitivity Gap > 5 pp   |   Trigger: Controlled Shadow Retrain + Prospective QA", "#faf5ff", "#6b46c1")

    _arrow(ax, 1.97, 2.55, 2.18, 2.55)
    _arrow(ax, 3.97, 2.55, 4.18, 2.55)
    _arrow(ax, 6.07, 2.55, 6.28, 2.55)
    _arrow(ax, 8.07, 2.55, 8.28, 2.55)
    _arrow(ax, 5.12, 1.88, 5.12, 1.38, "#6b46c1")
    _arrow(ax, 9.05, 1.88, 8.07, 0.80, "#6b46c1")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "clinical_pipeline_monitoring.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    ensure_dirs()
    plot_transfer_architecture()
    plot_clinical_monitoring()
    print("Saved architecture_transfer_w2_w6.png and clinical_pipeline_monitoring.png")
