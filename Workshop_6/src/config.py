"""Hardware profile loader and shared paths for Workshop 6."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

SEED = 42
WINDOW_SIZE = 80
UNK_INDEX = 0

ROOT = Path(__file__).resolve().parents[1]  # Workshop_6/
REPO_ROOT = ROOT.parent

# Read-only upstream artifacts from Workshops 1-5 (NEVER modified)
WORKSHOP1_VOCAB = REPO_ROOT / "Workshop_1" / "data" / "vocab.json"
WORKSHOP2_CKPT = REPO_ROOT / "Workshop_2" / "checkpoints" / "model_best.pt"
WORKSHOP4_AE_CKPT = REPO_ROOT / "Workshop_4" / "checkpoints" / "ae_best.pt"
WORKSHOP4_VAE_CKPT = REPO_ROOT / "Workshop_4" / "checkpoints" / "vae_best.pt"

# Workshop 6 local directories
CONFIGS_DIR = ROOT / "configs"
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
CHECKPOINTS_DIR = ROOT / "checkpoints"
REPORTS_DIR = ROOT / "reports"
METRICS_DIR = REPORTS_DIR / "metrics"
FIGURES_DIR = REPORTS_DIR / "figures"
DOCUMENT_DIR = ROOT / "document"

VALID_PROFILES = ("cpu_local", "rocm_rx9060xt")


def ensure_dirs() -> None:
    for d in (RAW_DIR, PROCESSED_DIR, CHECKPOINTS_DIR, METRICS_DIR, FIGURES_DIR, DOCUMENT_DIR):
        d.mkdir(parents=True, exist_ok=True)


def load_profile(profile: str = "auto") -> dict[str, Any]:
    """Load hardware profile JSON (`cpu_local` or `rocm_rx9060xt`).

    When `profile == 'auto'`, selects `rocm_rx9060xt` if ROCm/CUDA is available,
    otherwise `cpu_local`.
    """
    if profile == "auto":
        try:
            import torch

            profile = "rocm_rx9060xt" if torch.cuda.is_available() else "cpu_local"
        except ImportError:
            profile = "cpu_local"

    if profile not in VALID_PROFILES:
        raise ValueError(f"Unknown profile {profile!r}. Choose from {VALID_PROFILES} or 'auto'.")

    cfg_path = CONFIGS_DIR / f"{profile}.json"
    cfg: dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8"))

    # Apply profile-specific ROCm environment variables if present
    for k, v in cfg.get("rocm_env", {}).items():
        os.environ.setdefault(k, str(v))
    return cfg
