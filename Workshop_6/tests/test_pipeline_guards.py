"""Automated contract & anti-leakage guard tests for Workshop 6 (read-only during autoresearch)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.config import METRICS_DIR, PROCESSED_DIR, WORKSHOP1_VOCAB, load_profile
from src.medical_preprocessing import (
    DOSAGE_PATTERN,
    extract_dosage_tokens,
    safe_clinical_augment,
    scrub_phi_and_clean,
)


def test_hardware_profiles_exist_and_valid():
    cpu_cfg = load_profile("cpu_local")
    rocm_cfg = load_profile("rocm_rx9060xt")
    assert cpu_cfg["device"] == "cpu"
    assert cpu_cfg["amp"] is False
    assert rocm_cfg["device"] == "rocm"
    assert rocm_cfg["gpu_arch"] == "gfx1200"
    assert rocm_cfg["amp"] is True


def test_zero_document_leakage_across_splits():
    tr = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    va = pd.read_parquet(PROCESSED_DIR / "val.parquet")
    te = pd.read_parquet(PROCESSED_DIR / "test.parquet")

    h_tr, h_va, h_te = set(tr["doc_hash"]), set(va["doc_hash"]), set(te["doc_hash"])
    assert len(h_tr & h_va) == 0, "Train/Val hash overlap detected!"
    assert len(h_tr & h_te) == 0, "Train/Test hash overlap detected!"
    assert len(h_va & h_te) == 0, "Val/Test hash overlap detected!"
    assert len(tr) > 0 and len(va) > 0 and len(te) > 0


def test_medical_vocab_preserves_w1_indices_and_covers_dosage_chars():
    w1_vocab = json.loads(WORKSHOP1_VOCAB.read_text(encoding="utf-8"))
    med_vocab = json.loads((PROCESSED_DIR / "medical_vocab.json").read_text(encoding="utf-8"))

    # First 76 tokens MUST be identical to Workshop 1 for 1:1 pretrained weight transfer
    assert med_vocab["itos"][: len(w1_vocab["itos"])] == w1_vocab["itos"]
    assert med_vocab["size"] > w1_vocab["size"]
    for required in ("0", "8", "9", "/", "%"):
        assert required in med_vocab["stoi"], f"Missing clinical char {required!r} in medical_vocab"

    audit = json.loads((METRICS_DIR / "data_validation.json").read_text(encoding="utf-8"))["vocab_audit"]
    assert audit["medical_unk_rate_overall"] < 0.005
    assert audit["medical_unk_rate_dosages"] < 0.005


def test_phi_scrubbing_and_dosage_preservation():
    sample = "Patient SSN 123-45-6789, phone 555-234-5678. Rx: Amoxicillin 500 mg PO q8h; 0.9% NaCl 100 mL IV."
    cleaned, hits = scrub_phi_and_clean(sample)
    assert hits["ssn"] == 1 and hits["phone"] == 1
    assert "123-45-6789" not in cleaned
    assert "500 mg" in cleaned and "q8h" in cleaned and "0.9%" in cleaned and "100 mL" in cleaned


def test_safe_clinical_augment_never_alters_dosages():
    note = (
        "History of present illness is notable for mild cough. "
        "Physical exam reveals normal heart sounds. "
        "Medications: Lisinopril 20 mg PO daily and Metformin 500 mg BID. "
        "Follow up in clinic in two weeks. "
        "Patient tolerated visit well without distress."
    )
    orig_dosages = sorted(extract_dosage_tokens(note))
    rng = np.random.default_rng(42)
    for _ in range(20):
        aug = safe_clinical_augment(note, rng)
        assert sorted(extract_dosage_tokens(aug)) == orig_dosages
        assert DOSAGE_PATTERN.search(aug) is not None
