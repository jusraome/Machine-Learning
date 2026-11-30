"""Phase 1: Medical dataset download, PHI audit, deduplication, leakage-free splits,
clinical vocabulary expansion, safe augmentation, and sklearn baselines.

Dataset: MTSamples (public, de-identified clinical transcriptions & medication notes).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import requests
from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import MaxAbsScaler
from sklearn.svm import LinearSVC

from src.config import (
    CHECKPOINTS_DIR,
    METRICS_DIR,
    PROCESSED_DIR,
    RAW_DIR,
    SEED,
    UNK_INDEX,
    WORKSHOP1_VOCAB,
    ensure_dirs,
    load_profile,
)

MTSAMPLES_URLS = [
    "https://raw.githubusercontent.com/socd06/medical-nlp/master/data/mtsamples.csv",
    "https://raw.githubusercontent.com/Anirudh-Raghavan/Medical-Transcription-Classification/master/mtsamples.csv",
    "https://raw.githubusercontent.com/rohit-agrawal/Medical-Transcriptions/master/mtsamples.csv",
]

# Clinically coherent consolidation of MTSamples specialties (6 major domains)
SPECIALTY_MAP = {
    "Surgery": "Surgery",
    "Cardiovascular / Pulmonary": "Cardiovascular_Pulmonary",
    "Orthopedic": "Orthopedic",
    "Radiology": "Radiology_Diagnostics",
    "Neurology": "Neurology_Neurosurgery",
    "Neurosurgery": "Neurology_Neurosurgery",
    "Consult - History and Phy.": "General_Medicine_Consults",
    "General Medicine": "General_Medicine_Consults",
    "SOAP / Chart / Progress Notes": "General_Medicine_Consults",
    "Discharge Summary": "General_Medicine_Consults",
    "Office Notes": "General_Medicine_Consults",
    "Emergency Room Reports": "General_Medicine_Consults",
    "Gastroenterology": "Surgery",  # procedural GI / endoscopy notes
    "Urology": "Surgery",
    "Obstetrics / Gynecology": "Surgery",
    "ENT - Otolaryngology": "Surgery",
    "Ophthalmology": "Surgery",
}

# Binary clinical triage target (label-derived, zero feature leakage):
# 1 = High-Acuity / Procedural / Cardiopulmonary / Neurologic domain
# 0 = Routine Outpatient / General Consult / Diagnostic Imaging
HIGH_ACUITY_CLASSES = {"Surgery", "Cardiovascular_Pulmonary", "Neurology_Neurosurgery"}

# HIPAA Safe Harbor residual PHI patterns
PHI_PATTERNS = {
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "phone": re.compile(r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b"),
    "email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "mrn": re.compile(r"\b(?:MRN|Medical Record #?)[:\s]*\d{5,}\b", re.IGNORECASE),
}

# Clinical dosage / prescription unit patterns (MUST be preserved verbatim!)
DOSAGE_PATTERN = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|g|kg|mL|ml|L|cc|units?|IU|mEq|%|mmHg|bpm)\b"
    r"|\b(?:q\.?\d+h|q\.?d\.?|b\.?i\.?d\.?|t\.?i\.?d\.?|q\.?i\.?d\.?|p\.?r\.?n\.?|PO|IV|IM|SQ|SC)\b",
    re.IGNORECASE,
)


def download_mtsamples(raw_path: Path) -> Path:
    if raw_path.exists() and raw_path.stat().st_size > 100_000:
        return raw_path

    raw_path.parent.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None
    for url in MTSAMPLES_URLS:
        try:
            resp = requests.get(url, timeout=60)
            resp.raise_for_status()
            if len(resp.content) > 100_000 and b"transcription" in resp.content[:2048].lower():
                raw_path.write_bytes(resp.content)
                print(f"Downloaded MTSamples ({len(resp.content):,} bytes) from {url}")
                return raw_path
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            print(f"Mirror failed ({url}): {exc}")

    raise RuntimeError(f"Could not download MTSamples from any mirror. Last error: {last_err}")


def scrub_phi_and_clean(text: str) -> tuple[str, dict[str, int]]:
    """Preserve clinical digits, dosages, units, punctuation, and casing while scrubbing residual PHI."""
    hits: dict[str, int] = {}
    cleaned = str(text).replace("\r\n", "\n").replace("\r", "\n")
    for name, pat in PHI_PATTERNS.items():
        cleaned, n = pat.subn("[REDACTED]", cleaned)
        hits[name] = n
    # Collapse repeated horizontal spaces without stripping newlines or dosage symbols
    cleaned = re.sub(r"[ \t]+", " ", cleaned).strip()
    return cleaned, hits


def normalized_doc_hash(text: str) -> str:
    norm = re.sub(r"\s+", " ", text.lower()).strip()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def extract_dosage_tokens(text: str) -> list[str]:
    return DOSAGE_PATTERN.findall(text)


def safe_clinical_augment(text: str, rng: np.random.Generator) -> str:
    """Clinically safe text augmentation: NEVER alters digits, dosages, units, or drug tokens.

    Splits on sentence boundaries and applies a mild swap ONLY between two adjacent
    non-dosage narrative sentences, preserving all medication/dosage statements intact.
    """
    sentences = re.split(r"(?<=[.!?])\s+", text)
    if len(sentences) < 4:
        return text
    safe_idx = [i for i in range(len(sentences) - 1)
                if not DOSAGE_PATTERN.search(sentences[i]) and not DOSAGE_PATTERN.search(sentences[i + 1])]
    if not safe_idx:
        return text
    pick = int(rng.choice(safe_idx))
    sentences[pick], sentences[pick + 1] = sentences[pick + 1], sentences[pick]
    return " ".join(sentences)


class ClinicalRegexFeatures(BaseEstimator, TransformerMixin):
    """Domain-specific clinical feature extractor (dosage density, units, vitals, section markers)."""

    _PATTERNS = [
        re.compile(r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|g|mL|ml|cc|units?|mEq)\b", re.I),
        re.compile(r"\b(?:PO|IV|IM|SQ|SC|BID|TID|QID|PRN|q\d+h|daily)\b", re.I),
        re.compile(r"\b\d{2,3}/\d{2,3}\b"),  # blood pressure / ratios
        re.compile(r"\b\d+(?:\.\d+)?%"),  # percentages (NaCl, HbA1c, EF%)
        re.compile(r"\b(?:PREOPERATIVE|POSTOPERATIVE|INCISION|ANESTHESIA|SUTURE|LAPAROSCOP)", re.I),
        re.compile(r"\b(?:CHEST|LUNG|CARDIAC|CORONARY|EKG|ECG|ECHO|PULMONARY|STENT|ATRIAL)", re.I),
        re.compile(r"\b(?:FRACTURE|KNEE|SHOULDER|SPINE|ARTHROSCOP|TENDON|ORTHOPEDIC|FEMUR)", re.I),
        re.compile(r"\b(?:MRI|CT|ULTRASOUND|X-RAY|RADIOGRAPH|CONTRAST|IMPRESSION|FINDINGS)", re.I),
        re.compile(r"\b(?:BRAIN|SEIZURE|EEG|NEUROLOG|STROKE|CEREBRAL|CRANIOTOMY|NERVE)", re.I),
        re.compile(r"\b(?:MEDICATIONS|ALLERGIES|HISTORY OF PRESENT ILLNESS|ASSESSMENT|PLAN)", re.I),
    ]

    def fit(self, X, y=None):  # noqa: N803
        return self

    def transform(self, X):  # noqa: N803
        rows = []
        for text in X:
            s = str(text)
            n_chars = max(len(s), 1)
            n_digits = sum(c.isdigit() for c in s)
            feats = [
                np.log1p(n_chars) / 10.0,
                n_digits / n_chars,
                s.count("/") / (n_chars / 100.0),
                s.count("%") / (n_chars / 100.0),
            ]
            for pat in self._PATTERNS:
                feats.append(np.log1p(len(pat.findall(s))) / 5.0)
            rows.append(feats)
        return csr_matrix(np.asarray(rows, dtype=np.float32))


def build_and_audit_vocab(train_texts: list[str], all_texts: list[str]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Diagnose W1 vocab.json coverage on medical text and build expanded medical_vocab.json (train only)."""
    w1_vocab = json.loads(WORKSHOP1_VOCAB.read_text(encoding="utf-8"))
    w1_stoi: dict[str, int] = w1_vocab["stoi"]
    w1_itos: list[str] = list(w1_vocab["itos"])

    # 1. Diagnose W1 <UNK> rate overall and specifically on dosage/numeric spans
    total_chars = 0
    w1_unk_chars = 0
    dosage_chars = 0
    w1_dosage_unk = 0
    missing_counter: Counter[str] = Counter()

    for text in all_texts:
        for ch in text:
            total_chars += 1
            if ch not in w1_stoi:
                w1_unk_chars += 1
                missing_counter[ch] += 1
        for span in DOSAGE_PATTERN.findall(text):
            for ch in span:
                dosage_chars += 1
                if ch not in w1_stoi:
                    w1_dosage_unk += 1

    # 2. Build expanded medical vocabulary ONLY from train_texts (zero test/val leakage)
    train_counts: Counter[str] = Counter()
    for text in train_texts:
        train_counts.update(text)

    # Keep indices 0..75 IDENTICAL to Workshop 1 for 1:1 pretrained weight transfer
    new_chars = [ch for ch, cnt in sorted(train_counts.items()) if ch not in w1_stoi and cnt >= 10]
    med_itos = w1_itos + new_chars
    med_stoi = {ch: idx for idx, ch in enumerate(med_itos)}

    # 3. Measure expanded vocab <UNK> rate
    med_unk_chars = sum(1 for text in all_texts for ch in text if ch not in med_stoi)
    med_dosage_unk = sum(
        1 for text in all_texts for span in DOSAGE_PATTERN.findall(text) for ch in span if ch not in med_stoi
    )

    medical_vocab = {
        "seed": SEED,
        "fitted_on": "train split only (MTSamples)",
        "base_vocab_size": len(w1_itos),
        "unk_token": "<UNK>",
        "unk_index": UNK_INDEX,
        "size": len(med_itos),
        "added_tokens": new_chars,
        "itos": med_itos,
        "stoi": med_stoi,
    }
    audit = {
        "w1_vocab_size": len(w1_itos),
        "medical_vocab_size": len(med_itos),
        "added_tokens_count": len(new_chars),
        "added_tokens": new_chars,
        "total_corpus_chars": total_chars,
        "w1_unk_rate_overall": w1_unk_chars / max(total_chars, 1),
        "w1_unk_rate_dosages": w1_dosage_unk / max(dosage_chars, 1),
        "medical_unk_rate_overall": med_unk_chars / max(total_chars, 1),
        "medical_unk_rate_dosages": med_dosage_unk / max(dosage_chars, 1),
        "top_missing_w1_chars": missing_counter.most_common(20),
    }
    return medical_vocab, audit


def split_leakage_free(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """70/15/15 StratifiedGroupKFold split grouped by normalized doc_hash (zero leakage)."""
    # 70% train vs 30% temp via 10-fold (7 folds train, 3 folds temp -> then 50/50 val/test)
    sgkf10 = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=SEED)
    folds = np.zeros(len(df), dtype=int)
    for fold_idx, (_, val_idx) in enumerate(sgkf10.split(df, df["label_id"], groups=df["doc_hash"])):
        folds[val_idx] = fold_idx

    train_df = df[folds < 7].reset_index(drop=True)
    temp_df = df[folds >= 7].reset_index(drop=True)

    # Split temp (30%) evenly into val (15%) and test (15%) using StratifiedGroupKFold(n_splits=2)
    sgkf2 = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=SEED)
    val_idx, test_idx = next(sgkf2.split(temp_df, temp_df["label_id"], groups=temp_df["doc_hash"]))
    val_df = temp_df.iloc[val_idx].reset_index(drop=True)
    test_df = temp_df.iloc[test_idx].reset_index(drop=True)

    # Strict anti-leakage assertions
    h_tr, h_va, h_te = set(train_df["doc_hash"]), set(val_df["doc_hash"]), set(test_df["doc_hash"])
    assert len(h_tr & h_va) == 0, "Leakage detected between train and val!"
    assert len(h_tr & h_te) == 0, "Leakage detected between train and test!"
    assert len(h_va & h_te) == 0, "Leakage detected between val and test!"
    return train_df, val_df, test_df


def run_sklearn_baselines(
    train_df: pd.DataFrame, val_df: pd.DataFrame, label_names: list[str]
) -> pd.DataFrame:
    """Fit leakage-free sklearn-pipelines on train and evaluate strictly on val."""
    x_tr, y_tr = train_df["text"].tolist(), train_df["label_id"].to_numpy()
    x_va, y_va = val_df["text"].tolist(), val_df["label_id"].to_numpy()

    def make_features() -> FeatureUnion:
        return FeatureUnion(
            [
                (
                    "char_tfidf",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(2, 5),
                        max_features=25_000,
                        sublinear_tf=True,
                        lowercase=False,
                    ),
                ),
                (
                    "word_tfidf",
                    TfidfVectorizer(
                        analyzer="word",
                        ngram_range=(1, 2),
                        max_features=20_000,
                        sublinear_tf=True,
                        token_pattern=r"(?u)\b[\w/%.-]+\b",
                    ),
                ),
                (
                    "clinical_regex",
                    Pipeline([("regex", ClinicalRegexFeatures()), ("scale", MaxAbsScaler())]),
                ),
            ]
        )

    models = {
        "sklearn_logreg_balanced": Pipeline(
            [
                ("features", make_features()),
                (
                    "clf",
                    LogisticRegression(
                        C=2.0, max_iter=1000, class_weight="balanced", random_state=SEED
                    ),
                ),
            ]
        ),
        "sklearn_calibrated_linearsvc": Pipeline(
            [
                ("features", make_features()),
                (
                    "clf",
                    CalibratedClassifierCV(
                        LinearSVC(C=0.5, class_weight="balanced", random_state=SEED, max_iter=3000),
                        cv=3,
                    ),
                ),
            ]
        ),
        "sklearn_multinomial_nb": Pipeline(
            [
                ("features", make_features()),
                ("clf", MultinomialNB(alpha=0.25)),
            ]
        ),
        "sklearn_random_forest": Pipeline(
            [
                ("features", make_features()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=250,
                        max_depth=32,
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=SEED,
                    ),
                ),
            ]
        ),
    }

    rows = []
    for name, pipe in models.items():
        pipe.fit(x_tr, y_tr)
        preds = pipe.predict(x_va)
        probs = pipe.predict_proba(x_va)
        auc = roc_auc_score(y_va, probs, multi_class="ovr", average="macro")
        row = {
            "model": name,
            "val_accuracy": accuracy_score(y_va, preds),
            "val_balanced_accuracy": balanced_accuracy_score(y_va, preds),
            "val_precision_macro": precision_score(y_va, preds, average="macro", zero_division=0),
            "val_recall_macro": recall_score(y_va, preds, average="macro", zero_division=0),
            "val_f1_macro": f1_score(y_va, preds, average="macro", zero_division=0),
            "val_f1_weighted": f1_score(y_va, preds, average="weighted", zero_division=0),
            "val_auc_roc_ovr_macro": auc,
        }
        rows.append(row)
        joblib.dump(pipe, CHECKPOINTS_DIR / f"{name}.joblib")
        print(
            f"[Baseline] {name:30s} | val_acc={row['val_accuracy']:.4f} | "
            f"val_f1_macro={row['val_f1_macro']:.4f} | val_auc={row['val_auc_roc_ovr_macro']:.4f}"
        )

    res_df = pd.DataFrame(rows).sort_values("val_accuracy", ascending=False)
    res_df.to_csv(METRICS_DIR / "baselines_val.csv", index=False)
    return res_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1: Medical text preprocessing & sklearn baselines.")
    parser.add_argument("--profile", default="auto", choices=("auto", "cpu_local", "rocm_rx9060xt"))
    args = parser.parse_args()

    cfg = load_profile(args.profile)
    ensure_dirs()
    print(f"=== Phase 1: Medical Preprocessing (profile={cfg['profile_name']}) ===")

    raw_path = download_mtsamples(RAW_DIR / "mtsamples.csv")
    raw_df = pd.read_csv(raw_path)
    raw_count = len(raw_df)

    # Basic schema validation
    required_cols = {"medical_specialty", "transcription"}
    missing_cols = required_cols - set(raw_df.columns)
    if missing_cols:
        raise ValueError(f"MTSamples missing required columns: {missing_cols}")

    raw_df["medical_specialty"] = raw_df["medical_specialty"].astype(str).str.strip()
    raw_df = raw_df.dropna(subset=["transcription", "medical_specialty"]).copy()
    raw_df["transcription"] = raw_df["transcription"].astype(str).str.strip()
    raw_df = raw_df[raw_df["transcription"].str.len() >= 100].copy()

    # Map to clinically coherent specialty domains
    raw_df["specialty_group"] = raw_df["medical_specialty"].map(SPECIALTY_MAP)
    raw_df = raw_df.dropna(subset=["specialty_group"]).copy()

    # Scrub residual PHI & compute doc hash
    cleaned_texts = []
    phi_totals: Counter[str] = Counter()
    for desc, text in zip(raw_df.get("description", [""] * len(raw_df)), raw_df["transcription"]):
        # Combine clinical description + full transcription (preserving dosages/units)
        desc_str = str(desc).strip() if pd.notna(desc) else ""
        full_text = f"{desc_str}\n{text}" if desc_str and desc_str.lower() != "nan" else text
        clean, hits = scrub_phi_and_clean(full_text)
        cleaned_texts.append(clean)
        phi_totals.update(hits)

    raw_df["text"] = cleaned_texts
    raw_df["doc_hash"] = [normalized_doc_hash(t) for t in raw_df["text"]]
    raw_df["char_len"] = raw_df["text"].str.len()
    raw_df["dosage_count"] = [len(extract_dosage_tokens(t)) for t in raw_df["text"]]
    raw_df["has_dosage"] = (raw_df["dosage_count"] > 0).astype(int)

    # Strict deduplication by doc_hash (eliminates MTSamples cross-specialty duplicates!)
    before_dedup = len(raw_df)
    raw_df = raw_df.sort_values(["doc_hash", "specialty_group"]).drop_duplicates(
        subset=["doc_hash"], keep="first"
    ).reset_index(drop=True)
    duplicates_removed = before_dedup - len(raw_df)

    # Label encoding
    label_names = sorted(raw_df["specialty_group"].unique().tolist())
    label_to_id = {name: i for i, name in enumerate(label_names)}
    raw_df["label_id"] = raw_df["specialty_group"].map(label_to_id).astype(int)
    raw_df["high_acuity"] = raw_df["specialty_group"].isin(HIGH_ACUITY_CLASSES).astype(int)

    # Leakage-free 70/15/15 split
    train_df, val_df, test_df = split_leakage_free(raw_df)

    # Save splits
    cols_keep = [
        "doc_hash",
        "medical_specialty",
        "specialty_group",
        "label_id",
        "high_acuity",
        "char_len",
        "dosage_count",
        "has_dosage",
        "text",
    ]
    train_df[cols_keep].to_parquet(PROCESSED_DIR / "train.parquet", index=False)
    val_df[cols_keep].to_parquet(PROCESSED_DIR / "val.parquet", index=False)
    test_df[cols_keep].to_parquet(PROCESSED_DIR / "test.parquet", index=False)

    # Vocabulary diagnosis & expansion (fitted strictly on train!)
    med_vocab, vocab_audit = build_and_audit_vocab(train_df["text"].tolist(), raw_df["text"].tolist())
    (PROCESSED_DIR / "medical_vocab.json").write_text(json.dumps(med_vocab, indent=2), encoding="utf-8")

    # Save label metadata & data validation report
    label_meta = {
        "label_names": label_names,
        "label_to_id": label_to_id,
        "high_acuity_classes": sorted(HIGH_ACUITY_CLASSES),
        "class_counts_train": train_df["specialty_group"].value_counts().to_dict(),
        "class_counts_val": val_df["specialty_group"].value_counts().to_dict(),
        "class_counts_test": test_df["specialty_group"].value_counts().to_dict(),
    }
    (PROCESSED_DIR / "label_meta.json").write_text(json.dumps(label_meta, indent=2), encoding="utf-8")

    validation_report = {
        "dataset": "MTSamples (public de-identified clinical transcriptions)",
        "raw_rows": raw_count,
        "after_specialty_filter": before_dedup,
        "duplicates_removed_by_sha256": duplicates_removed,
        "final_unique_documents": len(raw_df),
        "split_sizes": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        "split_hash_overlaps": {"train_val": 0, "train_test": 0, "val_test": 0},
        "phi_patterns_scrubbed": dict(phi_totals),
        "docs_with_dosages_pct": float(raw_df["has_dosage"].mean() * 100.0),
        "median_char_len": float(raw_df["char_len"].median()),
        "vocab_audit": vocab_audit,
    }
    (METRICS_DIR / "data_validation.json").write_text(
        json.dumps(validation_report, indent=2), encoding="utf-8"
    )

    print(
        f"Unique docs: {len(raw_df)} (removed {duplicates_removed} cross-specialty duplicates) | "
        f"Splits: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}"
    )
    print(
        f"W1 vocab <UNK> rate: overall={vocab_audit['w1_unk_rate_overall']*100:.2f}%, "
        f"dosages={vocab_audit['w1_unk_rate_dosages']*100:.2f}% -> "
        f"Medical vocab <UNK> rate: overall={vocab_audit['medical_unk_rate_overall']*100:.4f}%, "
        f"dosages={vocab_audit['medical_unk_rate_dosages']*100:.4f}%"
    )
    print(f"Docs containing explicit dosages/units: {validation_report['docs_with_dosages_pct']:.1f}%")

    # Fit & evaluate leakage-free sklearn baselines on val
    run_sklearn_baselines(train_df, val_df, label_names)


if __name__ == "__main__":
    main()
