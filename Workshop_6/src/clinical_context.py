"""Leakage-free full-document clinical context encoder (TF-IDF + TruncatedSVD + ClinicalRegex)
fitted strictly on the training split and fused into MedicalCharTransformerClassifier.
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import SEED
from src.medical_preprocessing import ClinicalRegexFeatures


def load_sklearn_pipeline(path: Path):
    """Safely load sklearn pipelines even when ClinicalRegexFeatures was pickled under __main__."""
    main_mod = sys.modules.get("__main__")
    if main_mod is not None and not hasattr(main_mod, "ClinicalRegexFeatures"):
        setattr(main_mod, "ClinicalRegexFeatures", ClinicalRegexFeatures)
    return joblib.load(path)


class ClinicalContextEncoder:
    """Extracts 142-dim standardized full-note clinical context (128 SVD + 14 clinical regex)."""

    def __init__(self, svd_dim: int = 128, seed: int = SEED):
        self.svd_dim = svd_dim
        self.seed = seed
        self.text_pipe = Pipeline(
            [
                (
                    "tfidf",
                    FeatureUnion(
                        [
                            (
                                "char",
                                TfidfVectorizer(
                                    analyzer="char_wb",
                                    ngram_range=(3, 5),
                                    max_features=25_000,
                                    sublinear_tf=True,
                                    lowercase=False,
                                ),
                            ),
                            (
                                "word",
                                TfidfVectorizer(
                                    analyzer="word",
                                    ngram_range=(1, 2),
                                    max_features=20_000,
                                    sublinear_tf=True,
                                    token_pattern=r"(?u)\b[\w/%.-]+\b",
                                ),
                            ),
                        ]
                    ),
                ),
                ("svd", TruncatedSVD(n_components=svd_dim, random_state=seed)),
            ]
        )
        self.regex = ClinicalRegexFeatures()
        self.scaler = StandardScaler()

    def fit(self, train_texts: list[str]) -> "ClinicalContextEncoder":
        svd_feats = self.text_pipe.fit_transform(train_texts)
        reg_feats = self.regex.fit_transform(train_texts).toarray()
        comb = np.hstack([svd_feats, reg_feats]).astype(np.float32)
        self.scaler.fit(comb)
        return self

    def transform(self, texts: list[str]) -> np.ndarray:
        svd_feats = self.text_pipe.transform(texts)
        reg_feats = self.regex.transform(texts).toarray()
        comb = np.hstack([svd_feats, reg_feats]).astype(np.float32)
        return self.scaler.transform(comb).astype(np.float32)
