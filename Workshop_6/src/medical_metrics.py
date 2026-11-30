"""Phase 4: Comprehensive clinical evaluation metrics, calibration (ECE/Brier),
Decision Curve Analysis (Net Benefit), threshold operating points, bootstrap 95% CIs,
and fairness / hidden stratification auditing.
"""
from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def multiclass_clinical_metrics(
    y_true: np.ndarray, probs: np.ndarray, label_names: list[str]
) -> dict[str, Any]:
    """Compute multiclass Accuracy, F1, Sensitivity, Specificity, PPV, NPV, AUC-ROC, PR-AUC, ECE, Brier."""
    y_pred = probs.argmax(axis=-1)
    n_classes = len(label_names)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))

    per_class = {}
    sens_list, spec_list, ppv_list, npv_list, pr_auc_list = [], [], [], [], []
    y_onehot = np.eye(n_classes)[y_true]

    for c, name in enumerate(label_names):
        tp = float(cm[c, c])
        fn = float(cm[c, :].sum() - tp)
        fp = float(cm[:, c].sum() - tp)
        tn = float(cm.sum() - tp - fn - fp)

        sens = tp / max(tp + fn, 1.0)
        spec = tn / max(tn + fp, 1.0)
        ppv = tp / max(tp + fp, 1.0)
        npv = tn / max(tn + fn, 1.0)
        pr_c = float(average_precision_score(y_onehot[:, c], probs[:, c]))
        auc_c = float(roc_auc_score(y_onehot[:, c], probs[:, c]))

        sens_list.append(sens)
        spec_list.append(spec)
        ppv_list.append(ppv)
        npv_list.append(npv)
        pr_auc_list.append(pr_c)

        per_class[name] = {
            "support": int(tp + fn),
            "sensitivity": sens,
            "specificity": spec,
            "ppv": ppv,
            "npv": npv,
            "f1": float(2 * tp / max(2 * tp + fp + fn, 1.0)),
            "auc_roc": auc_c,
            "pr_auc": pr_c,
        }

    # Multiclass Brier & ECE (confidence-based 10 bins)
    brier_mc = float(np.mean(np.sum((probs - y_onehot) ** 2, axis=1)))
    ece = expected_calibration_error(y_true, probs)

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "sensitivity_macro": float(np.mean(sens_list)),
        "specificity_macro": float(np.mean(spec_list)),
        "ppv_macro": float(np.mean(ppv_list)),
        "npv_macro": float(np.mean(npv_list)),
        "auc_roc_ovr_macro": float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro")),
        "pr_auc_macro": float(np.mean(pr_auc_list)),
        "brier_multiclass": brier_mc,
        "ece_10bin": ece,
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
    }


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    conf = probs.max(axis=-1)
    preds = probs.argmax(axis=-1)
    acc = (preds == y_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (conf > bins[i]) & (conf <= bins[i + 1]) if i > 0 else (conf >= bins[i]) & (conf <= bins[i + 1])
        if mask.any():
            ece += (mask.mean()) * abs(acc[mask].mean() - conf[mask].mean())
    return float(ece)


def binary_metrics_at_threshold(y_bin: np.ndarray, p_pos: np.ndarray, thr: float) -> dict[str, float]:
    pred = (p_pos >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_bin, pred, labels=[0, 1]).ravel()
    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    ppv = tp / max(tp + fp, 1)
    npv = tn / max(tn + fn, 1)
    return {
        "threshold": float(thr),
        "accuracy": float((tp + tn) / max(len(y_bin), 1)),
        "sensitivity": float(sens),
        "specificity": float(spec),
        "ppv": float(ppv),
        "npv": float(npv),
        "f1": float(2 * tp / max(2 * tp + fp + fn, 1)),
        "youden_j": float(sens + spec - 1.0),
    }


def clinical_threshold_analysis(y_bin: np.ndarray, p_pos: np.ndarray) -> dict[str, Any]:
    """Evaluate screening (sens>=0.90), Youden-optimal, default (0.50), and confirmation (spec>=0.90) points."""
    grid = np.linspace(0.02, 0.98, 97)
    curve = [binary_metrics_at_threshold(y_bin, p_pos, float(t)) for t in grid]

    default_pt = binary_metrics_at_threshold(y_bin, p_pos, 0.50)
    youden_pt = max(curve, key=lambda r: r["youden_j"])

    # Highest specificity among thresholds achieving sensitivity >= 0.90
    screen_cands = [r for r in curve if r["sensitivity"] >= 0.90]
    screening_pt = max(screen_cands, key=lambda r: r["specificity"]) if screen_cands else curve[0]

    # Highest sensitivity among thresholds achieving specificity >= 0.90
    confirm_cands = [r for r in curve if r["specificity"] >= 0.90]
    confirm_pt = max(confirm_cands, key=lambda r: r["sensitivity"]) if confirm_cands else curve[-1]

    return {
        "auc_roc": float(roc_auc_score(y_bin, p_pos)),
        "pr_auc": float(average_precision_score(y_bin, p_pos)),
        "brier": float(brier_score_loss(y_bin, p_pos)),
        "operating_points": {
            "screening_alert_sens90": screening_pt,
            "youden_optimal": youden_pt,
            "default_050": default_pt,
            "confirmation_spec90": confirm_pt,
        },
        "threshold_grid": curve,
    }


def decision_curve_analysis(y_bin: np.ndarray, p_pos: np.ndarray) -> pd.DataFrame:
    """Decision Curve Analysis (Vickers & Elkin, 2006): Net Benefit across clinical thresholds."""
    n = len(y_bin)
    prev = float(y_bin.mean())
    rows = []
    for pt in np.linspace(0.05, 0.80, 31):
        odds = pt / (1.0 - pt)
        pred = (p_pos >= pt).astype(int)
        tp = float(((pred == 1) & (y_bin == 1)).sum())
        fp = float(((pred == 1) & (y_bin == 0)).sum())
        nb_model = (tp / n) - (fp / n) * odds
        nb_all = prev - (1.0 - prev) * odds
        rows.append(
            {
                "threshold": float(pt),
                "net_benefit_model": float(nb_model),
                "net_benefit_treat_all": float(nb_all),
                "net_benefit_treat_none": 0.0,
            }
        )
    return pd.DataFrame(rows)


def bootstrap_confidence_intervals(
    y_true: np.ndarray, probs: np.ndarray, y_bin: np.ndarray, p_pos: np.ndarray, n_boot: int = 1000, seed: int = 42
) -> dict[str, list[float]]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    accs, f1s, aucs, bin_aucs = [], [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        pr = probs[idx]
        yb = y_bin[idx]
        pb = p_pos[idx]
        yp = pr.argmax(axis=-1)
        accs.append(accuracy_score(yt, yp))
        f1s.append(f1_score(yt, yp, average="macro", zero_division=0))
        if len(np.unique(yt)) == probs.shape[1]:
            aucs.append(roc_auc_score(yt, pr, multi_class="ovr", average="macro"))
        if len(np.unique(yb)) == 2:
            bin_aucs.append(roc_auc_score(yb, pb))

    def ci95(vals: list[float]) -> list[float]:
        return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]

    return {
        "accuracy_95ci": ci95(accs),
        "f1_macro_95ci": ci95(f1s),
        "auc_roc_ovr_95ci": ci95(aucs),
        "high_acuity_auc_95ci": ci95(bin_aucs),
    }


def hidden_stratification_audit(
    test_df: pd.DataFrame, y_true: np.ndarray, probs: np.ndarray
) -> pd.DataFrame:
    """Disaggregated fairness & hidden stratification audit across length, dosages, and demographic cues."""
    preds = probs.argmax(axis=-1)
    df = test_df.copy()
    df["y_true"] = y_true
    df["y_pred"] = preds
    df["correct"] = (preds == y_true).astype(int)

    # Length quartiles
    df["len_quartile"] = pd.qcut(df["char_len"], q=4, labels=["Q1_short", "Q2_med_short", "Q3_med_long", "Q4_long"])

    # Textual sex cue (when explicitly documented in de-identified note)
    def sex_cue(text: str) -> str:
        low = text.lower()
        has_f = bool(re.search(r"\b(female|woman|she|her|pregnant|uterus|ovarian)\b", low))
        has_m = bool(re.search(r"\b(male|man|he|his|prostate|testicular)\b", low))
        if has_f and not has_m:
            return "female_mention"
        if has_m and not has_f:
            return "male_mention"
        return "unspecified_or_both"

    # Textual age band cue
    def age_cue(text: str) -> str:
        m = re.search(r"\b(\d{1,2})[- ]year[- ]old\b", text.lower())
        if not m:
            return "age_unspecified"
        age = int(m.group(1))
        if age < 40:
            return "age_under_40"
        if age < 65:
            return "age_40_to_64"
        return "age_65_plus"

    df["sex_subgroup"] = [sex_cue(t) for t in df["text"]]
    df["age_subgroup"] = [age_cue(t) for t in df["text"]]
    df["dosage_subgroup"] = np.where(df["has_dosage"] == 1, "with_dosages", "no_dosages")

    rows = []
    for axis in ("specialty_group", "len_quartile", "dosage_subgroup", "sex_subgroup", "age_subgroup"):
        for val, sub in df.groupby(axis, observed=False):
            if len(sub) < 5:
                continue
            rows.append(
                {
                    "axis": axis,
                    "subgroup": str(val),
                    "n": int(len(sub)),
                    "accuracy": float(sub["correct"].mean()),
                    "f1_weighted": float(f1_score(sub["y_true"], sub["y_pred"], average="weighted", zero_division=0)),
                    "precision_weighted": float(
                        precision_score(sub["y_true"], sub["y_pred"], average="weighted", zero_division=0)
                    ),
                    "recall_weighted": float(
                        recall_score(sub["y_true"], sub["y_pred"], average="weighted", zero_division=0)
                    ),
                }
            )
    return pd.DataFrame(rows)
