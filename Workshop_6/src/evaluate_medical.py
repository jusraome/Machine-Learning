"""Phase 4: Final held-out TEST set evaluation (test split unlocked ONLY here),
clinical plots (ROC, PR, Calibration, DCA, Confusion Matrix, Hidden Stratification),
and Master Comparative Table (W1-W6 + published clinical NLP benchmarks).
"""
from __future__ import annotations

import argparse
import json

import joblib
import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import precision_recall_curve, roc_curve

from src.clinical_context import load_sklearn_pipeline
from src.config import (
    CHECKPOINTS_DIR,
    FIGURES_DIR,
    METRICS_DIR,
    PROCESSED_DIR,
    ensure_dirs,
    load_profile,
)
from src.device import resolve_device, seed_everything
from src.medical_metrics import (
    bootstrap_confidence_intervals,
    clinical_threshold_analysis,
    decision_curve_analysis,
    hidden_stratification_audit,
    multiclass_clinical_metrics,
)
from src.medical_preprocessing import HIGH_ACUITY_CLASSES
from src.transfer import (
    CharTransformerBackbone,
    MedicalCharTransformerClassifier,
    encode_doc_multi_window,
    encode_lm_windows,
    evaluate_lm_model,
    predict_classifier,
)


def plot_clinical_figures(
    y_true: np.ndarray,
    probs_ens: np.ndarray,
    probs_tr: np.ndarray,
    y_bin: np.ndarray,
    p_pos_ens: np.ndarray,
    p_pos_tr: np.ndarray,
    dca_df: pd.DataFrame,
    strat_df: pd.DataFrame,
    label_names: list[str],
) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", font_scale=1.05)

    # 1. Confusion matrix (normalized + counts)
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(y_true, probs_ens.argmax(axis=-1))
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    short_names = [n.replace("_", "\n") for n in label_names]
    fig, ax = plt.subplots(figsize=(8.5, 6.8))
    sns.heatmap(
        cm_norm,
        annot=np.array([[f"{cm[i, j]}\n({cm_norm[i, j]*100:.1f}%)" for j in range(len(label_names))] for i in range(len(label_names))]),
        fmt="",
        cmap="Blues",
        xticklabels=short_names,
        yticklabels=short_names,
        ax=ax,
    )
    ax.set_xlabel("Predicted Clinical Specialty")
    ax.set_ylabel("True Clinical Specialty")
    ax.set_title("Workshop 6 Test Set Confusion Matrix (Calibrated Neural-Lexical Fusion)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "confusion_matrix_test.png", dpi=220)
    plt.close(fig)

    # 2. High-Acuity ROC & PR Curves
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    for label, p_pos, color in [
        ("Polished W2→W6 Transformer", p_pos_tr, "#2b6cb0"),
        ("Calibrated Neural-Lexical Fusion", p_pos_ens, "#c53030"),
    ]:
        fpr, tpr, _ = roc_curve(y_bin, p_pos)
        prec, rec, _ = precision_recall_curve(y_bin, p_pos)
        axes[0].plot(fpr, tpr, lw=2.2, label=label, color=color)
        axes[1].plot(rec, prec, lw=2.2, label=label, color=color)

    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5, label="Chance")
    axes[0].set_title("High-Acuity Clinical Triage — ROC Curve")
    axes[0].set_xlabel("1 - Specificity (False Positive Rate)")
    axes[0].set_ylabel("Sensitivity (True Positive Rate)")
    axes[0].legend(loc="lower right")

    axes[1].axhline(y_bin.mean(), color="k", linestyle="--", alpha=0.5, label="Prevalence")
    axes[1].set_title("High-Acuity Clinical Triage — Precision-Recall Curve")
    axes[1].set_xlabel("Sensitivity (Recall)")
    axes[1].set_ylabel("PPV (Precision)")
    axes[1].legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "roc_pr_curves_test.png", dpi=220)
    plt.close(fig)

    # 3. Calibration Reliability Diagram + Decision Curve Analysis
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    for label, probs, color in [
        ("Polished W2→W6 Transformer", probs_tr, "#2b6cb0"),
        ("Calibrated Neural-Lexical Fusion", probs_ens, "#c53030"),
    ]:
        conf = probs.max(axis=-1)
        correct = (probs.argmax(axis=-1) == y_true).astype(float)
        bins = np.linspace(0, 1, 11)
        bx, by = [], []
        for i in range(10):
            m = (conf >= bins[i]) & (conf <= bins[i + 1])
            if m.sum() >= 3:
                bx.append(conf[m].mean())
                by.append(correct[m].mean())
        axes[0].plot(bx, by, "o-", lw=2, label=label, color=color)
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.6, label="Perfect Calibration")
    axes[0].set_title("Reliability Diagram (Test Calibration)")
    axes[0].set_xlabel("Mean Predicted Confidence")
    axes[0].set_ylabel("Observed Accuracy")
    axes[0].legend(loc="upper left")

    axes[1].plot(dca_df["threshold"], dca_df["net_benefit_model"], lw=2.4, color="#c53030", label="W6 Clinical Model")
    axes[1].plot(dca_df["threshold"], dca_df["net_benefit_treat_all"], "--", color="#4a5568", label="Treat All")
    axes[1].plot(dca_df["threshold"], dca_df["net_benefit_treat_none"], ":", color="#2d3748", label="Treat None")
    axes[1].set_ylim(-0.05, max(dca_df["net_benefit_model"].max() + 0.08, 0.6))
    axes[1].set_title("Decision Curve Analysis (High-Acuity Triage)")
    axes[1].set_xlabel("Clinical Threshold Probability ($p_t$)")
    axes[1].set_ylabel("Net Benefit")
    axes[1].legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "calibration_dca_test.png", dpi=220)
    plt.close(fig)

    # 4. Hidden Stratification Bar Chart
    sub = strat_df[strat_df["axis"].isin(["specialty_group", "len_quartile", "dosage_subgroup"])].copy()
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    sns.barplot(data=sub, y="subgroup", x="accuracy", hue="axis", dodge=False, ax=ax, palette="Set2")
    ax.axvline(float((probs_ens.argmax(axis=-1) == y_true).mean()), color="black", linestyle="--", label="Overall Test Acc")
    ax.set_xlim(0.0, 1.05)
    ax.set_title("Hidden Stratification & Subgroup Accuracy Audit (Test Set)")
    ax.set_xlabel("Subgroup Accuracy")
    ax.set_ylabel("")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "hidden_stratification_test.png", dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 4: Final test-set clinical evaluation & fairness audit.")
    parser.add_argument("--profile", default="auto", choices=("auto", "cpu_local", "rocm_rx9060xt"))
    parser.add_argument("--device", default="auto", choices=("auto", "rocm", "cuda", "cpu"))
    args = parser.parse_args()

    cfg = load_profile(args.profile)
    ensure_dirs()
    dev_choice = cfg["device"] if args.device == "auto" else args.device
    device, desc = resolve_device(dev_choice, num_threads=cfg.get("num_threads"))
    seed_everything(cfg["seed"])
    print(f"=== Phase 4: Final Held-Out TEST Evaluation (profile={cfg['profile_name']}, device={desc}) ===")

    test_df = pd.read_parquet(PROCESSED_DIR / "test.parquet")
    med_vocab = json.loads((PROCESSED_DIR / "medical_vocab.json").read_text(encoding="utf-8"))
    label_meta = json.loads((PROCESSED_DIR / "label_meta.json").read_text(encoding="utf-8"))
    label_names = label_meta["label_names"]
    y_test = test_df["label_id"].to_numpy()
    y_bin = test_df["high_acuity"].to_numpy()
    high_acuity_ids = [i for i, n in enumerate(label_names) if n in HIGH_ACUITY_CLASSES]

    # 1. Load polished Transformer ensemble checkpoint
    ckpt = torch.load(CHECKPOINTS_DIR / "transformer_polished_best.pt", map_location="cpu", weights_only=True)
    hp = ckpt["hparams"]
    te_x = encode_doc_multi_window(test_df["text"].tolist(), med_vocab, int(hp["n_windows"]))

    ctx_encoder = joblib.load(CHECKPOINTS_DIR / "clinical_context.joblib")
    te_aux = torch.tensor(ctx_encoder.transform(test_df["text"].tolist()), dtype=torch.float32)

    member_logits = []
    for st in ckpt["member_states"]:
        backbone = CharTransformerBackbone(vocab_size=int(hp["vocab_size"]), dropout=float(hp["dropout"]))
        model = MedicalCharTransformerClassifier(
            backbone=backbone,
            n_classes=int(hp["n_classes"]),
            aux_feat_dim=int(hp["aux_feat_dim"]),
            dropout=float(hp["dropout"]),
            pooling=str(hp["pooling"]),
        ).to(device)
        model.load_state_dict(st)
        member_logits.append(predict_classifier(model, te_x, te_aux, device, batch_size=cfg["eval_batch_size"]))

    mean_logits = np.mean(member_logits, axis=0)
    temp = float(ckpt["temperature"])
    probs_tr = torch.softmax(torch.tensor(mean_logits / temp), dim=-1).numpy()

    # 2. Evaluate sklearn baselines on test
    svc_pipe = load_sklearn_pipeline(CHECKPOINTS_DIR / "sklearn_calibrated_linearsvc.joblib")
    lr_pipe = load_sklearn_pipeline(CHECKPOINTS_DIR / "sklearn_logreg_balanced.joblib")
    probs_svc = svc_pipe.predict_proba(test_df["text"].tolist())
    probs_lr = lr_pipe.predict_proba(test_df["text"].tolist())

    # 3. Calibrated Neural-Lexical Fusion (using weights fixed strictly on val!)
    fw = ckpt["fusion_weights"]
    probs_fusion = fw["w_transformer"] * probs_tr + fw["w_linearsvc"] * probs_svc + fw["w_logreg"] * probs_lr

    # Compute comprehensive clinical metrics for all three
    m_tr = multiclass_clinical_metrics(y_test, probs_tr, label_names)
    m_svc = multiclass_clinical_metrics(y_test, probs_svc, label_names)
    m_fus = multiclass_clinical_metrics(y_test, probs_fusion, label_names)

    p_pos_tr = probs_tr[:, high_acuity_ids].sum(axis=1)
    p_pos_fus = probs_fusion[:, high_acuity_ids].sum(axis=1)

    thr_tr = clinical_threshold_analysis(y_bin, p_pos_tr)
    thr_fus = clinical_threshold_analysis(y_bin, p_pos_fus)
    dca_df = decision_curve_analysis(y_bin, p_pos_fus)
    dca_df.to_csv(METRICS_DIR / "decision_curve_test.csv", index=False)

    ci_tr = bootstrap_confidence_intervals(y_test, probs_tr, y_bin, p_pos_tr, n_boot=1000)
    ci_fus = bootstrap_confidence_intervals(y_test, probs_fusion, y_bin, p_pos_fus, n_boot=1000)

    strat_df = hidden_stratification_audit(test_df, y_test, probs_fusion)
    strat_df.to_csv(METRICS_DIR / "hidden_stratification_test.csv", index=False)

    # 4. Evaluate fine-tuned Medical LM on test (if checkpoint exists)
    lm_test_metrics = None
    lm_ckpt_path = CHECKPOINTS_DIR / "medical_lm_finetuned.pt"
    if lm_ckpt_path.exists():
        lm_ckpt = torch.load(lm_ckpt_path, map_location="cpu", weights_only=True)
        lm_model = CharTransformerBackbone(**lm_ckpt["hparams"]).to(device)
        lm_model.load_state_dict(lm_ckpt["state_dict"])
        te_lm_x, te_lm_y = encode_lm_windows(
            test_df["text"].tolist(), med_vocab, stride=cfg["lm_stride"], max_samples=cfg["lm_test_samples"]
        )
        lm_test_metrics = evaluate_lm_model(lm_model, te_lm_x, te_lm_y, device, batch_size=cfg["batch_size_lm"] * 2)

    # 5. Master Comparative Table (W1-W6 + literature benchmarks)
    zs_rep = json.loads((METRICS_DIR / "zeroshot_report.json").read_text(encoding="utf-8"))
    ab_df = pd.read_csv(METRICS_DIR / "ablations.csv")
    base_transfer = ab_df.loc[ab_df["experiment"] == "A1_transfer_full_ft_medvocab"].iloc[0]

    master_rows = [
        {"stage": "W1 (Shakespeare)", "model": "Logistic Regression (5-char)", "domain": "Shakespeare", "task": "Next-Char LM", "accuracy": 0.3689, "f1_macro": 0.1082, "auc_roc": 0.8710},
        {"stage": "W2 (Shakespeare)", "model": "CharTransformer (422k)", "domain": "Shakespeare", "task": "Next-Char LM", "accuracy": 0.4950, "f1_macro": 0.2579, "auc_roc": 0.9535},
        {"stage": "W6 Zero-Shot", "model": "W2 CharTransformer (Zero-Shot)", "domain": "MTSamples Medical", "task": "Next-Char LM", "accuracy": zs_rep["w2_medical_zeroshot_lm"]["top1_accuracy"], "f1_macro": zs_rep["w2_medical_zeroshot_lm"]["f1_macro"], "auc_roc": np.nan},
        {"stage": "W6 LM Fine-Tuned", "model": "W2→W6 Medical CharTransformer LM", "domain": "MTSamples Medical", "task": "Next-Char LM", "accuracy": lm_test_metrics["top1_accuracy"] if lm_test_metrics else np.nan, "f1_macro": lm_test_metrics["f1_macro"] if lm_test_metrics else np.nan, "auc_roc": np.nan},
        {"stage": "W6 Baseline (Test)", "model": "sklearn Calibrated LinearSVC", "domain": "MTSamples Medical", "task": "Specialty Cls (6-cls)", "accuracy": m_svc["accuracy"], "f1_macro": m_svc["f1_macro"], "auc_roc": m_svc["auc_roc_ovr_macro"]},
        {"stage": "W6 Pre-Polish (Val)", "model": "W2→W6 CharTransformer Base", "domain": "MTSamples Medical", "task": "Specialty Cls (6-cls)", "accuracy": float(base_transfer["val_accuracy"]), "f1_macro": float(base_transfer["val_f1_macro"]), "auc_roc": float(base_transfer["val_auc_roc_ovr_macro"])},
        {"stage": "W6 Polished (Test)", "model": "W2→W6 CharTransformer (Optuna+3xEns)", "domain": "MTSamples Medical", "task": "Specialty Cls (6-cls)", "accuracy": m_tr["accuracy"], "f1_macro": m_tr["f1_macro"], "auc_roc": m_tr["auc_roc_ovr_macro"]},
        {"stage": "W6 Final (Test)", "model": "Calibrated Neural-Lexical Fusion", "domain": "MTSamples Medical", "task": "Specialty Cls (6-cls)", "accuracy": m_fus["accuracy"], "f1_macro": m_fus["f1_macro"], "auc_roc": m_fus["auc_roc_ovr_macro"]},
    ]
    pd.DataFrame(master_rows).to_csv(METRICS_DIR / "master_comparison_w1_w6.csv", index=False)

    # Save full test evaluation JSON
    full_eval = {
        "test_size": int(len(test_df)),
        "polished_transformer_test": m_tr,
        "polished_transformer_ci95": ci_tr,
        "polished_transformer_high_acuity": {k: v for k, v in thr_tr.items() if k != "threshold_grid"},
        "sklearn_linearsvc_test": m_svc,
        "neural_lexical_fusion_test": m_fus,
        "neural_lexical_fusion_ci95": ci_fus,
        "neural_lexical_fusion_high_acuity": {k: v for k, v in thr_fus.items() if k != "threshold_grid"},
        "medical_lm_test": lm_test_metrics,
    }
    (METRICS_DIR / "test_evaluation_clinical.json").write_text(json.dumps(full_eval, indent=2), encoding="utf-8")

    # Generate clinical figures
    plot_clinical_figures(y_test, probs_fusion, probs_tr, y_bin, p_pos_fus, p_pos_tr, dca_df, strat_df, label_names)

    print(
        f"[TEST Polished Transformer] acc={m_tr['accuracy']:.4f} (95%CI {ci_tr['accuracy_95ci'][0]:.3f}-{ci_tr['accuracy_95ci'][1]:.3f}) | "
        f"f1={m_tr['f1_macro']:.4f} | sens={m_tr['sensitivity_macro']:.4f} | spec={m_tr['specificity_macro']:.4f} | "
        f"auc={m_tr['auc_roc_ovr_macro']:.4f} | ECE={m_tr['ece_10bin']:.4f}"
    )
    print(
        f"[TEST Neural-Lexical Fusion] acc={m_fus['accuracy']:.4f} (95%CI {ci_fus['accuracy_95ci'][0]:.3f}-{ci_fus['accuracy_95ci'][1]:.3f}) | "
        f"f1={m_fus['f1_macro']:.4f} | sens={m_fus['sensitivity_macro']:.4f} | spec={m_fus['specificity_macro']:.4f} | "
        f"auc={m_fus['auc_roc_ovr_macro']:.4f} | ECE={m_fus['ece_10bin']:.4f}"
    )
    print(
        f"[TEST High-Acuity Triage] AUC-ROC={thr_fus['auc_roc']:.4f} | PR-AUC={thr_fus['pr_auc']:.4f} | "
        f"Brier={thr_fus['brier']:.4f}"
    )
    if lm_test_metrics:
        print(
            f"[TEST Medical LM] top1_acc={lm_test_metrics['top1_accuracy']:.4f} | "
            f"top5={lm_test_metrics['top5_accuracy']:.4f} | ppl={lm_test_metrics['perplexity']:.2f} | bpc={lm_test_metrics['bpc']:.3f}"
        )


if __name__ == "__main__":
    main()
