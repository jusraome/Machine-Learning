"""Phase 3.3: Leakage-free Optuna Bayesian hyperparameter tuning (TPE + MedianPruner)
for MedicalCharTransformerClassifier + Calibrated Neural-Lexical Fusion on val only.
"""
from __future__ import annotations

import argparse
import json
from typing import Any

import joblib
import numpy as np
import optuna
import pandas as pd
import torch
from scipy.optimize import minimize_scalar
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss, roc_auc_score

from src.clinical_context import ClinicalContextEncoder, load_sklearn_pipeline
from src.config import CHECKPOINTS_DIR, METRICS_DIR, PROCESSED_DIR, SEED, ensure_dirs, load_profile
from src.device import cpu_state_dict, resolve_device, seed_everything
from src.medical_preprocessing import safe_clinical_augment
from src.transfer import encode_doc_multi_window, predict_classifier, train_classifier

optuna.logging.set_verbosity(optuna.logging.WARNING)


def fit_temperature(logits: np.ndarray, y_true: np.ndarray) -> float:
    """Fit post-hoc temperature scaling strictly on validation logits (minimizes NLL)."""
    logits_t = torch.tensor(logits, dtype=torch.float32)
    y_t = torch.tensor(y_true, dtype=torch.long)

    def nll(temp: float) -> float:
        t = float(max(temp, 0.05))
        return float(torch.nn.functional.cross_entropy(logits_t / t, y_t).item())

    res = minimize_scalar(nll, bounds=(0.2, 4.0), method="bounded")
    return float(res.x)


def build_augmented_train(train_df: pd.DataFrame, augment_ratio: float, seed: int = SEED) -> tuple[list[str], np.ndarray]:
    if augment_ratio <= 0.0:
        return train_df["text"].tolist(), train_df["label_id"].to_numpy()
    rng = np.random.default_rng(seed)
    texts = list(train_df["text"])
    labels = list(train_df["label_id"])
    counts = train_df["label_id"].value_counts()
    target = int(counts.median() * (1.0 + augment_ratio))
    for cls_id, cnt in counts.items():
        if cnt < target:
            cls_texts = train_df.loc[train_df["label_id"] == cls_id, "text"].tolist()
            n_add = min(target - cnt, int(len(cls_texts) * augment_ratio) + 1)
            for idx in rng.choice(len(cls_texts), size=n_add, replace=True):
                texts.append(safe_clinical_augment(cls_texts[int(idx)], rng))
                labels.append(int(cls_id))
    return texts, np.asarray(labels, dtype=np.int64)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3.3: Optuna Bayesian tuning for Workshop 6.")
    parser.add_argument("--profile", default="auto", choices=("auto", "cpu_local", "rocm_rx9060xt"))
    parser.add_argument("--device", default="auto", choices=("auto", "rocm", "cuda", "cpu"))
    parser.add_argument("--trials", type=int, default=None, help="Override trial count from profile.")
    args = parser.parse_args()

    cfg = load_profile(args.profile)
    ensure_dirs()
    dev_choice = cfg["device"] if args.device == "auto" else args.device
    device, desc = resolve_device(dev_choice, num_threads=cfg.get("num_threads"))
    seed_everything(SEED)

    n_trials = args.trials or int(cfg["optuna_trials"])
    print(f"=== Phase 3: Optuna Bayesian Tuning (profile={cfg['profile_name']}, device={desc}, trials={n_trials}) ===")

    train_df = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    val_df = pd.read_parquet(PROCESSED_DIR / "val.parquet")
    med_vocab = json.loads((PROCESSED_DIR / "medical_vocab.json").read_text(encoding="utf-8"))
    label_meta = json.loads((PROCESSED_DIR / "label_meta.json").read_text(encoding="utf-8"))
    n_classes = len(label_meta["label_names"])

    # Fit full-document clinical context encoder STRICTLY on train_df (zero leakage!)
    ctx_encoder = ClinicalContextEncoder(svd_dim=128, seed=SEED).fit(train_df["text"].tolist())
    joblib.dump(ctx_encoder, CHECKPOINTS_DIR / "clinical_context.joblib")
    va_aux = torch.tensor(ctx_encoder.transform(val_df["text"].tolist()), dtype=torch.float32)
    va_y = torch.tensor(val_df["label_id"].to_numpy(), dtype=torch.long)

    # Pre-encode validation windows for candidate window counts
    window_choices = [4] if cfg["profile_name"] == "cpu_local" else [8, 12]
    val_x_cache = {nw: encode_doc_multi_window(val_df["text"].tolist(), med_vocab, nw) for nw in window_choices}

    def objective(trial: optuna.Trial) -> float:
        nw = trial.suggest_categorical("n_windows", window_choices)
        lr_backbone = trial.suggest_float("lr_backbone", 4e-4, 2.5e-3, log=True)
        lr_head = trial.suggest_float("lr_head", 1e-3, 5e-3, log=True)
        weight_decay = trial.suggest_float("weight_decay", 5e-4, 3e-2, log=True)
        dropout = trial.suggest_float("dropout", 0.15, 0.40)
        label_smoothing = trial.suggest_float("label_smoothing", 0.0, 0.12)
        warmup_ratio = trial.suggest_categorical("warmup_ratio", [0.05, 0.1, 0.15])
        pooling = trial.suggest_categorical("pooling", ["attention", "mean_max"])
        loss_type = trial.suggest_categorical("loss_type", ["weighted_ce", "focal"])
        augment_ratio = trial.suggest_categorical("augment_ratio", [0.0, 0.35])

        tr_texts, tr_labels_np = build_augmented_train(train_df, augment_ratio, seed=SEED + trial.number)
        tr_x = encode_doc_multi_window(tr_texts, med_vocab, nw)
        tr_y = torch.tensor(tr_labels_np, dtype=torch.long)
        tr_aux = torch.tensor(ctx_encoder.transform(tr_texts), dtype=torch.float32)

        def prune_cb(epoch: int, score: float) -> None:
            trial.report(score, step=epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        _, m = train_classifier(
            tr_x,
            tr_y,
            val_x_cache[nw],
            va_y,
            med_vocab["size"],
            n_classes,
            device,
            cfg,
            train_aux=tr_aux,
            val_aux=va_aux,
            pretrained=True,
            unfreeze_layers=2,
            lr_backbone=lr_backbone,
            lr_head=lr_head,
            weight_decay=weight_decay,
            dropout=dropout,
            epochs=int(cfg["epochs_optuna"]),
            use_class_weights=True,
            loss_type=loss_type,
            label_smoothing=label_smoothing,
            pooling=pooling,
            warmup_ratio=warmup_ratio,
            seed=SEED,
            trial_callback=prune_cb,
        )
        trial.set_user_attr("val_accuracy", m["val_accuracy"])
        trial.set_user_attr("val_f1_macro", m["val_f1_macro"])
        trial.set_user_attr("val_auc", m["val_auc_roc_ovr_macro"])
        return float(m["composite_score"])

    storage_url = f"sqlite:///{METRICS_DIR / 'optuna_w6.db'}"
    study = optuna.create_study(
        study_name=f"w6_medical_transformer_{cfg['profile_name']}",
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=4, n_warmup_steps=3),
        storage=storage_url,
        load_if_exists=True,
    )
    existing = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
    remaining = max(0, n_trials - existing)
    if remaining > 0:
        study.optimize(objective, n_trials=remaining)

    best_params = dict(study.best_params)
    print(f"\nBest Optuna trial #{study.best_trial.number}: score={study.best_value:.4f} | params={best_params}")

    # Final full-epoch training with best Optuna hyperparameters (3-seed snapshot ensemble for maximum stability & accuracy)
    nw = int(best_params["n_windows"])
    tr_texts, tr_labels_np = build_augmented_train(train_df, float(best_params["augment_ratio"]), seed=SEED)
    tr_x = encode_doc_multi_window(tr_texts, med_vocab, nw)
    tr_y = torch.tensor(tr_labels_np, dtype=torch.long)
    tr_aux = torch.tensor(ctx_encoder.transform(tr_texts), dtype=torch.float32)

    seeds = [42, 137, 2026]
    val_logits_members = []
    saved_states = []
    member_metrics = []

    for s in seeds:
        model, m = train_classifier(
            tr_x,
            tr_y,
            val_x_cache[nw],
            va_y,
            med_vocab["size"],
            n_classes,
            device,
            cfg,
            train_aux=tr_aux,
            val_aux=va_aux,
            pretrained=True,
            unfreeze_layers=2,
            lr_backbone=float(best_params["lr_backbone"]),
            lr_head=float(best_params["lr_head"]),
            weight_decay=float(best_params["weight_decay"]),
            dropout=float(best_params["dropout"]),
            epochs=int(cfg["epochs_final"]),
            use_class_weights=True,
            loss_type=str(best_params["loss_type"]),
            label_smoothing=float(best_params["label_smoothing"]),
            pooling=str(best_params["pooling"]),
            warmup_ratio=float(best_params["warmup_ratio"]),
            seed=s,
        )
        logits_va = predict_classifier(model, val_x_cache[nw], va_aux, device, batch_size=cfg["eval_batch_size"])
        val_logits_members.append(logits_va)
        saved_states.append(cpu_state_dict(model))
        member_metrics.append({"seed": s, **{k: v for k, v in m.items() if k != "history"}})
        print(
            f"[Polished Member seed={s}] val_acc={m['val_accuracy']:.4f} | "
            f"val_f1={m['val_f1_macro']:.4f} | val_auc={m['val_auc_roc_ovr_macro']:.4f}"
        )

    # Mean-logit ensemble + Temperature Scaling on val
    ens_val_logits = np.mean(val_logits_members, axis=0)
    temp = fit_temperature(ens_val_logits, va_y.numpy())
    ens_val_probs = torch.softmax(torch.tensor(ens_val_logits / temp), dim=-1).numpy()
    ens_val_preds = ens_val_probs.argmax(axis=-1)

    ens_metrics = {
        "temperature": temp,
        "val_accuracy": float(accuracy_score(va_y.numpy(), ens_val_preds)),
        "val_balanced_accuracy": float(balanced_accuracy_score(va_y.numpy(), ens_val_preds)),
        "val_f1_macro": float(f1_score(va_y.numpy(), ens_val_preds, average="macro", zero_division=0)),
        "val_auc_roc_ovr_macro": float(roc_auc_score(va_y.numpy(), ens_val_probs, multi_class="ovr", average="macro")),
        "val_log_loss": float(log_loss(va_y.numpy(), ens_val_probs)),
    }
    print(
        f"[Polished Transformer 3-Seed Ensemble] val_acc={ens_metrics['val_accuracy']:.4f} | "
        f"val_f1={ens_metrics['val_f1_macro']:.4f} | val_auc={ens_metrics['val_auc_roc_ovr_macro']:.4f} | T={temp:.3f}"
    )

    # Tune Calibrated Neural-Lexical Clinical Fusion weight alpha strictly on val
    svc_pipe = load_sklearn_pipeline(CHECKPOINTS_DIR / "sklearn_calibrated_linearsvc.joblib")
    lr_pipe = load_sklearn_pipeline(CHECKPOINTS_DIR / "sklearn_logreg_balanced.joblib")
    p_svc = svc_pipe.predict_proba(val_df["text"].tolist())
    p_lr = lr_pipe.predict_proba(val_df["text"].tolist())

    best_blend: dict[str, Any] = {"score": -1.0}
    for w_tr in np.linspace(0.05, 0.90, 18):
        for w_svc in np.linspace(0.05, 0.95 - w_tr, 18):
            w_lr = max(0.0, 1.0 - w_tr - w_svc)
            p_mix = w_tr * ens_val_probs + w_svc * p_svc + w_lr * p_lr
            preds = p_mix.argmax(axis=-1)
            acc = float(accuracy_score(va_y.numpy(), preds))
            f1 = float(f1_score(va_y.numpy(), preds, average="macro", zero_division=0))
            sc = 0.65 * acc + 0.35 * f1
            if sc > best_blend["score"]:
                best_blend = {
                    "score": sc,
                    "w_transformer": float(w_tr),
                    "w_linearsvc": float(w_svc),
                    "w_logreg": float(w_lr),
                    "val_accuracy": acc,
                    "val_balanced_accuracy": float(balanced_accuracy_score(va_y.numpy(), preds)),
                    "val_f1_macro": f1,
                    "val_auc_roc_ovr_macro": float(roc_auc_score(va_y.numpy(), p_mix, multi_class="ovr", average="macro")),
                    "val_log_loss": float(log_loss(va_y.numpy(), p_mix)),
                }

    print(
        f"[Calibrated Neural-Lexical Fusion (val)] val_acc={best_blend['val_accuracy']:.4f} | "
        f"val_f1={best_blend['val_f1_macro']:.4f} | val_auc={best_blend['val_auc_roc_ovr_macro']:.4f} | "
        f"weights=(T={best_blend['w_transformer']:.2f}, SVC={best_blend['w_linearsvc']:.2f}, LR={best_blend['w_logreg']:.2f})"
    )

    # Save polished checkpoints (weights_only-friendly dict + JSON metadata)
    torch.save(
        {
            "member_states": saved_states,
            "best_single_state": saved_states[int(np.argmax([m["composite_score"] for m in member_metrics]))],
            "hparams": {
                "vocab_size": med_vocab["size"],
                "n_classes": n_classes,
                "n_windows": nw,
                "aux_feat_dim": int(tr_aux.size(1)),
                "dropout": float(best_params["dropout"]),
                "pooling": str(best_params["pooling"]),
            },
            "context_encoder_path": "checkpoints/clinical_context.joblib",
            "temperature": temp,
            "fusion_weights": {
                "w_transformer": best_blend["w_transformer"],
                "w_linearsvc": best_blend["w_linearsvc"],
                "w_logreg": best_blend["w_logreg"],
            },
        },
        CHECKPOINTS_DIR / "transformer_polished_best.pt",
    )

    optuna_summary = {
        "profile": cfg["profile_name"],
        "n_trials_total": len(study.trials),
        "best_trial_number": study.best_trial.number,
        "best_composite_score": float(study.best_value),
        "best_params": best_params,
        "member_metrics": member_metrics,
        "polished_transformer_ensemble_val": ens_metrics,
        "calibrated_neural_lexical_fusion_val": best_blend,
    }
    (METRICS_DIR / "optuna_results.json").write_text(json.dumps(optuna_summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
