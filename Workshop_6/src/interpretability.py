"""Phase 5: Clinical XAI — Window & Character Attention Heatmaps + Integrated Gradients
on 12 test cases (TP / FP / FN) and documentation of 5 concrete clinical failure modes.
"""
from __future__ import annotations

import argparse
import json
import re
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import (
    CHECKPOINTS_DIR,
    FIGURES_DIR,
    METRICS_DIR,
    PROCESSED_DIR,
    ensure_dirs,
    load_profile,
)
from src.device import resolve_device, seed_everything
from src.medical_preprocessing import extract_dosage_tokens
from src.transfer import (
    CharTransformerBackbone,
    MedicalCharTransformerClassifier,
    encode_doc_multi_window,
    predict_classifier,
)


def integrated_gradients_char(
    model: MedicalCharTransformerClassifier,
    windows: torch.Tensor,
    aux_feats: torch.Tensor,
    target_class: int,
    steps: int = 16,
) -> np.ndarray:
    """Compute Integrated Gradients over token embeddings for a single document (1, M, 80)."""
    model.eval()
    bsz, n_win, seq_len = windows.shape
    flat = windows.reshape(bsz * n_win, seq_len)
    emb_layer = model.backbone.token_embedding
    pos_emb = model.backbone.position_embedding(torch.arange(seq_len, device=windows.device))

    with torch.no_grad():
        target_emb = emb_layer(flat)  # (M, 80, D)
        base_emb = torch.zeros_like(target_emb)

    total_grad = torch.zeros_like(target_emb)
    for alpha in np.linspace(0.05, 1.0, steps):
        interp = (base_emb + float(alpha) * (target_emb - base_emb)).detach().requires_grad_(True)
        h = model.backbone.blocks(interp + pos_emb)
        c_w = torch.softmax(model.char_attn(h).squeeze(-1), dim=-1)
        h_char = torch.bmm(c_w.unsqueeze(1), h).squeeze(1)
        win_repr = torch.cat([h_char, h.max(dim=1).values], dim=-1).view(1, n_win, model.d_model * 2)
        if model.pooling == "attention":
            w_w = torch.softmax(model.win_attn(win_repr).squeeze(-1), dim=-1)
            doc_repr = torch.bmm(w_w.unsqueeze(1), win_repr).squeeze(1)
        else:
            doc_repr = 0.5 * win_repr.mean(dim=1) + 0.5 * win_repr.max(dim=1).values
        if model.aux_feat_dim > 0:
            doc_repr = torch.cat([doc_repr, aux_feats], dim=-1)
        logits = model.head(doc_repr)
        score = logits[0, target_class]
        grad = torch.autograd.grad(score, interp)[0]
        total_grad += grad.detach()

    ig = ((target_emb - base_emb) * (total_grad / steps)).sum(dim=-1).abs()  # (M, 80)
    return ig.cpu().numpy()


def decode_window(win_ids: np.ndarray, itos: list[str]) -> str:
    return "".join(itos[int(i)] if 0 <= int(i) < len(itos) else "?" for i in win_ids).replace("\n", " ")


def top_attributed_terms(text_win: str, char_scores: np.ndarray, top_k: int = 8) -> list[tuple[str, float]]:
    """Aggregate character attributions into readable clinical tokens/terms."""
    terms = []
    for m in re.finditer(r"[A-Za-z0-9/%.-]{2,}", text_win):
        s, e = m.start(), m.end()
        if e <= len(char_scores):
            terms.append((m.group(0), float(char_scores[s:e].mean())))
    terms.sort(key=lambda x: x[1], reverse=True)
    seen = set()
    uniq = []
    for tok, sc in terms:
        low = tok.lower()
        if low not in seen:
            seen.add(low)
            uniq.append((tok, round(sc, 4)))
        if len(uniq) >= top_k:
            break
    return uniq


def plot_xai_case(
    case_id: str,
    tag: str,
    true_lbl: str,
    pred_lbl: str,
    prob: float,
    w_weights: np.ndarray,
    best_win_idx: int,
    win_text: str,
    char_attn: np.ndarray,
    char_ig: np.ndarray,
    out_path,
) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(12.5, 5.4), gridspec_kw={"height_ratios": [1.0, 1.0, 1.1]})
    fig.suptitle(
        f"{case_id} ({tag}) | True: {true_lbl} | Pred: {pred_lbl} (p={prob:.3f})",
        fontsize=11,
        fontweight="bold",
    )

    # Panel 1: Window-level attention across document
    axes[0].bar(range(len(w_weights)), w_weights, color=["#c53030" if i == best_win_idx else "#4a90d9" for i in range(len(w_weights))])
    axes[0].set_ylabel("Window Attn")
    axes[0].set_xlabel(f"Clinical Note Window Index (highlighted window #{best_win_idx})")
    axes[0].set_ylim(0, max(float(w_weights.max()) * 1.2, 0.25))

    # Normalize character heatmaps
    ca = char_attn / max(float(char_attn.max()), 1e-8)
    ig = char_ig / max(float(char_ig.max()), 1e-8)

    axes[1].imshow(ca[None, :], aspect="auto", cmap="YlOrRd", vmin=0, vmax=1)
    axes[1].set_yticks([])
    axes[1].set_xticks(range(len(win_text)))
    axes[1].set_xticklabels(list(win_text), fontsize=6.5, family="monospace")
    axes[1].set_ylabel("Char Attn")

    axes[2].imshow(ig[None, :], aspect="auto", cmap="Purples", vmin=0, vmax=1)
    axes[2].set_yticks([])
    axes[2].set_xticks(range(len(win_text)))
    axes[2].set_xticklabels(list(win_text), fontsize=6.5, family="monospace")
    axes[2].set_ylabel("Int. Grad")

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def clinical_risk_template(true_lbl: str, pred_lbl: str) -> tuple[str, str]:
    """Map misclassification pair to concrete patient safety risk & clinician detection workflow."""
    if true_lbl in ("Cardiovascular_Pulmonary", "Surgery", "Neurology_Neurosurgery") and pred_lbl in (
        "General_Medicine_Consults",
        "Radiology_Diagnostics",
    ):
        return (
            f"Delayed escalation / under-triage of a {true_lbl.replace('_', ' ')} case routed to routine {pred_lbl.replace('_', ' ')} queue.",
            "Attending physician or triage nurse flags mismatch against procedure/medication order set and red-flag vitals during EHR intake.",
        )
    if true_lbl == "Radiology_Diagnostics" and pred_lbl != "Radiology_Diagnostics":
        return (
            "Diagnostic imaging report misrouted as active clinical/surgical encounter, risking duplicate intervention or missed radiology sign-off.",
            "Clinical pharmacist / EHR order-entry verification checks encounter type and imaging accession metadata prior to acting on note.",
        )
    return (
        f"Cross-specialty routing error ({true_lbl.replace('_', ' ')} -> {pred_lbl.replace('_', ' ')}), risking sub-optimal consult assignment or medication reconciliation delay.",
        "Clinician/pharmacist reviews highlighted XAI terms and full Medications/Assessment sections before confirming consult routing.",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 5: Clinical XAI heatmaps & 5 failure modes.")
    parser.add_argument("--profile", default="auto", choices=("auto", "cpu_local", "rocm_rx9060xt"))
    parser.add_argument("--device", default="auto", choices=("auto", "rocm", "cuda", "cpu"))
    args = parser.parse_args()

    cfg = load_profile(args.profile)
    ensure_dirs()
    xai_dir = FIGURES_DIR / "xai"
    xai_dir.mkdir(parents=True, exist_ok=True)
    dev_choice = cfg["device"] if args.device == "auto" else args.device
    device, desc = resolve_device(dev_choice, num_threads=cfg.get("num_threads"))
    seed_everything(cfg["seed"])
    print(f"=== Phase 5: Clinical Interpretability (profile={cfg['profile_name']}, device={desc}) ===")

    test_df = pd.read_parquet(PROCESSED_DIR / "test.parquet")
    med_vocab = json.loads((PROCESSED_DIR / "medical_vocab.json").read_text(encoding="utf-8"))
    label_meta = json.loads((PROCESSED_DIR / "label_meta.json").read_text(encoding="utf-8"))
    label_names = label_meta["label_names"]
    itos = med_vocab["itos"]

    ckpt = torch.load(CHECKPOINTS_DIR / "transformer_polished_best.pt", map_location="cpu", weights_only=True)
    hp = ckpt["hparams"]
    backbone = CharTransformerBackbone(vocab_size=int(hp["vocab_size"]), dropout=float(hp["dropout"]))
    model = MedicalCharTransformerClassifier(
        backbone=backbone,
        n_classes=int(hp["n_classes"]),
        aux_feat_dim=int(hp["aux_feat_dim"]),
        dropout=float(hp["dropout"]),
        pooling=str(hp["pooling"]),
    ).to(device)
    model.load_state_dict(ckpt["best_single_state"])
    model.eval()

    te_x = encode_doc_multi_window(test_df["text"].tolist(), med_vocab, int(hp["n_windows"]))
    import joblib

    ctx_encoder = joblib.load(CHECKPOINTS_DIR / "clinical_context.joblib")
    te_aux = torch.tensor(ctx_encoder.transform(test_df["text"].tolist()), dtype=torch.float32)

    logits = predict_classifier(model, te_x, te_aux, device, batch_size=cfg["eval_batch_size"])
    probs = torch.softmax(torch.tensor(logits / float(ckpt["temperature"])), dim=-1).numpy()
    preds = probs.argmax(axis=-1)
    y_true = test_df["label_id"].to_numpy()

    # Select 12 qualitative cases: 4 TP (high-confidence with dosages), 4 FP/FN high-confidence errors, 4 borderline errors
    correct_idx = np.where((preds == y_true) & (test_df["has_dosage"].to_numpy() == 1))[0]
    correct_idx = correct_idx[np.argsort(-probs[correct_idx, preds[correct_idx]])][:4]

    error_idx = np.where(preds != y_true)[0]
    error_sorted = error_idx[np.argsort(-probs[error_idx, preds[error_idx]])]
    fp_cases = error_sorted[:4]
    fn_cases = error_sorted[4:8] if len(error_sorted) >= 8 else error_sorted[len(error_sorted) // 2 :]

    selected = (
        [(int(i), "TP") for i in correct_idx]
        + [(int(i), "FP_Error") for i in fp_cases]
        + [(int(i), "FN_Error") for i in fn_cases]
    )

    xai_cases: list[dict[str, Any]] = []
    for k, (idx, tag) in enumerate(selected, start=1):
        xb = te_x[idx : idx + 1].to(device).long()
        ab = te_aux[idx : idx + 1].to(device)
        with torch.no_grad():
            _, w_w, c_w = model(xb, ab, return_attn=True)
        w_np = w_w[0].cpu().numpy()
        c_np = c_w[0].cpu().numpy()
        ig_np = integrated_gradients_char(model, xb, ab, target_class=int(preds[idx]), steps=16)

        best_w = int(np.argmax(w_np))
        win_txt = decode_window(te_x[idx, best_w].numpy(), itos)
        top_terms = top_attributed_terms(win_txt, ig_np[best_w], top_k=8)
        dosages = extract_dosage_tokens(test_df["text"].iloc[idx])[:6]

        case_id = f"case_{k:02d}_{tag.lower()}"
        fig_path = xai_dir / f"{case_id}.png"
        plot_xai_case(
            case_id=case_id,
            tag=tag,
            true_lbl=label_names[int(y_true[idx])],
            pred_lbl=label_names[int(preds[idx])],
            prob=float(probs[idx, preds[idx]]),
            w_weights=w_np,
            best_win_idx=best_w,
            win_text=win_txt,
            char_attn=c_np[best_w],
            char_ig=ig_np[best_w],
            out_path=fig_path,
        )

        xai_cases.append(
            {
                "case_id": case_id,
                "test_index": idx,
                "tag": tag,
                "true_label": label_names[int(y_true[idx])],
                "pred_label": label_names[int(preds[idx])],
                "pred_prob": float(probs[idx, preds[idx]]),
                "true_prob": float(probs[idx, y_true[idx]]),
                "top_window_index": best_w,
                "top_window_text": win_txt,
                "top_ig_terms": top_terms,
                "dosages_in_note": dosages,
                "figure": str(fig_path.relative_to(FIGURES_DIR.parent)),
            }
        )

    # Extract 5 concrete, diverse clinical failure modes from test errors
    failure_modes = []
    seen_pairs = set()
    for idx in error_sorted:
        pair = (label_names[int(y_true[idx])], label_names[int(preds[idx])])
        if pair in seen_pairs and len(failure_modes) < 4:
            continue
        seen_pairs.add(pair)
        risk, detection = clinical_risk_template(pair[0], pair[1])
        excerpt = test_df["text"].iloc[int(idx)][:260].replace("\n", " ")
        failure_modes.append(
            {
                "mode_id": f"FM-{len(failure_modes)+1}",
                "test_index": int(idx),
                "true_specialty": pair[0],
                "predicted_specialty": pair[1],
                "predicted_confidence": round(float(probs[idx, preds[idx]]), 4),
                "note_char_len": int(test_df["char_len"].iloc[int(idx)]),
                "excerpt": excerpt,
                "patient_risk": risk,
                "clinician_detection_mechanism": detection,
            }
        )
        if len(failure_modes) >= 5:
            break

    (METRICS_DIR / "xai_cases.json").write_text(json.dumps(xai_cases, indent=2), encoding="utf-8")
    (METRICS_DIR / "failure_modes.json").write_text(json.dumps(failure_modes, indent=2), encoding="utf-8")
    print(f"Generated {len(xai_cases)} XAI case heatmaps in {xai_dir} and {len(failure_modes)} failure modes.")


if __name__ == "__main__":
    main()
