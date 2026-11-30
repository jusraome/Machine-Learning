"""Phase 2: Zero-shot domain-shift evaluation, W2 CharTransformer transfer (LM + Multi-Window
Clinical Classifier), W4 AE/VAE prescription anomaly detection, and 4 mandatory ablations.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import (
    CHECKPOINTS_DIR,
    METRICS_DIR,
    PROCESSED_DIR,
    SEED,
    UNK_INDEX,
    WINDOW_SIZE,
    WORKSHOP1_VOCAB,
    WORKSHOP2_CKPT,
    WORKSHOP4_AE_CKPT,
    WORKSHOP4_VAE_CKPT,
    ensure_dirs,
    load_profile,
)
from src.device import (
    amp_context,
    cpu_state_dict,
    dataloader_kwargs,
    resolve_device,
    seed_everything,
)
from src.medical_preprocessing import ClinicalRegexFeatures, safe_clinical_augment


# ---------------------------------------------------------------------------
# 1. Exact W2 CharTransformer backbone & W4 TextAutoencoder (read-only schema)
# ---------------------------------------------------------------------------
class CharTransformerBackbone(nn.Module):
    """Matches Workshop_2/src/model.py CharTransformer state_dict 1:1."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.1,
        max_len: int = WINDOW_SIZE,
    ):
        super().__init__()
        self.hparams = {
            "vocab_size": vocab_size,
            "d_model": d_model,
            "n_heads": n_heads,
            "n_layers": n_layers,
            "dropout": dropout,
            "max_len": max_len,
        }
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_len, d_model)
        block = nn.TransformerEncoderLayer(
            d_model,
            n_heads,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(
            block, n_layers, norm=nn.LayerNorm(d_model), enable_nested_tensor=False
        )
        self.fc = nn.Linear(d_model, vocab_size)

    def encode_sequence(self, x: torch.Tensor, causal: bool = True) -> torch.Tensor:
        """Return hidden states (B, L, d_model). Uses causal mask for LM and bidirectional for classification."""
        positions = torch.arange(x.size(1), device=x.device)
        h = self.token_embedding(x) + self.position_embedding(positions)
        if causal:
            mask = nn.Transformer.generate_square_subsequent_mask(x.size(1), device=x.device)
            return self.blocks(h, mask=mask, is_causal=True)
        return self.blocks(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encode_sequence(x, causal=True)
        return self.fc(h[:, -1])


class TextAutoencoderW4(nn.Module):
    """Matches Workshop_4/src/autoencoder.py TextAutoencoder state_dict 1:1."""

    def __init__(self, vocab_size: int, z_dim: int = 128, variational: bool = False, emb_dim: int = 16):
        super().__init__()
        self.vocab_size = vocab_size
        self.variational = variational
        self.embedding = nn.Embedding(vocab_size, emb_dim)
        self.encoder = nn.Sequential(
            nn.Linear(WINDOW_SIZE * emb_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
        )
        self.to_z = nn.Linear(256, z_dim)
        if variational:
            self.to_log_var = nn.Linear(256, z_dim)
        self.decoder = nn.Sequential(
            nn.Linear(z_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, WINDOW_SIZE * vocab_size),
        )

    def forward(self, x: torch.Tensor):
        h = self.encoder(self.embedding(x).flatten(1))
        mu = self.to_z(h)
        log_var = self.to_log_var(h) if self.variational else None
        z = mu + torch.exp(0.5 * log_var) * torch.randn_like(mu) if (self.variational and self.training) else mu
        logits = self.decoder(z).view(-1, WINDOW_SIZE, self.vocab_size)
        return logits, mu, log_var


def load_w2_pretrained(target_vocab_size: int, dropout: float = 0.1) -> CharTransformerBackbone:
    """Load W2 checkpoint and surgically expand token_embedding & fc while preserving indices 0..75."""
    # W2 checkpoint stores dict metadata alongside tensors, so weights_only=False is required for read-only legacy load
    ckpt = torch.load(WORKSHOP2_CKPT, map_location="cpu", weights_only=False)
    hp = dict(ckpt["model_hparams"])
    old_vocab = int(hp["vocab_size"])
    old_state = ckpt["state_dict"]

    model = CharTransformerBackbone(
        vocab_size=target_vocab_size,
        d_model=hp["d_model"],
        n_heads=hp["n_heads"],
        n_layers=hp["n_layers"],
        dropout=dropout,
        max_len=hp["max_len"],
    )

    if target_vocab_size == old_vocab:
        model.load_state_dict(old_state)
        return model

    # Copy all matching non-vocab layers verbatim
    new_state = model.state_dict()
    for k, v in old_state.items():
        if k in new_state and new_state[k].shape == v.shape:
            new_state[k] = v.clone()

    # Surgical expansion of token_embedding (old_vocab -> target_vocab_size)
    old_emb = old_state["token_embedding.weight"]
    mean_emb = old_emb.mean(dim=0, keepdim=True)
    gen = torch.Generator().manual_seed(SEED)
    new_emb = mean_emb + 0.02 * torch.randn(target_vocab_size - old_vocab, old_emb.size(1), generator=gen)
    new_state["token_embedding.weight"][:old_vocab] = old_emb
    new_state["token_embedding.weight"][old_vocab:] = new_emb

    # Surgical expansion of fc head
    old_fc_w = old_state["fc.weight"]
    old_fc_b = old_state["fc.bias"]
    new_state["fc.weight"][:old_vocab] = old_fc_w
    new_state["fc.weight"][old_vocab:] = old_fc_w.mean(dim=0, keepdim=True) + 0.02 * torch.randn(
        target_vocab_size - old_vocab, old_fc_w.size(1), generator=gen
    )
    new_state["fc.bias"][:old_vocab] = old_fc_b
    new_state["fc.bias"][old_vocab:] = old_fc_b.mean()

    model.load_state_dict(new_state)
    return model


# ---------------------------------------------------------------------------
# 2. Hierarchical Multi-Window Clinical Classifier (preserves W2 max_len=80)
# ---------------------------------------------------------------------------
class MedicalCharTransformerClassifier(nn.Module):
    """Transfers W2 CharTransformer (max_len=80) to long clinical notes via Multi-Window
    Attention Pooling + optional gated clinical regex feature fusion.
    """

    def __init__(
        self,
        backbone: CharTransformerBackbone,
        n_classes: int,
        aux_feat_dim: int = 0,
        dropout: float = 0.2,
        pooling: str = "attention",
    ):
        super().__init__()
        self.backbone = backbone
        self.d_model = backbone.hparams["d_model"]
        self.n_classes = n_classes
        self.aux_feat_dim = aux_feat_dim
        self.pooling = pooling

        # Character-level attention pooling within each 80-char window
        self.char_attn = nn.Linear(self.d_model, 1)
        # Window-level attention pooling across M windows covering the whole clinical note
        self.win_attn = nn.Sequential(
            nn.Linear(self.d_model * 2, self.d_model),
            nn.Tanh(),
            nn.Linear(self.d_model, 1),
        )

        in_dim = self.d_model * 2 + (aux_feat_dim if aux_feat_dim > 0 else 0)
        self.head = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(dropout),
            nn.Linear(in_dim, self.d_model),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(self.d_model, n_classes),
        )

    def set_trainable_layers(self, unfreeze_layers: int) -> None:
        """0 = feature reuse (freeze backbone), 1 = unfreeze last block + embeddings, 2 = full fine-tuning."""
        for p in self.backbone.parameters():
            p.requires_grad = False
        if unfreeze_layers >= 2:
            for p in self.backbone.parameters():
                p.requires_grad = True
        elif unfreeze_layers == 1:
            for p in self.backbone.token_embedding.parameters():
                p.requires_grad = True
            for p in self.backbone.blocks.layers[-1].parameters():
                p.requires_grad = True
            if self.backbone.blocks.norm is not None:
                for p in self.backbone.blocks.norm.parameters():
                    p.requires_grad = True

    def forward(
        self,
        windows: torch.Tensor,
        aux_feats: torch.Tensor | None = None,
        return_attn: bool = False,
    ):
        """windows: (B, M, 80) int64 tensor."""
        bsz, n_win, seq_len = windows.shape
        flat = windows.reshape(bsz * n_win, seq_len)
        # Bidirectional self-attention preserves all W2 pretrained weights while letting every char see full clinical span
        h = self.backbone.encode_sequence(flat, causal=False)  # (B*M, 80, D)

        # Within-window summary: concat(attention-pooled chars, max-pooled chars)
        c_scores = self.char_attn(h).squeeze(-1)  # (B*M, 80)
        c_weights = torch.softmax(c_scores, dim=-1)
        h_char_attn = torch.bmm(c_weights.unsqueeze(1), h).squeeze(1)  # (B*M, D)
        h_max = h.max(dim=1).values  # (B*M, D)
        win_repr = torch.cat([h_char_attn, h_max], dim=-1).view(bsz, n_win, self.d_model * 2)

        if self.pooling == "attention":
            w_scores = self.win_attn(win_repr).squeeze(-1)  # (B, M)
            w_weights = torch.softmax(w_scores, dim=-1)
            doc_repr = torch.bmm(w_weights.unsqueeze(1), win_repr).squeeze(1)  # (B, 2D)
        else:
            w_weights = torch.full((bsz, n_win), 1.0 / n_win, device=windows.device)
            doc_repr = 0.5 * win_repr.mean(dim=1) + 0.5 * win_repr.max(dim=1).values

        if self.aux_feat_dim > 0 and aux_feats is not None:
            doc_repr = torch.cat([doc_repr, aux_feats], dim=-1)

        logits = self.head(doc_repr)
        if return_attn:
            return logits, w_weights, c_weights.view(bsz, n_win, seq_len)
        return logits


# ---------------------------------------------------------------------------
# 3. Fast vectorized text -> multi-window & LM tensor encoders
# ---------------------------------------------------------------------------
def build_char_lookup(vocab: dict[str, Any]) -> np.ndarray:
    table = np.full(256, UNK_INDEX, dtype=np.uint8)
    for ch, idx in vocab["stoi"].items():
        if len(ch) == 1 and ord(ch) < 256:
            table[ord(ch)] = idx
    return table


def encode_doc_multi_window(texts: list[str], vocab: dict[str, Any], n_windows: int) -> torch.Tensor:
    """Clinically targeted multi-window extraction preserving W2 max_len=80:
    - First 3 windows cover the high-signal clinical header, description, diagnosis & indication (0..240)
    - Window 4 anchors on explicit medication/dosage/assessment section if present
    - Remaining windows (if n_windows > 4) span evenly across the rest of the clinical note.
    """
    import re

    table = build_char_lookup(vocab)
    pad_id = vocab["stoi"].get(" ", UNK_INDEX)
    out = np.full((len(texts), n_windows, WINDOW_SIZE), pad_id, dtype=np.uint8)
    anchor_re = re.compile(
        r"(?:MEDICATIONS|PRESCRIPTION|IMPRESSION|ASSESSMENT|PROCEDURE|DIAGNOSIS|\d+\s*(?:mg|mL|mcg|q\d+h))",
        re.IGNORECASE,
    )

    for i, text in enumerate(texts):
        raw = np.frombuffer(text.encode("latin-1", errors="replace"), dtype=np.uint8)
        ids = table[raw]
        L = len(ids)
        if L <= WINDOW_SIZE:
            out[i, 0, :L] = ids
            continue
        max_start = L - WINDOW_SIZE

        starts: list[int] = [0]
        if n_windows >= 2:
            starts.append(min(WINDOW_SIZE, max_start))
        if n_windows >= 3:
            starts.append(min(2 * WINDOW_SIZE, max_start))
        if n_windows >= 4:
            m = anchor_re.search(text, pos=min(200, L))
            if m is not None:
                starts.append(max(0, min(m.start() - 10, max_start)))
            else:
                starts.append(max_start // 2)
        if n_windows > 4:
            extra = np.linspace(min(3 * WINDOW_SIZE, max_start), max_start, num=n_windows - 4, dtype=int)
            starts.extend(int(s) for s in extra)

        for w_idx, st in enumerate(starts[:n_windows]):
            out[i, w_idx] = ids[st : st + WINDOW_SIZE]
    return torch.from_numpy(out)


def encode_lm_windows(
    texts: list[str], vocab: dict[str, Any], stride: int, max_samples: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build (x: [N, 80], y: [N]) sliding windows for next-character medical LM."""
    table = build_char_lookup(vocab)
    xs, ys = [], []
    for text in texts:
        raw = np.frombuffer(text.encode("latin-1", errors="replace"), dtype=np.uint8)
        ids = table[raw]
        if len(ids) <= WINDOW_SIZE:
            continue
        for pos in range(0, len(ids) - WINDOW_SIZE, stride):
            xs.append(ids[pos : pos + WINDOW_SIZE])
            ys.append(ids[pos + WINDOW_SIZE])
    x_arr = np.asarray(xs, dtype=np.uint8)
    y_arr = np.asarray(ys, dtype=np.uint8)
    if len(x_arr) > max_samples:
        idx = np.sort(np.random.default_rng(SEED).choice(len(x_arr), size=max_samples, replace=False))
        x_arr, y_arr = x_arr[idx], y_arr[idx]
    return torch.from_numpy(x_arr), torch.from_numpy(y_arr)


def compute_class_weights(y: np.ndarray, n_classes: int, mode: str = "sqrt") -> torch.Tensor:
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    if mode == "inv":
        w = np.where(counts > 0, 1.0 / counts, 0.0)
    else:
        w = np.where(counts > 0, 1.0 / np.sqrt(counts), 0.0)
    w = w * (n_classes / max(w.sum(), 1e-8))
    return torch.tensor(w, dtype=torch.float32)


class FocalCrossEntropyLoss(nn.Module):
    def __init__(self, weight: torch.Tensor | None = None, gamma: float = 1.5, label_smoothing: float = 0.0):
        super().__init__()
        self.register_buffer("weight", weight)
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = nn.functional.cross_entropy(
            logits, targets, weight=self.weight, reduction="none", label_smoothing=self.label_smoothing
        )
        pt = torch.exp(-ce)
        return (((1.0 - pt) ** self.gamma) * ce).mean()


# ---------------------------------------------------------------------------
# 4. Zero-shot evaluations (W2 LM & W4 AE/VAE anomaly detection)
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_lm_model(
    model: nn.Module, x: torch.Tensor, y: torch.Tensor, device: torch.device, batch_size: int = 512
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    preds_all = []
    top5_hits = 0
    for i in range(0, len(x), batch_size):
        xb = x[i : i + batch_size].to(device).long()
        yb = y[i : i + batch_size].to(device).long()
        logits = model(xb)
        total_loss += nn.functional.cross_entropy(logits, yb, reduction="sum").item()
        preds_all.append(logits.argmax(dim=-1).cpu().numpy())
        top5 = logits.topk(5, dim=-1).indices
        top5_hits += (top5 == yb.unsqueeze(1)).any(dim=1).sum().item()

    y_np = y.numpy()
    p_np = np.concatenate(preds_all)
    avg_nll = total_loss / len(x)
    return {
        "nll": avg_nll,
        "perplexity": float(math.exp(min(avg_nll, 20.0))),
        "bpc": float(avg_nll / math.log(2.0)),
        "top1_accuracy": float(accuracy_score(y_np, p_np)),
        "top5_accuracy": float(top5_hits / len(x)),
        "f1_macro": float(f1_score(y_np, p_np, average="macro", zero_division=0)),
    }


def corrupt_prescription_window(text: str, rng: np.random.Generator) -> str:
    """Create realistic clinical anomalies: 100x dosage corruption, garbled units, or symbol noise."""
    mode = int(rng.integers(0, 3))
    if mode == 0:
        # 100x dosage error or impossible dose
        import re

        mutated, n = re.subn(r"\b(\d+)\b", lambda m: m.group(1) + "000", text, count=2)
        if n > 0:
            return mutated[:WINDOW_SIZE]
    if mode == 1:
        # Character transposition / garbling in clinical terms
        chars = list(text[:WINDOW_SIZE])
        for _ in range(min(12, len(chars) // 4)):
            a, b = rng.integers(0, len(chars), size=2)
            chars[a], chars[b] = chars[b], chars[a]
        return "".join(chars)
    # Out-of-domain non-clinical noise / archaic pseudo-text
    return "To be, or not to be, that is the question: Whether 'tis nobler in the mind to su"[:WINDOW_SIZE]


@torch.no_grad()
def evaluate_w4_anomaly_detection(
    val_texts: list[str], w1_vocab: dict[str, Any], device: torch.device
) -> list[dict[str, Any]]:
    """Zero-shot evaluation of W4 AE & VAE on valid medical notes vs corrupted prescriptions."""
    rng = np.random.default_rng(SEED)
    clean_wins = [t[:WINDOW_SIZE] for t in val_texts if len(t) >= WINDOW_SIZE][:400]
    anom_wins = [corrupt_prescription_window(t, rng) for t in clean_wins]
    labels = np.array([0] * len(clean_wins) + [1] * len(anom_wins))

    table = build_char_lookup(w1_vocab)
    all_texts = clean_wins + anom_wins
    x_ids = torch.from_numpy(
        np.asarray(
            [table[np.frombuffer(t.ljust(WINDOW_SIZE)[:WINDOW_SIZE].encode("latin-1", "replace"), dtype=np.uint8)] for t in all_texts],
            dtype=np.int64,
        )
    )

    results = []
    for name, ckpt_path in [("W4_AE_zeroshot", WORKSHOP4_AE_CKPT), ("W4_VAE_zeroshot", WORKSHOP4_VAE_CKPT)]:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        ae = TextAutoencoderW4(**ckpt["hparams"]).to(device).eval()
        ae.load_state_dict(ckpt["state_dict"])
        scores = []
        for i in range(0, len(x_ids), 256):
            xb = x_ids[i : i + 256].to(device)
            logits, mu, log_var = ae(xb)
            ce = nn.functional.cross_entropy(logits.transpose(1, 2), xb, reduction="none").mean(dim=1)
            scores.append(ce.cpu().numpy())
        s = np.concatenate(scores)
        results.append(
            {
                "model": name,
                "auc_roc": float(roc_auc_score(labels, s)),
                "pr_auc": float(average_precision_score(labels, s)),
                "mean_score_clean": float(s[labels == 0].mean()),
                "mean_score_anomaly": float(s[labels == 1].mean()),
            }
        )
    return results


# ---------------------------------------------------------------------------
# 5. Classifier Training & Evaluation Helpers (reused by Optuna & Phase 4)
# ---------------------------------------------------------------------------
@torch.no_grad()
def predict_classifier(
    model: MedicalCharTransformerClassifier,
    x_win: torch.Tensor,
    aux_feats: torch.Tensor | None,
    device: torch.device,
    batch_size: int = 128,
) -> np.ndarray:
    model.eval()
    logits_list = []
    for i in range(0, len(x_win), batch_size):
        xb = x_win[i : i + batch_size].to(device).long()
        ab = aux_feats[i : i + batch_size].to(device) if aux_feats is not None else None
        logits_list.append(model(xb, ab).cpu().numpy())
    return np.concatenate(logits_list, axis=0)


def train_classifier(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    vocab_size: int,
    n_classes: int,
    device: torch.device,
    cfg: dict[str, Any],
    *,
    train_aux: torch.Tensor | None = None,
    val_aux: torch.Tensor | None = None,
    pretrained: bool = True,
    unfreeze_layers: int = 2,
    lr_backbone: float = 1.5e-3,
    lr_head: float = 3.0e-3,
    weight_decay: float = 5e-3,
    dropout: float = 0.15,
    epochs: int = 12,
    batch_size: int | None = None,
    use_class_weights: bool = True,
    loss_type: str = "weighted_ce",
    label_smoothing: float = 0.05,
    pooling: str = "attention",
    warmup_ratio: float = 0.1,
    seed: int = SEED,
    trial_callback=None,
) -> tuple[MedicalCharTransformerClassifier, dict[str, Any]]:
    seed_everything(seed)
    bs = batch_size or int(cfg["batch_size_cls"])

    if pretrained:
        backbone = load_w2_pretrained(vocab_size, dropout=dropout)
    else:
        backbone = CharTransformerBackbone(vocab_size=vocab_size, dropout=dropout)

    aux_dim = int(train_aux.size(1)) if train_aux is not None else 0
    model = MedicalCharTransformerClassifier(
        backbone=backbone,
        n_classes=n_classes,
        aux_feat_dim=aux_dim,
        dropout=dropout,
        pooling=pooling,
    ).to(device)
    model.set_trainable_layers(unfreeze_layers)

    # Discriminative learning rates: gentler on pretrained W2 backbone, faster on new clinical head
    backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
    head_params = [
        p
        for n, p in model.named_parameters()
        if p.requires_grad and not n.startswith("backbone.")
    ]
    param_groups = []
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": lr_backbone})
    param_groups.append({"params": head_params, "lr": lr_head})

    optimizer = torch.optim.AdamW(param_groups, weight_decay=weight_decay)

    ds = (
        TensorDataset(train_x, train_aux, train_y)
        if train_aux is not None
        else TensorDataset(train_x, train_y)
    )
    dl_kw = dataloader_kwargs(device, num_workers=cfg["num_workers"], pin_memory=cfg["pin_memory"])
    loader = DataLoader(ds, batch_size=bs, shuffle=True, **dl_kw)

    total_steps = max(len(loader) * epochs, 1)
    warmup_steps = int(total_steps * warmup_ratio)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / max(warmup_steps, 1)
        prog = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    cw = compute_class_weights(train_y.numpy(), n_classes, mode="sqrt").to(device) if use_class_weights else None
    if loss_type == "focal":
        criterion: nn.Module = FocalCrossEntropyLoss(weight=cw, gamma=1.5, label_smoothing=label_smoothing)
    else:
        criterion = nn.CrossEntropyLoss(weight=cw, label_smoothing=label_smoothing)

    best_score = -1.0
    best_state = None
    best_metrics: dict[str, Any] = {}
    history = []
    patience = int(cfg.get("patience", 4))
    no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.perf_counter()
        tr_loss = 0.0
        tr_correct = 0
        tr_total = 0

        for batch in loader:
            if train_aux is not None:
                xb, ab, yb = batch[0].to(device).long(), batch[1].to(device), batch[2].to(device).long()
            else:
                xb, yb = batch[0].to(device).long(), batch[1].to(device).long()
                ab = None

            optimizer.zero_grad(set_to_none=True)
            with amp_context(device, enabled=bool(cfg["amp"]), dtype_name=cfg.get("amp_dtype", "bfloat16")):
                logits = model(xb, ab)
                loss = criterion(logits, yb)
            if torch.isnan(loss) or torch.isinf(loss):
                raise FloatingPointError(f"NaN/Inf loss detected at epoch {epoch}!")

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            scheduler.step()

            tr_loss += loss.item() * len(yb)
            tr_correct += (logits.argmax(dim=-1) == yb).sum().item()
            tr_total += len(yb)

        val_logits = predict_classifier(model, val_x, val_aux, device, batch_size=cfg["eval_batch_size"])
        val_probs = torch.softmax(torch.from_numpy(val_logits), dim=-1).numpy()
        val_preds = val_probs.argmax(axis=-1)
        val_y_np = val_y.numpy()

        tr_acc = tr_correct / max(tr_total, 1)
        val_acc = float(accuracy_score(val_y_np, val_preds))
        val_bacc = float(balanced_accuracy_score(val_y_np, val_preds))
        val_f1 = float(f1_score(val_y_np, val_preds, average="macro", zero_division=0))
        val_auc = float(roc_auc_score(val_y_np, val_probs, multi_class="ovr", average="macro"))
        val_loss = float(nn.functional.cross_entropy(torch.from_numpy(val_logits), val_y.long()).item())
        elapsed = time.perf_counter() - t0

        composite = 0.65 * val_acc + 0.35 * val_f1
        history.append(
            {
                "epoch": epoch,
                "train_loss": tr_loss / max(tr_total, 1),
                "train_acc": tr_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "val_f1_macro": val_f1,
                "val_auc": val_auc,
                "sec": elapsed,
            }
        )

        if trial_callback is not None:
            trial_callback(epoch, composite)

        if composite > best_score:
            best_score = composite
            best_state = cpu_state_dict(model)
            best_metrics = {
                "best_epoch": epoch,
                "train_accuracy": tr_acc,
                "val_accuracy": val_acc,
                "val_balanced_accuracy": val_bacc,
                "val_f1_macro": val_f1,
                "val_auc_roc_ovr_macro": val_auc,
                "val_loss": val_loss,
                "train_val_gap": tr_acc - val_acc,
                "composite_score": composite,
                "history": history,
            }
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_metrics


def train_medical_lm(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    vocab_size: int,
    device: torch.device,
    cfg: dict[str, Any],
    *,
    pretrained: bool = True,
    epochs: int | None = None,
) -> tuple[CharTransformerBackbone, dict[str, float]]:
    seed_everything(SEED)
    model = load_w2_pretrained(vocab_size, dropout=0.1) if pretrained else CharTransformerBackbone(vocab_size, dropout=0.1)
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    ep = epochs or int(cfg["epochs_lm"])
    bs = int(cfg["batch_size_lm"])
    loader = DataLoader(TensorDataset(train_x, train_y), batch_size=bs, shuffle=True)

    best_nll = float("inf")
    best_state = None
    best_metrics: dict[str, float] = {}

    for _ in range(ep):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device).long(), yb.to(device).long()
            optimizer.zero_grad(set_to_none=True)
            with amp_context(device, enabled=bool(cfg["amp"]), dtype_name=cfg.get("amp_dtype", "bfloat16")):
                loss = nn.functional.cross_entropy(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        m = evaluate_lm_model(model, val_x, val_y, device, batch_size=bs * 2)
        if m["nll"] < best_nll:
            best_nll = m["nll"]
            best_state = cpu_state_dict(model)
            best_metrics = m

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_metrics


def run_overfit_one_batch_check(
    train_x: torch.Tensor, train_y: torch.Tensor, vocab_size: int, n_classes: int, device: torch.device
) -> float:
    """Phase 3.1 ml-debugging sanity check: 1-batch overfit must reach >= 0.95 accuracy."""
    seed_everything(SEED)
    xb = train_x[:16].to(device).long()
    yb = train_y[:16].to(device).long()
    model = MedicalCharTransformerClassifier(load_w2_pretrained(vocab_size, dropout=0.0), n_classes, dropout=0.0).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    for _ in range(60):
        opt.zero_grad()
        loss = nn.functional.cross_entropy(model(xb), yb)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        acc = (model(xb).argmax(dim=-1) == yb).float().mean().item()
    return float(acc)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2: Zero-shot, transfer learning & 4 ablations.")
    parser.add_argument("--profile", default="auto", choices=("auto", "cpu_local", "rocm_rx9060xt"))
    parser.add_argument("--device", default="auto", choices=("auto", "rocm", "cuda", "cpu"))
    parser.add_argument("--mode", default="all", choices=("all", "zeroshot", "ablations", "lm", "quick_eval"))
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    cfg = load_profile(args.profile)
    ensure_dirs()
    dev_choice = cfg["device"] if args.device == "auto" else args.device
    device, desc = resolve_device(dev_choice, num_threads=cfg.get("num_threads"))
    seed_everything(args.seed)
    print(f"=== Phase 2: Transfer Learning (profile={cfg['profile_name']}, device={desc}, mode={args.mode}) ===")

    train_df = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    val_df = pd.read_parquet(PROCESSED_DIR / "val.parquet")
    w1_vocab = json.loads(WORKSHOP1_VOCAB.read_text(encoding="utf-8"))
    med_vocab = json.loads((PROCESSED_DIR / "medical_vocab.json").read_text(encoding="utf-8"))
    label_meta = json.loads((PROCESSED_DIR / "label_meta.json").read_text(encoding="utf-8"))
    n_classes = len(label_meta["label_names"])
    n_windows = int(cfg["n_windows"])

    # Clinical auxiliary features (fit strictly on train!)
    regex_ext = ClinicalRegexFeatures()
    tr_aux_np = regex_ext.fit_transform(train_df["text"]).toarray()
    va_aux_np = regex_ext.transform(val_df["text"]).toarray()
    aux_mean = tr_aux_np.mean(axis=0, keepdims=True)
    aux_std = tr_aux_np.std(axis=0, keepdims=True) + 1e-6
    tr_aux = torch.tensor((tr_aux_np - aux_mean) / aux_std, dtype=torch.float32)
    va_aux = torch.tensor((va_aux_np - aux_mean) / aux_std, dtype=torch.float32)

    if args.mode == "quick_eval":
        tr_x = encode_doc_multi_window(train_df["text"].tolist(), med_vocab, n_windows)
        va_x = encode_doc_multi_window(val_df["text"].tolist(), med_vocab, n_windows)
        tr_y = torch.tensor(train_df["label_id"].to_numpy(), dtype=torch.long)
        va_y = torch.tensor(val_df["label_id"].to_numpy(), dtype=torch.long)
        _, m = train_classifier(
            tr_x, tr_y, va_x, va_y, med_vocab["size"], n_classes, device, cfg,
            train_aux=tr_aux, val_aux=va_aux, epochs=min(8, int(cfg["epochs_ablation"])), seed=args.seed
        )
        print(f"VAL_ACCURACY={m['val_accuracy']:.6f}")
        print(f"VAL_F1_MACRO={m['val_f1_macro']:.6f}")
        print(f"TRAIN_VAL_GAP={m['train_val_gap']:.6f}")
        return

    # 1. Zero-shot W2 LM & W4 AE/VAE
    if args.mode in ("all", "zeroshot"):
        va_lm_w1_x, va_lm_w1_y = encode_lm_windows(
            val_df["text"].tolist(), w1_vocab, stride=cfg["lm_stride"], max_samples=cfg["lm_val_samples"]
        )
        w2_zs = load_w2_pretrained(w1_vocab["size"]).to(device)
        zs_lm = evaluate_lm_model(w2_zs, va_lm_w1_x, va_lm_w1_y, device, batch_size=cfg["batch_size_lm"] * 2)
        w4_anom = evaluate_w4_anomaly_detection(val_df["text"].tolist(), w1_vocab, device)
        zs_report = {
            "w2_shakespeare_original_test_acc": 0.4950,
            "w2_medical_zeroshot_lm": zs_lm,
            "w4_medical_zeroshot_anomaly": w4_anom,
        }
        (METRICS_DIR / "zeroshot_report.json").write_text(json.dumps(zs_report, indent=2), encoding="utf-8")
        print(
            f"[Zero-Shot W2 LM] acc={zs_lm['top1_accuracy']:.4f} (vs 0.4950 Shakespeare) | "
            f"f1_macro={zs_lm['f1_macro']:.4f} | ppl={zs_lm['perplexity']:.2f} | bpc={zs_lm['bpc']:.3f}"
        )
        for item in w4_anom:
            print(f"[Zero-Shot {item['model']}] anomaly AUC-ROC={item['auc_roc']:.4f} | PR-AUC={item['pr_auc']:.4f}")

    # 2. Medical Next-Character LM Transfer (W2 -> Medical LM)
    if args.mode in ("all", "lm"):
        tr_lm_x, tr_lm_y = encode_lm_windows(
            train_df["text"].tolist(), med_vocab, stride=cfg["lm_stride"], max_samples=cfg["lm_train_samples"]
        )
        va_lm_x, va_lm_y = encode_lm_windows(
            val_df["text"].tolist(), med_vocab, stride=cfg["lm_stride"], max_samples=cfg["lm_val_samples"]
        )
        lm_ft, lm_ft_m = train_medical_lm(tr_lm_x, tr_lm_y, va_lm_x, va_lm_y, med_vocab["size"], device, cfg, pretrained=True)
        torch.save(
            {"state_dict": cpu_state_dict(lm_ft), "hparams": lm_ft.hparams, "val_metrics": lm_ft_m},
            CHECKPOINTS_DIR / "medical_lm_finetuned.pt",
        )
        (METRICS_DIR / "medical_lm_val.json").write_text(json.dumps(lm_ft_m, indent=2), encoding="utf-8")
        print(
            f"[Fine-Tuned Medical LM] val_acc={lm_ft_m['top1_accuracy']:.4f} | "
            f"top5={lm_ft_m['top5_accuracy']:.4f} | ppl={lm_ft_m['perplexity']:.2f} | bpc={lm_ft_m['bpc']:.3f}"
        )

    # 3. 1-batch overfit check + 4 Mandatory Ablation Studies
    if args.mode in ("all", "ablations"):
        tr_x_med = encode_doc_multi_window(train_df["text"].tolist(), med_vocab, n_windows)
        va_x_med = encode_doc_multi_window(val_df["text"].tolist(), med_vocab, n_windows)
        tr_x_w1 = encode_doc_multi_window(train_df["text"].tolist(), w1_vocab, n_windows)
        va_x_w1 = encode_doc_multi_window(val_df["text"].tolist(), w1_vocab, n_windows)
        tr_y = torch.tensor(train_df["label_id"].to_numpy(), dtype=torch.long)
        va_y = torch.tensor(val_df["label_id"].to_numpy(), dtype=torch.long)

        overfit_acc = run_overfit_one_batch_check(tr_x_med, tr_y, med_vocab["size"], n_classes, device)
        print(f"[Debug Sanity] 1-batch overfit accuracy = {overfit_acc:.4f}")

        # Safe clinical augmentation (add 30% augmented copies of minority classes)
        rng = np.random.default_rng(SEED)
        class_counts = train_df["label_id"].value_counts()
        median_count = int(class_counts.median())
        aug_texts, aug_labels = list(train_df["text"]), list(train_df["label_id"])
        for cls_id, cnt in class_counts.items():
            if cnt < median_count:
                cls_texts = train_df.loc[train_df["label_id"] == cls_id, "text"].tolist()
                needed = min(median_count - cnt, len(cls_texts))
                for t in cls_texts[:needed]:
                    aug_texts.append(safe_clinical_augment(t, rng))
                    aug_labels.append(int(cls_id))
        tr_x_aug = encode_doc_multi_window(aug_texts, med_vocab, n_windows)
        tr_y_aug = torch.tensor(aug_labels, dtype=torch.long)
        tr_aux_aug_np = regex_ext.transform(aug_texts).toarray()
        tr_aux_aug = torch.tensor((tr_aux_aug_np - aux_mean) / aux_std, dtype=torch.float32)

        ep_ab = int(cfg["epochs_ablation"])
        ablation_specs = [
            # Ablation 1: Transferred W2 vs From Scratch
            ("A1_transfer_full_ft_medvocab", tr_x_med, tr_y, va_x_med, va_y, med_vocab["size"], None, None, True, 2, True),
            ("A1_from_scratch_medvocab", tr_x_med, tr_y, va_x_med, va_y, med_vocab["size"], None, None, False, 2, True),
            # Ablation 2: Medical Vocab Expansion vs Frozen W1 Vocab (digits/symbols -> <UNK>)
            ("A2_w1_vocab_no_expansion", tr_x_w1, tr_y, va_x_w1, va_y, w1_vocab["size"], None, None, True, 2, True),
            # Ablation 3: Balanced Class Weights vs Unweighted CE
            ("A3_unweighted_ce", tr_x_med, tr_y, va_x_med, va_y, med_vocab["size"], None, None, True, 2, False),
            # Ablation 4: Feature Reuse (frozen backbone) vs Partial Unfreeze vs Full FT + Safe Augment + Clinical Aux Fusion
            ("A4_feature_reuse_frozen", tr_x_med, tr_y, va_x_med, va_y, med_vocab["size"], None, None, True, 0, True),
            ("A4_transfer_plus_safe_augment", tr_x_aug, tr_y_aug, va_x_med, va_y, med_vocab["size"], None, None, True, 2, True),
            ("A4_transfer_hybrid_clinical_aux", tr_x_aug, tr_y_aug, va_x_med, va_y, med_vocab["size"], tr_aux_aug, va_aux, True, 2, True),
        ]

        rows = []
        best_overall_model = None
        best_overall_score = -1.0
        best_overall_meta: dict[str, Any] = {}

        for name, tx, ty, vx, vy, vsz, taux, vaux, pre, unfrz, cw in ablation_specs:
            model, m = train_classifier(
                tx, ty, vx, vy, vsz, n_classes, device, cfg,
                train_aux=taux, val_aux=vaux, pretrained=pre, unfreeze_layers=unfrz,
                use_class_weights=cw, epochs=ep_ab, seed=args.seed,
            )
            row = {
                "experiment": name,
                "pretrained_w2": pre,
                "vocab_size": vsz,
                "unfreeze_layers": unfrz,
                "class_weights": cw,
                "uses_clinical_aux": taux is not None,
                "best_epoch": m["best_epoch"],
                "train_accuracy": m["train_accuracy"],
                "val_accuracy": m["val_accuracy"],
                "val_balanced_accuracy": m["val_balanced_accuracy"],
                "val_f1_macro": m["val_f1_macro"],
                "val_auc_roc_ovr_macro": m["val_auc_roc_ovr_macro"],
                "train_val_gap": m["train_val_gap"],
            }
            rows.append(row)
            print(
                f"[Ablation] {name:32s} | val_acc={m['val_accuracy']:.4f} | "
                f"val_f1={m['val_f1_macro']:.4f} | val_auc={m['val_auc_roc_ovr_macro']:.4f} | gap={m['train_val_gap']:.3f}"
            )
            if m["composite_score"] > best_overall_score:
                best_overall_score = m["composite_score"]
                best_overall_model = model
                best_overall_meta = {
                    "experiment": name,
                    "vocab_size": vsz,
                    "n_classes": n_classes,
                    "n_windows": n_windows,
                    "aux_feat_dim": int(taux.size(1)) if taux is not None else 0,
                    "aux_mean": aux_mean.tolist() if taux is not None else None,
                    "aux_std": aux_std.tolist() if taux is not None else None,
                    "metrics": {k: v for k, v in m.items() if k != "history"},
                }

        ab_df = pd.DataFrame(rows)
        ab_df.to_csv(METRICS_DIR / "ablations.csv", index=False)

        if best_overall_model is not None:
            torch.save(
                {"state_dict": cpu_state_dict(best_overall_model), "meta": best_overall_meta},
                CHECKPOINTS_DIR / "transfer_base_best.pt",
            )


if __name__ == "__main__":
    main()
