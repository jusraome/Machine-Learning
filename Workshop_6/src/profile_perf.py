"""Phase 3.2: PyTorch performance profiler (CPU & AMD ROCm / CUDA) and torch.compile check."""
from __future__ import annotations

import argparse
import json
import time

import torch
from torch.profiler import ProfilerActivity, profile

from src.config import METRICS_DIR, PROCESSED_DIR, ensure_dirs, load_profile
from src.device import amp_context, resolve_device, seed_everything
from src.transfer import MedicalCharTransformerClassifier, load_w2_pretrained


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile MedicalCharTransformerClassifier throughput & memory.")
    parser.add_argument("--profile", default="auto", choices=("auto", "cpu_local", "rocm_rx9060xt"))
    parser.add_argument("--device", default="auto", choices=("auto", "rocm", "cuda", "cpu"))
    args = parser.parse_args()

    cfg = load_profile(args.profile)
    ensure_dirs()
    dev_choice = cfg["device"] if args.device == "auto" else args.device
    device, desc = resolve_device(dev_choice, num_threads=cfg.get("num_threads"))
    seed_everything(cfg["seed"])

    med_vocab = json.loads((PROCESSED_DIR / "medical_vocab.json").read_text(encoding="utf-8"))
    label_meta = json.loads((PROCESSED_DIR / "label_meta.json").read_text(encoding="utf-8"))

    bs = int(cfg["batch_size_cls"])
    n_win = int(cfg["n_windows"])
    model = MedicalCharTransformerClassifier(
        load_w2_pretrained(med_vocab["size"]), n_classes=len(label_meta["label_names"]), aux_feat_dim=14
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)

    x = torch.randint(0, med_vocab["size"], (bs, n_win, 80), device=device)
    aux = torch.randn(bs, 14, device=device)
    y = torch.randint(0, len(label_meta["label_names"]), (bs,), device=device)

    # Warmup
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        with amp_context(device, enabled=bool(cfg["amp"]), dtype_name=cfg.get("amp_dtype", "bfloat16")):
            loss = torch.nn.functional.cross_entropy(model(x, aux), y)
        loss.backward()
        opt.step()

    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    activities = [ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)

    t0 = time.perf_counter()
    with profile(activities=activities, record_shapes=True, profile_memory=True) as prof:
        for _ in range(5):
            opt.zero_grad(set_to_none=True)
            with amp_context(device, enabled=bool(cfg["amp"]), dtype_name=cfg.get("amp_dtype", "bfloat16")):
                loss = torch.nn.functional.cross_entropy(model(x, aux), y)
            loss.backward()
            opt.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    docs_per_sec = (5 * bs) / max(elapsed, 1e-6)
    peak_vram_mb = (
        torch.cuda.max_memory_allocated() / (1024**2) if device.type == "cuda" else 0.0
    )

    # Check torch.compile status (graph-break check)
    compile_status = "skipped_on_cpu_profile"
    if cfg.get("torch_compile", False) and device.type == "cuda":
        try:
            compiled = torch.compile(model, fullgraph=False)
            with amp_context(device, enabled=True, dtype_name=cfg.get("amp_dtype", "bfloat16")):
                _ = compiled(x, aux)
            compile_status = "ok"
        except Exception as exc:  # noqa: BLE001
            compile_status = f"fallback ({type(exc).__name__}: {exc})"

    top_ops = prof.key_averages().table(sort_by="cpu_time_total", row_limit=10)
    report = {
        "profile": cfg["profile_name"],
        "device": desc,
        "batch_size": bs,
        "n_windows": n_win,
        "amp": bool(cfg["amp"]),
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "docs_per_sec": round(docs_per_sec, 2),
        "ms_per_step": round((elapsed / 5.0) * 1000.0, 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "torch_compile_status": compile_status,
    }
    (METRICS_DIR / "profiler_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("\nTop 10 PyTorch ops:\n" + top_ops)


if __name__ == "__main__":
    main()
