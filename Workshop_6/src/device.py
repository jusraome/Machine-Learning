"""Multi-hardware device resolution supporting AMD ROCm (RX 9060 XT / gfx1200), CUDA, and CPU."""
from __future__ import annotations

import platform
import random
from contextlib import nullcontext
from typing import Tuple

import numpy as np
import torch

from src.config import load_profile

DEVICE_CHOICES = ("auto", "rocm", "cuda", "cpu")


def is_rocm_build() -> bool:
    return getattr(torch.version, "hip", None) is not None


def _gpu_label() -> str:
    name = torch.cuda.get_device_name(0)
    if is_rocm_build():
        return f"AMD ROCm/HIP ({name}, hip={torch.version.hip})"
    return f"NVIDIA CUDA ({name}, cuda={torch.version.cuda})"


def resolve_device(preferred: str = "auto", num_threads: int | None = None) -> Tuple[torch.device, str]:
    """Resolve compute device cleanly with deterministic CPU thread tuning."""
    choice = (preferred or "auto").lower()
    if choice not in DEVICE_CHOICES:
        raise ValueError(f"Invalid device {preferred!r}. Valid choices: {DEVICE_CHOICES}")

    if num_threads is not None and num_threads > 0:
        torch.set_num_threads(int(num_threads))

    if choice == "cpu":
        return torch.device("cpu"), f"CPU ({torch.get_num_threads()} threads)"

    if choice in ("rocm", "cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"Requested --device {choice}, but no ROCm/CUDA GPU is available in this PyTorch build. "
                "For AMD Radeon RX 9060 XT (gfx1200), install ROCm PyTorch via "
                "`pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ \"torch[device-gfx1200]\"` "
                "or run with `--profile cpu_local --device cpu`."
            )
        if choice == "rocm" and not is_rocm_build():
            raise RuntimeError(
                "Requested --device rocm, but this PyTorch build does not have HIP/ROCm support."
            )
        return torch.device("cuda"), _gpu_label()

    # auto
    if torch.cuda.is_available():
        return torch.device("cuda"), _gpu_label()
    return torch.device("cpu"), f"CPU ({torch.get_num_threads()} threads)"


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def amp_context(device: torch.device, enabled: bool, dtype_name: str = "bfloat16"):
    """Safe autocast context manager for ROCm/CUDA (no-op on CPU when disabled)."""
    if not enabled or device.type != "cuda":
        return nullcontext()
    dtype = torch.bfloat16 if dtype_name == "bfloat16" else torch.float16
    return torch.amp.autocast(device_type="cuda", dtype=dtype)


def dataloader_kwargs(device: torch.device, num_workers: int = 0, pin_memory: bool = False) -> dict:
    """DataLoader kwargs safe on Linux ROCm, Windows ROCm, CUDA, and CPU."""
    use_pin = bool(pin_memory and device.type == "cuda" and not (is_rocm_build() and platform.system() == "Windows"))
    kw: dict = {"pin_memory": use_pin, "num_workers": int(num_workers)}
    if num_workers > 0:
        kw["persistent_workers"] = True
    return kw


def cpu_state_dict(module: torch.nn.Module) -> dict:
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Verify Workshop 6 hardware profile & PyTorch device.")
    parser.add_argument("--profile", default="auto", choices=("auto", "cpu_local", "rocm_rx9060xt"))
    parser.add_argument("--device", default="auto", choices=DEVICE_CHOICES)
    args = parser.parse_args()

    cfg = load_profile(args.profile)
    dev_choice = cfg["device"] if args.device == "auto" else args.device
    device, desc = resolve_device(dev_choice, num_threads=cfg.get("num_threads"))
    print(f"Profile: {cfg['profile_name']} | Device: {device} | {desc}")
    print(f"PyTorch: {torch.__version__} | HIP: {getattr(torch.version, 'hip', None)} | CUDA: {torch.version.cuda}")
    x = torch.randn(256, 256, device=device)
    y = x @ x.T
    print(f"Matmul smoke test: OK (shape={tuple(y.shape)}, mean={y.mean().item():.4f})")


if __name__ == "__main__":
    main()
