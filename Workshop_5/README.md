# Workshop 5 — GANs and Data Augmentation (with AMD Radeon RX 9060 XT support)

Synthetic sequence generation project (Vanilla GAN and WGAN-GP) and retraining of the Workshop 2 Transformer.

The code automatically supports:
- **AMD ROCm / HIP** (recommended for **AMD Radeon RX 9060 XT / `gfx1200`** on Linux and Windows 11)
- **NVIDIA CUDA** (e.g., Google Colab)
- **DirectML** (`torch-directml` on Windows as a basic alternative)
- **CPU** as a fallback

---

## Installation for AMD Radeon RX 9060 XT (`gfx1200`)

> **Recommendation:** Use **Python 3.12** and install PyTorch with ROCm **first**, followed by `requirements.txt`.

### Option A: Linux (recommended)

1. Install the AMDGPU driver and ROCm runtime (Ubuntu 24.04 `noble` example):
   ```bash
   wget https://repo.radeon.com/amdgpu-install/latest/ubuntu/noble/amdgpu-install_latest_all.deb
   sudo apt install -y ./amdgpu-install_latest_all.deb
   sudo amdgpu-install -y --usecase=graphics,rocm
   sudo usermod -aG render,video $USER
   sudo reboot
   ```

2. Create a virtual environment and install PyTorch ROCm for `gfx1200` and the dependencies:
   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate
   python -m pip install --upgrade pip
   python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "torch[device-gfx1200]"
   python -m pip install -r requirements.txt
   ```

### Option B: Windows 11 (native ROCm)

1. Install the latest **AMD Software: Adrenalin Edition** drivers and **Microsoft Visual C++ Redistributable**.
2. Open PowerShell inside `Workshop_5` and run:
   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "torch[device-gfx1200]"
   python -m pip install -r requirements.txt
   ```

> **About DirectML (`torch-directml`):** If you are using Windows without ROCm, the code automatically supports `--device dml`. However, DirectML has limited support for second-order autograd (*gradient penalty* in `train_wgan.py`). To train the **WGAN-GP** on an RX 9060 XT, use **ROCm**.

---

## GPU Verification

Before training, run the included diagnostic:

```bash
python -m src.check_gpu
```

You should see your **AMD Radeon RX 9060 XT**, the `gfx1200` architecture, and `[OK]` for both the matrix multiplication test and the second-order autograd test (WGAN-GP).

---

## Pipeline Execution

All scripts accept `--device {auto,rocm,cuda,dml,cpu}` (default: `auto`):

```bash
# 1. Train Vanilla GAN
python -m src.train_gan --epochs 50 --batch-size 128 --device rocm

# 2. Train WGAN-GP
python -m src.train_wgan --epochs 20 --batch-size 128 --device rocm

# 3. Generate samples
python -m src.generate_samples --checkpoint checkpoints/gan_wgan_last.pt --num-samples 5

# 4. Evaluate both GANs
python -m src.evaluate_gan --num-samples 1000

# 5. Data augmentation and Transformer retraining (requires Workshop_1 and Workshop_2)
python -m src.augmentation_and_retrain --syntethic-count 1000 --device rocm
```
