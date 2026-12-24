"""Pick the device and mixed-precision mode for the current machine.

- CUDA with bf16 support (A100, L4, ...): bf16 autocast.
- CUDA without bf16 (Kaggle T4 / P100):   fp16 autocast + loss scaling, fp32 master weights.
- Apple Silicon (MPS):                     bf16 autocast.
- CPU:                                     fp32.
Weights are always loaded in fp32; only the forward/backward math runs in reduced precision.
"""
import torch


def detect_precision(override: str | None = None) -> dict:
    if torch.cuda.is_available():
        device = "cuda"
        auto = "bf16" if torch.cuda.is_bf16_supported(including_emulation=False) else "fp16"
        name = torch.cuda.get_device_name(0)
        count = torch.cuda.device_count()
    elif torch.backends.mps.is_available():
        device, auto, name, count = "mps", "bf16", "Apple MPS", 1
    else:
        device, auto, name, count = "cpu", "fp32", "CPU", 1
    precision = override or auto
    if precision not in ("bf16", "fp16", "fp32"):
        raise ValueError(f"precision must be bf16, fp16 or fp32, got {precision}")
    return {"device": device, "device_name": name, "device_count": count, "precision": precision}
