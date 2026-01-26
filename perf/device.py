# perf/device.py
"""
Device utilities: CPU / GPU selection.
This file must not import YOLO, torch models, or core modules.
"""

from __future__ import annotations
import torch


def cuda_available() -> bool:
    """Return True if CUDA GPU is available."""
    return torch.cuda.is_available()


def pick_device(prefer_gpu: bool = True):
    """
    Decide which device to use for inference.

    Returns:
      - 0       -> first CUDA GPU
      - "cpu"   -> CPU
    """
    if prefer_gpu and cuda_available():
        return 0
    return "cpu"


def device_name(device) -> str:
    """Human-readable device name for logging."""
    if device == "cpu":
        return "CPU"
    return f"CUDA:{device}"
