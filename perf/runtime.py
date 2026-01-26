# perf/runtime.py
"""
Runtime context for a single execution.
Controls *how* the pipeline runs, not *what* it does.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Union

from perf.device import pick_device, device_name


@dataclass(frozen=True)
class RuntimeConfig:
    """
    Immutable runtime configuration.
    Safe to pass around without side effects.
    """
    prefer_gpu: bool = True
    device: Union[str, int] = "cpu"


def build_runtime(prefer_gpu: bool = True) -> RuntimeConfig:
    """
    Create a runtime configuration.
    Single-threaded by design.
    """
    device = pick_device(prefer_gpu=prefer_gpu)

    print(f"🖥️ Runtime device selected: {device_name(device)}")

    return RuntimeConfig(
        prefer_gpu=prefer_gpu,
        device=device,
    )
