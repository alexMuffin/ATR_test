# perf/profiler.py
"""
Lightweight profiler utilities.
No dependency on core or YOLO.
"""

from __future__ import annotations
import time
from contextlib import contextmanager


@contextmanager
def timed(section: str):
    start = time.perf_counter()
    yield
    end = time.perf_counter()
    print(f"⏱️ {section}: {(end - start):.3f}s")
