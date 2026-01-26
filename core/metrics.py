# core/metrics.py
"""
Metrics module: converts raw YOLO confidences into your
"predicted success rate" percentages and image-level summaries.

This file should NOT:
- load models
- read/write images
- deal with folders or CSV files

It should ONLY:
- convert confidences -> percentages
- compute averages
- compute aggregated statistics
"""

from __future__ import annotations

from typing import List, Dict
import numpy as np


def conf_to_success_pct(conf: float, conf_max: float) -> float:
    """
    Convert a YOLO confidence value into your "predicted success rate" (%).

    Example:
      conf = 0.15, conf_max = 0.40
      -> (0.15 / 0.40) * 100 = 37.5

    Output is clamped to [0, 100].
    """
    if conf_max <= 0:
        return 0.0

    pct = (conf / conf_max) * 100.0
    return float(max(0.0, min(100.0, pct)))


def confs_to_percentages(confs: List[float], conf_max: float) -> List[float]:
    """
    Convert a list of YOLO confidences into a list of success percentages.
    """
    return [conf_to_success_pct(c, conf_max) for c in confs]


def average(values: List[float]) -> float:
    """
    Safe average:
      - returns 0.0 for empty lists
    """
    if not values:
        return 0.0
    return float(np.mean(values))


def summarize_image(confs: List[float], conf_max: float) -> Dict[str, object]:
    """
    Build all image-level metrics from raw confidences.

    Returns a dict that can be merged into a CSV row.

    Output schema:
      {
        "percentages": List[float],     # per-person success %
        "avg_percentage": float,        # average success %
      }
    """
    percentages = confs_to_percentages(confs, conf_max)
    avg_pct = average(percentages)

    return {
        "percentages": [round(p, 2) for p in percentages],
        "avg_percentage": round(avg_pct, 2),
    }


def coverage_stats(amounts: List[int], expected_people: int) -> Dict[int, float]:
    """
    Compute aggregated coverage statistics across all images.

    For each k in [1..expected_people]:
      "At least k people spotted" -> percentage of images

    Returns:
      { k: percentage_of_images }

    Example:
      amounts = [2, 1, 0, 3], expected_people=3
      -> {
           1: 75.0,
           2: 50.0,
           3: 25.0
         }
    """
    if not amounts:
        return {}

    total = len(amounts)
    amounts_np = np.array(amounts, dtype=int)

    stats = {}
    for k in range(1, expected_people + 1):
        stats[k] = round(float(np.mean(amounts_np >= k) * 100.0), 2)

    return stats
