# core/pipeline.py
"""
Pipeline module: orchestrates a full run over an input folder:
- loops over images
- calls detector (YOLO + annotated images)
- calls metrics (your success % logic)
- produces a DataFrame
- writes CSV
- writes the aggregate graph PNG

This file intentionally *does not*:
- prompt the user for paths (belongs in main/config)
- define defaults (belongs in config.py)
"""

from __future__ import annotations

from pathlib import Path
from typing import Union, Dict, Any, List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from core.detector import process_single_image
from core.metrics import summarize_image, coverage_stats


def run_on_images(
    model,
    images: List[Path],
    out_paths: Dict[str, Path],
    conf: float,
    pred_conf_max: float,
    device: Union[str, int] = "cpu",
) -> pd.DataFrame:
    """
    Run detection on a list of image Paths, save annotated images,
    and return a DataFrame with one row per image.

    CSV columns (stable contract):
      - image_id
      - image_name
      - amount_spotted
      - percentages (semicolon-separated)
      - avg_percentage
      - image_path
      - annotated_path
    """
    rows: List[Dict[str, Any]] = []

    for idx, img_path in enumerate(images, start=1):
        res = process_single_image(
            model=model,
            img_path=img_path,
            out_img_dir=out_paths["annotated"],
            conf=conf,
            device=device,
            classes=None,  # detector defaults to COCO person-only; change if you want all classes
        )
        if res is None:
            print(f"⚠️ Skipped (unreadable or write-failed): {img_path}")
            continue

        # Compute your % metrics from raw confidences
        m = summarize_image(confs=res["confs"], conf_max=pred_conf_max)

        row = {
            "image_id": idx,
            "image_name": res["image_name"],
            "amount_spotted": res["amount_spotted"],
            # store as a single CSV-friendly field
            "percentages": ";".join([f"{p:.2f}" for p in m["percentages"]]),
            "avg_percentage": m["avg_percentage"],
            "image_path": res["image_path"],
            "annotated_path": res["annotated_path"],
        }
        rows.append(row)

        print(
            f"✅ {img_path.name}: spotted={row['amount_spotted']} "
            f"avg%={row['avg_percentage']}"
        )

    df = pd.DataFrame(
        rows,
        columns=[
            "image_id",
            "image_name",
            "amount_spotted",
            "percentages",
            "avg_percentage",
            "image_path",
            "annotated_path",
        ],
    )
    return df


def save_csv(df: pd.DataFrame, csv_path: Path) -> None:
    """Save the report CSV."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False, encoding="utf-8")
    print(f"📄 CSV saved: {csv_path}")


def save_aggregate_graph(
    df: pd.DataFrame,
    expected_people: int,
    graph_path: Path,
) -> None:
    """
    Create a bar chart:
      "At least 1 person spotted" -> % of images
      "At least 2 people spotted" -> % of images
      ...
      up to expected_people

    Saved to graph_path as PNG.
    """
    graph_path.parent.mkdir(parents=True, exist_ok=True)

    if df.empty:
        print("⚠️ No rows in DataFrame. Skipping graph.")
        return

    amounts = df["amount_spotted"].astype(int).tolist()
    stats = coverage_stats(amounts, expected_people=expected_people)

    ks = list(stats.keys())
    perc = [stats[k] for k in ks]

    plt.figure()
    plt.bar([str(k) for k in ks], perc)
    plt.xlabel("At least K people spotted")
    plt.ylabel("Percent of images (%)")
    plt.title("Detection coverage across images")
    plt.ylim(0, 100)
    plt.savefig(graph_path, dpi=200, bbox_inches="tight")
    plt.close()

    print(f"📊 Graph saved: {graph_path}")


def run_pipeline(
    model,
    images: List[Path],
    out_paths: Dict[str, Path],
    conf: float,
    pred_conf_max: float,
    expected_people: int,
    device: Union[str, int] = "cpu",
) -> pd.DataFrame:
    """
    High-level pipeline:
      1) run detection over images + build df
      2) write CSV
      3) write aggregate graph

    Returns:
      DataFrame with per-image rows.
    """
    df = run_on_images(
        model=model,
        images=images,
        out_paths=out_paths,
        conf=conf,
        pred_conf_max=pred_conf_max,
        device=device,
    )

    save_csv(df, out_paths["csv"])
    save_aggregate_graph(df, expected_people=expected_people, graph_path=out_paths["graph"])

    # Helpful summary
    if not df.empty:
        mean_spotted = float(np.mean(df["amount_spotted"]))
        mean_pct = float(np.mean(df["avg_percentage"]))
        print(f"\nSummary: images={len(df)} mean_spotted={mean_spotted:.2f} mean_avg%={mean_pct:.2f}")

    return df
