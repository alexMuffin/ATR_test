# core/io_paths.py
"""
I/O paths module: handles input discovery and output directory structure.

This file should NOT:
- load models
- run inference
- compute metrics
- create plots

It should ONLY:
- collect input image paths
- create/validate output directories
- define consistent output locations
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Dict, Set


# Default supported image extensions (lowercase)
DEFAULT_IMAGE_EXTS: Set[str] = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"
}


def collect_images(input_dir: Path, exts: Set[str] = DEFAULT_IMAGE_EXTS) -> List[Path]:
    """
    Recursively collect image files from `input_dir`.

    Args:
        input_dir: root directory containing images
        exts: allowed file extensions (lowercase)

    Returns:
        List of Paths to image files (sorted for reproducibility)
    """
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input path is not a directory: {input_dir}")

    images = [
        p for p in input_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in exts
    ]

    # Sort paths to ensure stable ordering (important for CSV + reproducibility)
    images.sort()
    return images


def ensure_dir(path: Path) -> Path:
    """
    Ensure a directory exists (mkdir -p behavior).

    Returns the same Path for fluent usage.
    """
    path.mkdir(parents=True, exist_ok=True)
    return path


def make_output_paths(output_root: Path) -> Dict[str, Path]:
    """
    Create and return a standard output directory structure.

    Structure:
        output_root/
            annotated/
            report.csv
            summary_graph.png

    Returns:
        {
          "root": Path,
          "annotated": Path,
          "csv": Path,
          "graph": Path,
        }
    """
    output_root = ensure_dir(output_root)

    annotated_dir = ensure_dir(output_root / "annotated")

    return {
        "root": output_root,
        "annotated": annotated_dir,
        "csv": output_root / "report.csv",
        "graph": output_root / "summary_graph.png",
    }
