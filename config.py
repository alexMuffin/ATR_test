# config.py
"""
Global configuration and defaults.

This file should only define constants and simple helpers.
No heavy logic, no model loading, no file I/O.
"""

from pathlib import Path

# ---------------- PATH DEFAULTS ----------------

DEFAULT_INPUT_DIR = Path(r"C:\Users\alexk\PycharmProjects\ATR_test\input_dir")
DEFAULT_OUTPUT_DIR = Path(r"C:\Users\alexk\PycharmProjects\ATR_test\output_dir")

# ---------------- MODEL SETTINGS ----------------

MODEL_PATH = "models/yolov8x.pt"     # COCO pretrained person model
CONF_THRESHOLD = 0.12         # YOLO confidence threshold
PRED_CONF_MAX = 0.40          # Your custom success-range max
EXPECTED_PEOPLE = 4           # Expected people per image (for graph)

# ---------------- IMAGE SETTINGS ----------------

IMAGE_EXTS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"
}

# ---------------- RUNTIME SETTINGS ----------------

PREFER_GPU = True             # Prefer GPU if available

# ---------------- INTERACTIVE HELPERS ----------------

def prompt_for_input_dir(default: Path) -> Path:
    """
    Ask user whether to use default input directory or provide a custom one.
    """
    ans = input(
        f"Use default input folder?\n"
        f"[ {default} ]\n"
        f"(Y/n): "
    ).strip().lower()

    if ans in ("", "y", "yes"):
        return default

    custom = input("Enter custom input folder path: ").strip()
    return
