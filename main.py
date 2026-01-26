# main.py
"""
Main entry point for the ATR_test pipeline.

Responsibilities:
- parse CLI arguments
- resolve input/output paths (interactive if needed)
- build runtime (CPU/GPU)
- load model
- run pipeline
"""

from pathlib import Path
import argparse

from ultralytics import YOLO

import config
from core.io_paths import collect_images, make_output_paths
from core.pipeline import run_pipeline
from perf.runtime import build_runtime


def parse_args():
    ap = argparse.ArgumentParser(description="People detection + report pipeline")

    ap.add_argument(
        "--in",
        dest="in_dir",
        default=None,
        help="Input image folder (omit to be prompted)",
    )

    ap.add_argument(
        "--out",
        dest="out_dir",
        default=str(config.DEFAULT_OUTPUT_DIR),
        help=f"Output folder (default: {config.DEFAULT_OUTPUT_DIR})",
    )

    ap.add_argument(
        "--model",
        default=config.MODEL_PATH,
        help="YOLO model path or name",
    )

    ap.add_argument(
        "--conf",
        type=float,
        default=config.CONF_THRESHOLD,
        help="YOLO confidence threshold",
    )

    ap.add_argument(
        "--expected",
        type=int,
        default=config.EXPECTED_PEOPLE,
        help="Expected people per image (for graph)",
    )

    ap.add_argument(
        "--cpu",
        action="store_true",
        help="Force CPU even if GPU is available",
    )

    return ap.parse_args()


def main():
    args = parse_args()

    # -------- Input directory resolution --------
    if args.in_dir is None:
        input_dir = config.prompt_for_input_dir(config.DEFAULT_INPUT_DIR)
    else:
        input_dir = Path(args.in_dir)

    input_dir.mkdir(parents=True, exist_ok=True)

    # -------- Output paths --------
    output_dir = Path(args.out_dir)
    out_paths = make_output_paths(output_dir)

    # -------- Runtime (CPU / GPU) --------
    runtime = build_runtime(prefer_gpu=not args.cpu)

    # -------- Load model --------
    print(f"📦 Loading model: {args.model}")
    model = YOLO(args.model)

    # -------- Collect images --------
    images = collect_images(input_dir, exts=config.IMAGE_EXTS)
    print(f"🖼️ Found {len(images)} images")

    if not images:
        print("⚠️ No images found. Exiting.")
        return

    # -------- Run pipeline --------
    run_pipeline(
        model=model,
        images=images,
        out_paths=out_paths,
        conf=args.conf,
        pred_conf_max=config.PRED_CONF_MAX,
        expected_people=args.expected,
        device=runtime.device,
    )


if __name__ == "__main__":
    main()
