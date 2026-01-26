# core/detector.py
"""
Detector module: YOLO model loading + person detection + drawing boxes + saving annotated images.

This file should NOT:
- decide input/output folders
- create CSVs
- create graphs
- compute your "predicted success %" metric

It should ONLY:
- load the model
- run inference (optionally on GPU)
- return detections (boxes + confidences)
- produce/save an annotated image
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union, Dict, Any, Tuple, List

import cv2
import numpy as np
from ultralytics import YOLO


# COCO person class id for Ultralytics COCO models
COCO_PERSON_CLASS_ID = 0


def load_model(model_path: str, device: Union[str, int] = "cpu") -> YOLO:
    """
    Load a YOLO model. `model_path` can be:
      - "yolov8n.pt" (auto-download)
      - an absolute/relative path to your .pt

    `device` can be:
      - "cpu"
      - 0, 1, ... for GPU index

    Note: Ultralytics can also accept device in predict() calls.
    Loading the model once and reusing it is faster.
    """
    model = YOLO(model_path)

    # Not all versions require model.to(device), but it doesn't hurt.
    # If device is an int, it refers to CUDA device index.
    try:
        model.to(device)
    except Exception:
        # Some Ultralytics versions handle device only in predict()
        pass

    return model


def predict_people(
    model: YOLO,
    img_bgr: np.ndarray,
    conf: float,
    device: Union[str, int] = "cpu",
    classes: Optional[List[int]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Run YOLO inference on one BGR image and return:
      - boxes_xyxy: (N,4) float array [x1,y1,x2,y2]
      - confs:      (N,) float array confidence per box

    `classes`:
      - if None: defaults to [COCO_PERSON_CLASS_ID]
      - set to None explicitly if you want to detect all classes (debugging)
    """
    # Default: detect "person" only (COCO class 0)
    if classes is None:
        classes = [COCO_PERSON_CLASS_ID]

    # Ultralytics returns a list of Results (1 per image)
    r = model.predict(
        source=img_bgr,
        conf=conf,
        classes=classes,
        device=device,
        verbose=False,
    )[0]

    if r.boxes is None or len(r.boxes) == 0:
        return np.empty((0, 4), dtype=float), np.array([], dtype=float)

    # IMPORTANT: convert tensors -> CPU -> NumPy so OpenCV can use them
    boxes_xyxy = r.boxes.xyxy.detach().cpu().numpy()
    confs = r.boxes.conf.detach().cpu().numpy()

    return boxes_xyxy, confs


def draw_boxes(
    img_bgr: np.ndarray,
    boxes_xyxy: np.ndarray,
    confs: np.ndarray,
    color_bgr: Tuple[int, int, int] = (0, 0, 255),  # red in BGR
    thickness: int = 2,
    font_scale: float = 0.5,
) -> np.ndarray:
    """
    Draw rectangles + confidence labels on a copy of img_bgr and return it.

    OpenCV uses BGR order.
    """
    out = img_bgr.copy()

    for (x1, y1, x2, y2), c in zip(boxes_xyxy, confs):
        x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
        cv2.rectangle(out, (x1, y1), (x2, y2), color_bgr, thickness)

        label = f"person {float(c):.2f}"

        # Draw a filled label background for readability
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        cv2.rectangle(out, (x1, y1 - th - 6), (x1 + tw + 4, y1), color_bgr, -1)
        cv2.putText(
            out,
            label,
            (x1 + 2, y1 - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return out


def process_single_image(
    model: YOLO,
    img_path: Path,
    out_img_dir: Path,
    conf: float,
    device: Union[str, int] = "cpu",
    classes: Optional[List[int]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Full per-image pipeline for detection + saving annotated output.

    Returns a dict with stable keys used by your pipeline/report code.
    Returns None if the image can't be read.

    Returned keys:
      - image_name
      - image_path
      - annotated_path
      - amount_spotted
      - confs (list[float])   # raw confidences for later metric computation
    """
    img = cv2.imread(str(img_path))
    if img is None:
        print(f"⚠️ Could not read: {img_path}")
        return None

    boxes_xyxy, confs = predict_people(
        model=model,
        img_bgr=img,
        conf=conf,
        device=device,
        classes=classes,
    )

    annotated = draw_boxes(img, boxes_xyxy, confs)

    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_name = f"{img_path.stem}_people{img_path.suffix}"
    out_path = out_img_dir / out_name

    ok = cv2.imwrite(str(out_path), annotated)
    if not ok:
        print(f"❌ Failed to write output image: {out_path}")
        return None

    return {
        "image_name": img_path.name,
        "image_path": str(img_path),
        "annotated_path": str(out_path),
        "amount_spotted": int(len(confs)),
        "confs": [float(x) for x in confs],  # JSON/CSV friendly
    }

