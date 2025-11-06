import os
from pathlib import Path
import cv2
from ultralytics import YOLO
import torch

# model = YOLO("yolov10x.pt")           # or yolov8x.pt
# results = model.predict(
#     source="inputs",                 # or a folder of images
#     device=0,                        # 0 = first CUDA GPU
#     half=True,                       # FP16 for speed on RTX
#     imgsz=640
# )
print("CUDA:", torch.cuda.is_available(), torch.cuda.get_device_name(0))



# ---------- SETTINGS ----------
DEFAULT_INPUT_FOLDER = Path(r"C:\Users\alexk\PycharmProjects\ATR_test\inputs")   # folder with source images
DEFAULT_OUTPUT_FOLDER = Path(r"C:\Users\alexk\PycharmProjects\ATR_test\outputs")  # where to save results
MODEL_PATH = "yolov10x.pt"  # can change to heavier versions
CONF_THRESHOLD = 0.12
# -------------------------------

def draw_boxes(image_bgr, boxes_xyxy, confs):
    """Draw red boxes with labels."""
    for (x1, y1, x2, y2), conf in zip(boxes_xyxy, confs):
        x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
        cv2.rectangle(image_bgr, (x1, y1), (x2, y2), (0, 0, 255), 2)
        label = f"person {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(image_bgr, (x1, y1 - th - 6), (x1 + tw + 4, y1), (0, 0, 255), -1)
        cv2.putText(image_bgr, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return image_bgr


def process_image(model, img_path: Path, out_dir: Path, conf: float):
    """Run YOLO on one image and save the annotated version."""
    img = cv2.imread(str(img_path))
    if img is None:
        print(f"⚠️ Could not read: {img_path}")
        return

    results = model.predict(source=img, conf=conf, classes=[0], verbose=False)[0]  # class 0 = person
    boxes = results.boxes.xyxy.cpu().numpy() if results.boxes is not None else []
    confs = results.boxes.conf.cpu().numpy() if results.boxes is not None else []

    out_img = draw_boxes(img, boxes, confs)
    out_dir.mkdir(parents=True, exist_ok=True)

    out_name = f"{img_path.stem}_people{img_path.suffix}"
    out_path = out_dir / out_name
    cv2.imwrite(str(out_path), out_img)
    print(f"✅ Saved: {out_path}")


def collect_images(folder: Path):
    """Find all image files recursively."""
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    return [p for p in folder.rglob("*") if p.suffix.lower() in exts]


def main():
    # --- Ask whether to use default input folder ---
    use_default = input(f"Use default input folder? (Y/n) [Default: {DEFAULT_INPUT_FOLDER}] ").strip().lower()
    if use_default in ("", "y", "yes"):
        input_folder = DEFAULT_INPUT_FOLDER
    else:
        custom = input("Enter custom folder path: ").strip()
        input_folder = Path(custom) if custom else DEFAULT_INPUT_FOLDER

    input_folder.mkdir(parents=True, exist_ok=True)
    print(f"📂 Using input folder: {input_folder}")

    # --- Prepare output folder ---
    DEFAULT_OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    print(f"💾 Output folder: {DEFAULT_OUTPUT_FOLDER}")

    # --- Load YOLO model ---
    model = YOLO(MODEL_PATH)
    print("Model path:", MODEL_PATH)
    print("Model names:", getattr(model, "names", None))
    print("Model task:", getattr(model, "task", None))

    # --- Process all images ---
    image_files = collect_images(input_folder)
    if not image_files:
        print("⚠️ No images found in folder.")
        return

    for img_path in image_files:
        process_image(model, img_path, DEFAULT_OUTPUT_FOLDER, CONF_THRESHOLD)


if __name__ == "__main__":
    main()

