import os
from pathlib import Path
import cv2
from ultralytics import YOLO

# ---------- SETTINGS ----------
DEFAULT_INPUT_FOLDER = Path(r"C:\Users\alexk\PycharmProjects\ATR_test\inputs")   # folder with source images
DEFAULT_OUTPUT_FOLDER = Path(r"C:\Users\alexk\PycharmProjects\ATR_test\outputs")  # where to save results
MODEL_PATH = "yolov8n.pt"  # can change to yolov8s.pt for more accuracy
CONF_THRESHOLD = 0.25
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

    # --- Process all images ---
    image_files = collect_images(input_folder)
    if not image_files:
        print("⚠️ No images found in folder.")
        return

    for img_path in image_files:
        process_image(model, img_path, DEFAULT_OUTPUT_FOLDER, CONF_THRESHOLD)


if __name__ == "__main__":
    main()

#
# import argparse
# import os
# from pathlib import Path
# import cv2
# from ultralytics import YOLO
#
# # ---- Default project path ----
# DEFAULT_PROJECT_PATH = Path(r"C:\Users\alexk\PycharmProjects\ATR_test")
#
# # Ask user if they want to use it
# answer = input(f"Use default path? (Y/n) [Default: {DEFAULT_PROJECT_PATH}] ").strip().lower()
#
# if answer in ("", "y", "yes"):
#     project_path = DEFAULT_PROJECT_PATH
# else:
#     project_path = Path(input("Enter custom project path: ").strip() or DEFAULT_PROJECT_PATH)
#
# # Make sure the path exists
# project_path.mkdir(parents=True, exist_ok=True)
#
# print(f"📂 Using project path: {project_path}")
#
#
# def draw_boxes(image_bgr, boxes_xyxy, confs):
#     for (x1, y1, x2, y2), conf in zip(boxes_xyxy, confs):
#         x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
#         # Red rectangle (BGR)
#         cv2.rectangle(image_bgr, (x1, y1), (x2, y2), (0, 0, 255), 2)
#         label = f"person {conf:.2f}"
#         # Label background
#         (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
#         cv2.rectangle(image_bgr, (x1, y1 - th - 6), (x1 + tw + 4, y1), (0, 0, 255), -1)
#         cv2.putText(image_bgr, label, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
#     return image_bgr
#
# def process_image(model, img_path: Path, out_dir: Path, conf: float):
#     img = cv2.imread(str(img_path))
#     if img is None:
#         print(f"⚠️ Could not read image: {img_path}")
#         return
#     # Run YOLO; classes=[0] = "person" in COCO
#     res = model.predict(source=img, conf=conf, classes=[0], verbose=False)[0]
#     if res.boxes is None or len(res.boxes) == 0:
#         print(f"🟡 No people detected: {img_path.name}")
#         out_img = img
#     else:
#         boxes = res.boxes.xyxy.cpu().numpy()
#         confs = res.boxes.conf.cpu().numpy()
#         out_img = draw_boxes(img, boxes, confs)
#
#     out_dir.mkdir(parents=True, exist_ok=True)
#     out_name = f"{img_path.stem}_people{img_path.suffix}"
#     out_path = out_dir / out_name
#
#     # out_dir = project_path / "outputs"
#     # out_dir.mkdir(parents=True, exist_ok=True)
#     # out_path = out_dir / (Path(args.img).stem + "_people" + Path(args.img).suffix)
#
#     cv2.imwrite(str(out_path), out_img)
#     print(f"✅ Saved: {out_path}")
#
# def collect_images(path: Path):
#     if path.is_file():
#         return [path]
#     exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
#     return [p for p in path.rglob("*") if p.suffix.lower() in exts]
#
# def main():
#     parser = argparse.ArgumentParser(description="Detect humans in images and draw red boxes.")
#     parser.add_argument("--img", type=str, help="Path to a single image.")
#     parser.add_argument("--dir", type=str, help="Process all images in this folder (recursively).")
#     parser.add_argument("--out", type=str, default="outputs", help="Output directory (default: outputs)")
#     parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold (default: 0.25)")
#     parser.add_argument("--model", type=str, default="yolov8n.pt", help="YOLOv8 model (default: yolov8n.pt)")
#     args = parser.parse_args()
#
#     if not args.img and not args.dir:
#         parser.error("Please provide --img path/to/image.jpg or --dir path/to/folder")
#
#     model = YOLO(args.model)  # downloads on first use
#
#     out_dir = Path(args.out)
#
#     paths = []
#     if args.img:
#         paths.append(Path(args.img))
#     if args.dir:
#         paths.extend(collect_images(Path(args.dir)))
#
#     if not paths:
#         print("No images found.")
#         return
#
#     for p in paths:
#         process_image(model, p, out_dir, args.conf)
#
# if __name__ == "__main__":
#     main()
