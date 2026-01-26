# import argparse
# from pathlib import Path
# import cv2
# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# from ultralytics import YOLO
#
# import torch
# device = 0 if torch.cuda.is_available() else "cpu"
#
#
# DEFAULT_INPUT_DIR = Path(r"C:\Users\alexk\PycharmProjects\ATR_test\input_dir")  # folder with source images
# DEFAULT_OUTPUT_DIR = Path(r"C:\Users\alexk\PycharmProjects\ATR_test\output_dir")
#
# # ---------- USER SETTINGS ----------
# PRED_CONF_MAX = 0.40  # your "predicted threshold max" (0.0..0.4)
# # ----------------------------------
#
# IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
#
#
# def collect_images(folder: Path):
#     return [p for p in folder.rglob("*") if p.suffix.lower() in IMG_EXTS]
#
#
# def conf_to_success_pct(conf: float, conf_max: float = PRED_CONF_MAX) -> float:
#     # Convert YOLO confidence into your "predicted success rate" %
#     # Example: conf=0.15, conf_max=0.40 -> 37.5%
#     if conf_max <= 0:
#         return 0.0
#     pct = (conf / conf_max) * 100.0
#     return float(max(0.0, min(100.0, pct)))
#
#
# def draw_boxes(img_bgr, boxes_xyxy, confs):
#     for (x1, y1, x2, y2), conf in zip(boxes_xyxy, confs):
#         x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
#         cv2.rectangle(img_bgr, (x1, y1), (x2, y2), (0, 0, 255), 2)
#         label = f"person {conf:.2f}"
#         (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
#         cv2.rectangle(img_bgr, (x1, y1 - th - 6), (x1 + tw + 4, y1), (0, 0, 255), -1)
#         cv2.putText(img_bgr, label, (x1 + 2, y1 - 4),
#                     cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
#     return img_bgr
#
#
# def process_image(model, img_path: Path, output_dir: Path, conf: float, device=None):
#     """Run YOLO on one image and save the annotated version (GPU-safe, same accuracy)."""
#     img = cv2.imread(str(img_path))
#     if img is None:
#         print(f"⚠️ Could not read: {img_path}")
#         return None
#
#     # IMPORTANT: keep classes=[0] for COCO person and keep the same conf you used before
#     results = model.predict(
#         source=img,
#         conf=conf,
#         classes=[0],
#         verbose=False,
#         device=device  # device=0 for GPU, "cpu" for CPU, or None for auto
#     )[0]
#
#     if results.boxes is not None and len(results.boxes) > 0:
#         boxes = results.boxes.xyxy.cpu().numpy()
#         confs = results.boxes.conf.cpu().numpy()
#     else:
#         boxes, confs = [], []
#
#     out_img = draw_boxes(img, boxes, confs)
#     output_dir.mkdir(parents=True, exist_ok=True)
#
#     out_name = f"{img_path.stem}_people{img_path.suffix}"
#     out_path = output_dir / out_name
#
#     ok = cv2.imwrite(str(out_path), out_img)
#     if not ok:
#         print(f"❌ Failed saving: {out_path}")
#         return None
#
#     print(f"✅ Saved: {out_path}")
#     # compute predicted success percentages
#     percentages = [(c / PRED_CONF_MAX) * 100 for c in confs] if len(confs) else []
#     avg_percentage = sum(percentages) / len(percentages) if percentages else 0.0
#
#     return {
#         "amount_spotted": len(confs),
#         "percentages": percentages,
#         "avg_percentage": round(avg_percentage, 2),
#         "out_path": out_path
#     }
#
#
# def make_aggregate_graph(df: pd.DataFrame, expected_people: int, out_graph_path: Path):
#     """
#     Graph:
#       "At least 1 person spotted" -> % of images
#       "At least 2 people spotted" -> % of images
#       ...
#       up to expected_people
#     """
#     total = len(df)
#     if total == 0:
#         return
#
#     counts = df["amount_spotted"].to_numpy()
#     ks = list(range(1, expected_people + 1))
#     perc = []
#     for k in ks:
#         perc.append(100.0 * float(np.mean(counts >= k)))
#
#     # Plot
#     plt.figure()
#     plt.bar([str(k) for k in ks], perc)
#     plt.xlabel("At least K people spotted")
#     plt.ylabel("Percent of images (%)")
#     plt.title("Detection coverage across images")
#     plt.ylim(0, 100)
#
#     out_graph_path.parent.mkdir(parents=True, exist_ok=True)
#     plt.savefig(str(out_graph_path), dpi=200, bbox_inches="tight")
#     plt.close()
#
#
# def main():
#
#     ap = argparse.ArgumentParser()
#     ap.add_argument(
#         "--in",
#         dest="input_dir",
#         default=None,
#         help="Input folder (if not provided, will ask interactively)"
#     )
#
#     ap.add_argument(
#         "--out",
#         dest="output_dir",
#         default=str(DEFAULT_OUTPUT_DIR),
#         help=f"Output folder (default: {DEFAULT_OUTPUT_DIR})"
#     )
#     ap.add_argument("--model", default="yolov8x.pt", help="Model path or name (e.g., models/yolov8x.pt)")
#     ap.add_argument("--conf", type=float, default=0.12, help="YOLO confidence threshold")
#     ap.add_argument("--expected", type=int, default=4, help="Expected people per image (for graph)")
#     ap.add_argument("--device", default="auto", help="auto | cpu | 0 | 1 ...")
#     args = ap.parse_args()
#
#     if args.input_dir is None:
#         ans = input(
#             f"Use default input folder?\n"
#             f"[ {DEFAULT_INPUT_DIR} ]\n"
#             f"(Y/n): "
#         ).strip().lower()
#
#         if ans in ("", "y", "yes"):
#             input_dir = DEFAULT_INPUT_DIR
#         else:
#             custom = input("Enter custom input folder path: ").strip()
#             input_dir = Path(custom) if custom else DEFAULT_INPUT_DIR
#     else:
#         input_dir = Path(args.input_dir)
#
#     # output can have a default and still be overridden by CLI
#     output_dir = Path(args.output_dir) if args.output_dir else DEFAULT_OUTPUT_DIR
#
#     print(f"\n📂 Input folder:  {input_dir}")
#     print(f"💾 Output folder: {output_dir}")
#
#
#     out_img_dir = output_dir / "annotated"
#     out_csv_path = output_dir / "report.csv"
#     out_graph_path = output_dir / "summary_graph.png"
#
#     if args.device == "auto":
#         device = 0  # Ultralytics uses GPU 0 if available; otherwise falls back to CPU
#     elif args.device.lower() == "cpu":
#         device = "cpu"
#     else:
#         # allow "0", "1", etc.
#         device = int(args.device)
#
#     model = YOLO(args.model)
#
#     images = collect_images(input_dir)
#     if not images:
#         print(f"⚠️ No images found in: {input_dir}")
#         return
#
#     rows = []
#     for idx, img_path in enumerate(images, start=1):
#         img_path = Path(img_path)
#
#         res = process_image(model, img_path, out_img_dir, conf=args.conf, device=device)
#         if res is None:
#             print(f"⚠️ Skipped (unreadable): {img_path}")
#             continue
#
#         # add metadata that is always correct
#         res["image_id"] = idx
#         res["image_name"] = img_path.name
#         res["image_path"] = str(img_path.resolve())
#
#         rows.append(res)
#
#         print(f"✅ {img_path.name}: spotted={res['amount_spotted']} avg%={res['avg_percentage']}")
#
#     df = pd.DataFrame(rows, columns=[
#         "image_id", "image_name", "amount_spotted", "percentages", "avg_percentage",
#         "image_path"
#     ])
#
#     output_dir.mkdir(parents=True, exist_ok=True)
#     df.to_csv(out_csv_path, index=False, encoding="utf-8")
#     print(f"\n📄 CSV saved: {out_csv_path}")
#
#     make_aggregate_graph(df, expected_people=args.expected, out_graph_path=out_graph_path)
#     print(f"📊 Graph saved: {out_graph_path}")
#     print(f"🖼️ Annotated images: {out_img_dir}")
#
#
# if __name__ == "__main__":
#     main()
