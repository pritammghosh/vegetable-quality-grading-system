from __future__ import annotations

import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run YOLOv8 inference on images.")
    parser.add_argument(
        "--weights",
        default="models/yolo_best.pt",
        help="Path to trained weights (default: models/yolo_best.pt).",
    )
    parser.add_argument(
        "--source",
        required=True,
        help="Image file or folder of images.",
    )
    parser.add_argument(
        "--out",
        default="runs/predict_out",
        help="Output folder for annotated images (default: runs/predict_out).",
    )
    parser.add_argument("--conf", type=float, default=0.25)
    return parser.parse_args()


def iter_images(source: Path) -> list[Path]:
    if source.is_file():
        return [source]
    if not source.is_dir():
        raise SystemExit(f"Source not found: {source}")
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return sorted([p for p in source.rglob("*") if p.suffix.lower() in exts])


def main() -> None:
    args = parse_args()
    weights = Path(args.weights)
    if not weights.exists():
        raise SystemExit(f"Weights not found: {weights}")

    src = Path(args.source)
    images = iter_images(src)
    if not images:
        raise SystemExit(f"No images found in: {src}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(weights))
    results = model.predict([str(p) for p in images], conf=args.conf, verbose=False)

    for path, res in zip(images, results, strict=True):
        img = cv2.imread(str(path))
        if img is None:
            continue
        annotated = res.plot()  # numpy array (BGR)
        out_path = out_dir / path.name
        cv2.imwrite(str(out_path), annotated)

    print(f"Wrote annotated images to: {out_dir}")


if __name__ == "__main__":
    main()

