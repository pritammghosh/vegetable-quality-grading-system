from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLOv8 on a YOLO-format dataset.")
    parser.add_argument(
        "--data",
        default="data.yaml",
        help="Path to YOLO dataset yaml (default: data.yaml).",
    )
    parser.add_argument(
        "--model",
        default="yolov8n.pt",
        help="Base model checkpoint (default: yolov8n.pt).",
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument(
        "--project",
        default="runs",
        help="Output folder (default: runs).",
    )
    parser.add_argument(
        "--name",
        default="yolo_train",
        help="Run name under project/ (default: yolo_train).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_path = Path(args.data)
    if not data_path.exists():
        raise SystemExit(f"Dataset yaml not found: {data_path}")

    model = YOLO(args.model)
    model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=args.project,
        name=args.name,
    )


if __name__ == "__main__":
    main()

