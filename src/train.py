"""Step 5: train a small detector.

Usage: uv run python src/train.py models/small-p2p4.yaml --data mixed --name mixed_p2p4 [--epochs 100]
"""
import argparse
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
PATIENCE = 40


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", help="model config, e.g. models/small-p2p4.yaml")
    ap.add_argument("--data", default="reviewed", help="dataset name under data/datasets/")
    ap.add_argument("--name", required=True, help="run name under runs/")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()

    device = "mps" if torch.backends.mps.is_available() else ("0" if torch.cuda.is_available() else "cpu")
    model = YOLO(args.model)
    model.train(
        data=str(ROOT / "data" / "datasets" / args.data / "data.yaml"),
        imgsz=640, epochs=args.epochs, batch=args.batch, patience=PATIENCE,
        device=device, workers=6, cache="ram", pretrained=False, seed=0,
        project=str(ROOT / "runs"), name=args.name, exist_ok=True,
        fliplr=0.5, flipud=0.5, degrees=180.0,
        mosaic=1.0, close_mosaic=15, scale=0.35,
        hsv_h=0.015, hsv_s=0.6, hsv_v=0.4,
        plots=True, verbose=False,
    )


if __name__ == "__main__":
    main()
