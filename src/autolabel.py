"""Step 2: first-draft labels from a big pretrained model (the "teacher").

Usage: uv run python src/autolabel.py <clip> [--passes full,1280,640] [--limit N]
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from torchvision.ops import nms

import labels_io
from ultralytics import YOLO, YOLOE

ROOT = Path(__file__).resolve().parent.parent
COCO_VEHICLES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
OPEN_VOCAB_PROMPTS = ["car", "truck", "bus", "van", "motorcycle"]
IMGSZ = 1280
MIN_CONF = 0.05
EDGE = 4


def tile_origins(size: int, tile: int, overlap: float) -> list[int]:
    if size <= tile:
        return [0]
    stride = int(tile * (1 - overlap))
    xs = list(range(0, size - tile, stride))
    xs.append(size - tile)
    return xs


def load_teacher(weights: str):
    """Returns (model, {class id: name}). 'yoloe*' weights are prompted with text."""
    if Path(weights).name.startswith("yoloe"):
        model = YOLOE(weights)
        model.set_classes(OPEN_VOCAB_PROMPTS, model.get_text_pe(OPEN_VOCAB_PROMPTS))
        return model, dict(enumerate(OPEN_VOCAB_PROMPTS))
    return YOLO(weights), COCO_VEHICLES


def run_pass(model, names, frame, tile, overlap, device):
    """Returns Nx6 array: x1,y1,x2,y2,score,coco_class in full-frame pixels."""
    h, w = frame.shape[:2]
    if tile == "full":
        crops, origins = [frame], [(0, 0, w, h)]
    else:
        crops, origins = [], []
        for y in tile_origins(h, tile, overlap):
            for x in tile_origins(w, tile, overlap):
                crops.append(frame[y:y + tile, x:x + tile])
                origins.append((x, y, min(tile, w), min(tile, h)))

    out = []
    for i in range(0, len(crops), 8):
        results = model.predict(crops[i:i + 8], imgsz=IMGSZ, conf=MIN_CONF, iou=0.6,
                                classes=list(names), device=device, verbose=False)
        for r, (ox, oy, tw, th) in zip(results, origins[i:i + 8]):
            b = r.boxes
            if len(b) == 0:
                continue
            xyxy = b.xyxy.cpu().numpy()
            keep = np.ones(len(xyxy), bool)
            if tile != "full":
                keep &= ~((xyxy[:, 0] < EDGE) & (ox > 0))
                keep &= ~((xyxy[:, 1] < EDGE) & (oy > 0))
                keep &= ~((xyxy[:, 2] > tw - EDGE) & (ox + tw < w))
                keep &= ~((xyxy[:, 3] > th - EDGE) & (oy + th < h))
            xyxy = xyxy[keep] + np.array([ox, oy, ox, oy], dtype=np.float32)
            out.append(np.column_stack([xyxy, b.conf.cpu().numpy()[keep], b.cls.cpu().numpy()[keep]]))
    return np.concatenate(out) if out else np.zeros((0, 6), np.float32)


def run_rotated(model, names, frame, passes, overlap, device) -> np.ndarray:
    """Same passes on the frame turned by 90 degrees, boxes mapped back.

    The teacher learned cars mostly from side-on photos. Seen from above, a car
    lying left-right resembles those; a car pointing up-down does not, and is
    missed. From above there is no "up", so turning the frame is a free second look.
    """
    h = frame.shape[0]
    rotated = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    dets = np.concatenate([run_pass(model, names, rotated, p, overlap, device) for p in passes])
    back = dets.copy()
    back[:, 0], back[:, 2] = dets[:, 1], dets[:, 3]
    back[:, 1], back[:, 3] = h - dets[:, 2], h - dets[:, 0]
    return back


def merge(dets: np.ndarray, iou: float = 0.5) -> np.ndarray:
    """Class-agnostic NMS: the same car called 'car' in one tile and 'truck' in another is one car."""
    if len(dets) == 0:
        return dets
    keep = nms(torch.from_numpy(dets[:, :4]).float(), torch.from_numpy(dets[:, 4]).float(), iou)
    return dets[keep.numpy()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--passes", default="", help="comma list: 'full' or a tile size in px (default: clips.yaml)")
    ap.add_argument("--overlap", type=float, default=0.25)
    ap.add_argument("--weights", default="yoloe-11l-seg.pt")
    ap.add_argument("--limit", type=int, default=0, help="only the first N frames (for quick tests)")
    ap.add_argument("--every", type=int, default=1, help="only every Nth extracted frame (for quick tests)")
    ap.add_argument("--rot90", action="store_true", help="also run on the frame rotated by 90 degrees (default: clips.yaml)")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    device = "mps" if torch.backends.mps.is_available() else ("0" if torch.cuda.is_available() else "cpu")
    model, names = load_teacher(args.weights)
    clip_cfg = yaml.safe_load((ROOT / "clips.yaml").read_text())["clips"][args.clip]
    if not args.passes:
        args.passes = clip_cfg["passes"]
    rot90 = args.rot90 or bool(clip_cfg.get("rot90"))
    passes = [p if p == "full" else int(p) for p in args.passes.split(",")]

    frames = sorted((ROOT / "data" / "frames" / args.clip).glob("*.jpg"))[::args.every]
    if args.limit:
        frames = frames[:args.limit]

    result = {"clip": args.clip, "teacher": args.weights, "passes": args.passes,
              "rot90": rot90, "imgsz": IMGSZ, "min_conf": MIN_CONF, "frames": {}}
    for n, path in enumerate(frames, 1):
        frame = cv2.imread(str(path))
        upright = np.concatenate([run_pass(model, names, frame, p, args.overlap, device) for p in passes])
        parts = [np.column_stack([upright, np.zeros(len(upright))])]
        if rot90:
            turned = run_rotated(model, names, frame, passes, args.overlap, device)
            parts.append(np.column_stack([turned, np.ones(len(turned))]))
        dets = merge(np.concatenate(parts))
        result["frames"][path.name] = [
            {"box": [round(float(v), 1) for v in d[:4]], "score": round(float(d[4]), 3), "cls": names[int(d[5])],
             **({"rot": True} if d[6] else {})} for d in dets
        ]
        if n % 10 == 0 or n == len(frames):
            print(f"{args.clip}: {n}/{len(frames)} frames", flush=True)

    out = Path(args.out) if args.out else ROOT / "data" / "labels_raw" / f"{args.clip}.json"
    labels_io.save(out, result)
    total = sum(len(v) for v in result["frames"].values())
    print(f"wrote {out} : {total} raw boxes on {len(frames)} frames")


if __name__ == "__main__":
    main()
