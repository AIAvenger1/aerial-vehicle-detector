"""Draw boxes from a labels JSON onto frames, for looking at them.

Usage: uv run python src/draw.py <labels.json> <out_dir> [--conf 0.25] [--max-side 2000]
"""
import argparse
import json
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
COLORS = {"car": (0, 255, 0), "truck": (0, 165, 255), "bus": (255, 0, 255), "motorcycle": (255, 255, 0),
          "vehicle": (0, 255, 0)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("labels")
    ap.add_argument("out_dir")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--max-side", type=int, default=2000)
    args = ap.parse_args()

    data = json.loads(Path(args.labels).read_text())
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, dets in data["frames"].items():
        img = cv2.imread(str(ROOT / "data" / "frames" / data["clip"] / name))
        t = max(2, round(max(img.shape[:2]) / 1000))
        for d in dets:
            if d.get("score", 1.0) < args.conf:
                continue
            x1, y1, x2, y2 = (int(round(v)) for v in d["box"])
            color = COLORS.get(d.get("cls", d.get("coco", "vehicle")), (0, 255, 0))
            cv2.rectangle(img, (x1, y1), (x2, y2), color, t)
            if "score" in d:
                cv2.putText(img, f"{d['score']:.2f}", (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.4 * t, color, max(1, t // 2))
        scale = args.max_side / max(img.shape[:2])
        if scale < 1:
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out_dir / name), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"drew {len(data['frames'])} frames -> {out_dir}")


if __name__ == "__main__":
    main()
