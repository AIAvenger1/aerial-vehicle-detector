"""Step 4: turn the label files into a YOLO training set.

Usage: uv run python src/build_dataset.py --name mixed --frames all       (reviewed frames + half of the unchecked ones)
       uv run python src/build_dataset.py --name reviewed --frames reviewed (human-checked frames only)
"""
import argparse
import json
import shutil
import zlib
from pathlib import Path

import cv2
import yaml

import labels_io
from distance import band_of, distance_m
from splits import VAL_FRACTION, split_frames

ROOT = Path(__file__).resolve().parent.parent
WORK_LONG = 1920
TILE = 640
OVERLAP = 0.2
MIN_VISIBLE = 0.3
MIN_SIDE = 2.0
EMPTY_KEEP = 4
GREY = (114, 114, 114)


def origins(size: int) -> list[int]:
    if size <= TILE:
        return [0]
    stride = int(TILE * (1 - OVERLAP))
    xs = list(range(0, size - TILE, stride))
    xs.append(size - TILE)
    return xs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="mixed")
    ap.add_argument("--frames", choices=["reviewed", "all"], default="all")
    args = ap.parse_args()

    clips = yaml.safe_load((ROOT / "clips.yaml").read_text())["clips"]
    out = ROOT / "data" / "datasets" / args.name
    if out.exists():
        shutil.rmtree(out)
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True)
        (out / "labels" / split).mkdir(parents=True)

    stats = {}
    for clip, info in clips.items():
        if info["role"] != "train":
            continue
        labels = labels_io.load(ROOT / "data" / "labels" / f"{clip}.json")
        meta = json.loads((ROOT / "data" / "frames" / clip / "meta.json").read_text())
        w0, h0 = labels["width"], labels["height"]
        scale = WORK_LONG / max(w0, h0)
        w, h = round(w0 * scale), round(h0 * scale)
        roles = split_frames(labels, meta, include_unreviewed=args.frames == "all")

        for name, frame in sorted(labels["frames"].items()):
            split = roles[name]
            if split == "skip":
                continue
            st = stats.setdefault((clip, split), {"frames": 0, "reviewed": 0, "tiles": 0, "empty_tiles": 0, "boxes": 0,
                                                  "0-200m": 0, "200-400m": 0, ">400m": 0})
            st["frames"] += 1
            st["reviewed"] += bool(frame["reviewed"])

            img = cv2.imread(str(ROOT / "data" / "frames" / clip / name))
            if scale != 1:
                img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
            ignore = [[v * scale for v in b["box"]] for b in frame["boxes"] if b["state"] == "ignore"]
            for x1, y1, x2, y2 in ignore:
                cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), GREY, -1)

            boxes = []
            for b in frame["boxes"]:
                if b["state"] != "ok":
                    continue
                x1, y1, x2, y2 = (v * scale for v in b["box"])
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                if any(i[0] <= cx <= i[2] and i[1] <= cy <= i[3] for i in ignore):
                    continue
                if min(x2 - x1, y2 - y1) < MIN_SIDE:
                    continue
                boxes.append((x1, y1, x2, y2))
                st[band_of(distance_m(b["box"], w0, h0)) or ">400m"] += 1
            st["boxes"] += len(boxes)

            for ty in origins(h):
                for tx in origins(w):
                    lines = []
                    for x1, y1, x2, y2 in boxes:
                        cx1, cy1, cx2, cy2 = max(x1, tx), max(y1, ty), min(x2, tx + TILE), min(y2, ty + TILE)
                        if cx2 <= cx1 or cy2 <= cy1:
                            continue
                        visible = (cx2 - cx1) * (cy2 - cy1) / ((x2 - x1) * (y2 - y1))
                        if visible < MIN_VISIBLE or min(cx2 - cx1, cy2 - cy1) < MIN_SIDE:
                            continue
                        lines.append(f"0 {((cx1 + cx2) / 2 - tx) / TILE:.6f} {((cy1 + cy2) / 2 - ty) / TILE:.6f} "
                                     f"{(cx2 - cx1) / TILE:.6f} {(cy2 - cy1) / TILE:.6f}")
                    stem = f"{name[:-4]}_x{tx:04d}_y{ty:04d}"
                    if not lines:
                        if zlib.crc32(stem.encode()) % EMPTY_KEEP:
                            continue
                        st["empty_tiles"] += 1
                    st["tiles"] += 1
                    cv2.imwrite(str(out / "images" / split / f"{stem}.jpg"), img[ty:ty + TILE, tx:tx + TILE],
                                [cv2.IMWRITE_JPEG_QUALITY, 92])
                    (out / "labels" / split / f"{stem}.txt").write_text("\n".join(lines))

    (out / "data.yaml").write_text(yaml.safe_dump({
        "path": str(out), "train": "images/train", "val": "images/val", "names": {0: "vehicle"}}))
    summary = {f"{c}/{s}": v for (c, s), v in sorted(stats.items())}
    (out / "stats.json").write_text(json.dumps(
        {"frames": args.frames, "work_long": WORK_LONG, "tile": TILE, "val_fraction": VAL_FRACTION, "clips": summary}, indent=1))
    print(f"dataset '{args.name}' ({args.frames} frames) -> {out.relative_to(ROOT)}")
    print(f"{'clip/split':16s} {'frames':>6s} {'checked':>8s} {'tiles':>6s} {'empty':>6s} {'boxes':>6s} {'0-200m':>7s} {'200-400m':>9s} {'>400m':>6s}")
    for key, v in summary.items():
        print(f"{key:16s} {v['frames']:6d} {v['reviewed']:8d} {v['tiles']:6d} {v['empty_tiles']:6d} {v['boxes']:6d} {v['0-200m']:7d} {v['200-400m']:9d} {v['>400m']:6d}")
    for split in ("train", "val"):
        tot = [v for k, v in summary.items() if k.endswith(split)]
        print(f"{'TOTAL ' + split:16s} {sum(v['frames'] for v in tot):6d} {sum(v['reviewed'] for v in tot):8d} {sum(v['tiles'] for v in tot):6d} "
              f"{'':6s} {sum(v['boxes'] for v in tot):6d} {sum(v['0-200m'] for v in tot):7d} {sum(v['200-400m'] for v in tot):9d} {sum(v['>400m'] for v in tot):6d}")


if __name__ == "__main__":
    main()
