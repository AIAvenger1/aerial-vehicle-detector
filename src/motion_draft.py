"""Step 3a for clip A only: use motion to decide which weak teacher boxes are real.

Usage: uv run python src/motion_draft.py            (rebuilds data/labels/train_A.json, old file backed up)
"""
import json
import time
from pathlib import Path

import cv2
import numpy as np

import labels_io
from prepare_review import VEHICLE_CLASSES, T_OK

ROOT = Path(__file__).resolve().parent.parent
CLIP = "train_A"
OFFSETS = [-40, -32, -24, -16, -8, 8, 16, 24, 32, 40]
DIFF = 24
BLOB_MIN, BLOB_MAX = 30, 1800
SIDE_MAX = 90
MIN_SCORE = 0.05
IGNORE_STRIP = [800.0, 0.0, 1030.0, 1080.0]


def align(src_small, dst_small, src_full):
    """Warp src onto dst (rigid motion, estimated at half resolution)."""
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        _, warp = cv2.findTransformECC(dst_small, src_small, warp, cv2.MOTION_EUCLIDEAN,
                                       (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5), None, 5)
    except cv2.error:
        pass
    warp[:, 2] *= 2
    h, w = src_full.shape[:2]
    return cv2.warpAffine(src_full, warp, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


def motion_blobs(video: list, small: list, t: int):
    stack = [align(small[t + o], small[t], video[t + o]) for o in OFFSETS if 0 <= t + o < len(video)]
    background = np.median(np.stack(stack), axis=0).astype(np.uint8)
    hsv = cv2.cvtColor(background, cv2.COLOR_BGR2HSV)
    road = ((hsv[..., 1] < 45) & (hsv[..., 2] > 60)).astype(np.uint8)
    road = cv2.morphologyEx(road, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    road = cv2.dilate(road, np.ones((9, 9), np.uint8))
    diff = cv2.absdiff(video[t], background).max(axis=2)
    mask = ((diff > DIFF) & (road > 0)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    blobs = []
    for x, y, w, h, area in stats[1:n]:
        compact = min(w, h) >= 5 and area >= 0.45 * w * h and max(w, h) <= 3.5 * min(w, h)
        if BLOB_MIN <= area <= BLOB_MAX and max(w, h) <= SIDE_MAX and compact:
            blobs.append([float(x), float(y), float(x + w), float(y + h)])
    return blobs, road


def overlap(a, b) -> float:
    """Share of the smaller box covered by the intersection."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / max(1e-9, min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])))


def main() -> None:
    raw = labels_io.load(ROOT / "data" / "labels_raw" / f"{CLIP}.json")
    meta = json.loads((ROOT / "data" / "frames" / CLIP / "meta.json").read_text())
    cap = cv2.VideoCapture(str(ROOT / "data" / "raw" / CLIP / "video.mp4"))
    video = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        video.append(frame)
    cap.release()
    small = [cv2.cvtColor(cv2.resize(f, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY) for f in video]

    out = ROOT / "data" / "labels" / f"{CLIP}.json"
    if out.exists():
        backup = out.parent / "backup" / f"{CLIP}-{time.strftime('%Y%m%d-%H%M%S')}.json"
        backup.parent.mkdir(parents=True, exist_ok=True)
        backup.write_bytes(out.read_bytes())

    frames, next_id = {}, 1
    count = dict.fromkeys(["confident and moving", "weak but moving", "confident, on road, still", "off road", "ignore"], 0)
    for name in sorted(raw["frames"]):
        t = int(name.rsplit("_f", 1)[1].split(".")[0])
        blobs, road = motion_blobs(video, small, t)
        explained = [False] * len(blobs)
        boxes = []
        dets = [d for d in raw["frames"][name] if d["cls"] in VEHICLE_CLASSES and d["score"] >= MIN_SCORE
                and max(d["box"][2] - d["box"][0], d["box"][3] - d["box"][1]) <= SIDE_MAX]
        for d in sorted(dets, key=lambda d: -d["score"]):
            hits = [i for i, b in enumerate(blobs) if overlap(d["box"], b) >= 0.3]
            if any(overlap(d["box"], k["box"]) >= 0.5 for k in boxes if k["state"] == "ok"):
                continue
            if hits:
                for i in hits:
                    explained[i] = True
                kind = "confident and moving" if d["score"] >= T_OK else "weak but moving"
                boxes.append({"id": 0, "box": d["box"], "state": "ok", "src": "teacher", "score": d["score"], "cls": d["cls"],
                              **({"promoted": True, "why": "moving"} if d["score"] < T_OK else {})})
                count[kind] += 1
            elif d["score"] >= T_OK:
                cx, cy = int((d["box"][0] + d["box"][2]) / 2), int((d["box"][1] + d["box"][3]) / 2)
                on_road = bool(road[min(cy, road.shape[0] - 1), min(cx, road.shape[1] - 1)])
                boxes.append({"id": 0, "box": d["box"], "state": "ok" if on_road else "maybe", "src": "teacher",
                              "score": d["score"], "cls": d["cls"], **({} if on_road else {"flag": "off road"})})
                count["confident, on road, still" if on_road else "off road"] += 1
        boxes.append({"id": 0, "box": IGNORE_STRIP, "state": "ignore", "src": "rule", "why": "vertical motorway"})
        for b, done in zip(blobs, explained):
            in_strip = IGNORE_STRIP[0] <= (b[0] + b[2]) / 2 <= IGNORE_STRIP[2]
            if not done and not in_strip:
                boxes.append({"id": 0, "box": [max(0.0, b[0] - 3), max(0.0, b[1] - 3), b[2] + 3, b[3] + 3], "state": "ignore", "src": "motion"})
                count["ignore"] += 1
        for b in boxes:
            b["id"] = next_id
            next_id += 1
        frames[name] = {"reviewed": False, "boxes": boxes}

    labels_io.save(out, {"clip": CLIP, "width": meta["width"], "height": meta["height"], "fps": meta["fps"],
                         "teacher": raw["teacher"] + " + motion vote", "vehicle_classes": sorted(VEHICLE_CLASSES),
                         "t_ok": T_OK, "t_maybe": MIN_SCORE, "frames": frames})
    n = len(frames)
    print(f"{CLIP}: {n} frames | per frame: " + ", ".join(f"{k} {v / n:.1f}" for k, v in count.items()))


if __name__ == "__main__":
    main()
