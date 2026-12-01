"""Step 3a, second half (densely sampled clips): use time to firm up the draft.

Usage: uv run python src/link_draft.py eval eval_far train_D
"""
import sys
import time
from pathlib import Path

import numpy as np

import labels_io

ROOT = Path(__file__).resolve().parent.parent
MIN_LEN = 5
MIN_BEST = 0.25
MAX_GAP = 2
SIZE_RANGE = (0.25, 6.0)
CONFIDENT = 0.5


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def centre(b):
    return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])


def long_side(b) -> float:
    return max(b[2] - b[0], b[3] - b[1])


def link(frames: list[list[dict]]) -> list[list[tuple[int, dict]]]:
    """Greedy tracker with a constant-velocity guess. Returns tracks as lists of (frame index, box)."""
    tracks = []
    for i, dets in enumerate(frames):
        cands = []
        for tr in tracks:
            gap = i - tr["i"]
            if gap > MAX_GAP + 1:
                continue
            shift = tr["v"] * gap
            pred = [tr["box"][0] + shift[0], tr["box"][1] + shift[1], tr["box"][2] + shift[0], tr["box"][3] + shift[1]]
            for d in dets:
                la, ld = long_side(pred), long_side(d["box"])
                if not 0.5 <= la / max(ld, 1e-9) <= 2.0:
                    continue
                u = iou(pred, d["box"])
                dist = float(np.linalg.norm(centre(pred) - centre(d["box"])))
                gate = (1.0 if tr["moving"] else 1.5) * max(la, ld) * (1 + 0.5 * (gap - 1))
                if u > 0 or dist <= gate:
                    cands.append((u if u > 0 else -dist / gate, tr, d))
        used_t, used_d = set(), set()
        for _, tr, d in sorted(cands, key=lambda c: -c[0]):
            if id(tr) in used_t or id(d) in used_d:
                continue
            used_t.add(id(tr)); used_d.add(id(d))
            v = (centre(d["box"]) - centre(tr["box"])) / (i - tr["i"])
            tr["v"] = v if not tr["moving"] else 0.5 * tr["v"] + 0.5 * v
            tr["moving"], tr["box"], tr["i"] = True, d["box"], i
            tr["items"].append((i, d))
        for d in dets:
            if id(d) not in used_d:
                tracks.append({"box": d["box"], "i": i, "v": np.zeros(2), "moving": False, "items": [(i, d)]})
    return [t["items"] for t in tracks]


def process(clip: str) -> None:
    path = ROOT / "data" / "labels" / f"{clip}.json"
    backup = path.parent / "backup" / f"{clip}-{time.strftime('%Y%m%d-%H%M%S')}.json"
    backup.parent.mkdir(parents=True, exist_ok=True)
    backup.write_bytes(path.read_bytes())

    data = labels_io.load(path)
    names = sorted(data["frames"])
    for name in names:
        fr = data["frames"][name]
        if not fr["reviewed"]:
            fr["boxes"] = [b for b in fr["boxes"] if not b.get("interp")]
            for b in fr["boxes"]:
                if b.pop("promoted", None):
                    b["state"] = "maybe"
    next_id = 1 + max((b["id"] for n in names for b in data["frames"][n]["boxes"]), default=0)

    frames = [[b for b in data["frames"][n]["boxes"]
               if b["src"] == "teacher" and b["state"] in ("ok", "maybe") and not b.get("interp")] for n in names]
    tracks = link(frames)

    area = lambda b: (b["box"][2] - b["box"][0]) * (b["box"][3] - b["box"][1])
    conf_areas = [[area(b) for b in fr if b["score"] >= CONFIDENT] for fr in frames]
    everything = sorted(a for fr in conf_areas for a in fr) or [1.0]
    typical = []
    for i in range(len(names)):
        near = sorted(a for fr in conf_areas[max(0, i - 8): i + 9] for a in fr)
        typical.append(near[len(near) // 2] if len(near) >= 5 else everything[len(everything) // 2])
    plausible = lambda i, b: SIZE_RANGE[0] * typical[i] <= area(b) <= SIZE_RANGE[1] * typical[i]
    strong = promoted = filled = 0
    for tid, items in enumerate(tracks, 1):
        for _, b in items:
            b["track"] = tid
        if len(items) < MIN_LEN or max(b["score"] for _, b in items) < MIN_BEST:
            continue
        if sum(plausible(i, b) for i, b in items) < 0.8 * len(items):
            continue
        strong += 1
        for i, b in items:
            if not data["frames"][names[i]]["reviewed"] and b["state"] == "maybe" and "flag" not in b:
                b["state"], b["promoted"] = "ok", True
                promoted += 1
        for (i0, b0), (i1, b1) in zip(items, items[1:]):
            for k in range(i0 + 1, i1):
                fr = data["frames"][names[k]]
                if fr["reviewed"]:
                    continue
                a = (k - i0) / (i1 - i0)
                box = [round(b0["box"][j] * (1 - a) + b1["box"][j] * a, 1) for j in range(4)]
                fr["boxes"].append({"id": next_id, "box": box, "state": "ok", "src": "teacher",
                                    "score": min(b0["score"], b1["score"]), "cls": b0["cls"], "track": tid, "interp": True})
                next_id += 1
                filled += 1

    labels_io.save(path, data)
    n_ok = [sum(b["state"] == "ok" for b in data["frames"][n]["boxes"]) for n in names]
    print(f"{clip}: {len(tracks)} tracks, {strong} trusted | {promoted} suggestions promoted, {filled} gaps filled | "
          f"labels per frame now {sum(n_ok) / len(names):.2f}, frames with none {sum(n == 0 for n in n_ok)} of {len(names)} "
          f"| backup {backup.relative_to(ROOT)}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: link_draft.py <clip> [clip ...]   (meant for the densely sampled eval clips)")
    for clip in sys.argv[1:]:
        process(clip)
