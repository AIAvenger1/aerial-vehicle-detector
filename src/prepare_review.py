"""Step 3a: turn the raw teacher output into a draft that a person reviews.

Usage: uv run python src/prepare_review.py [--force] [clip ...]
"""
import json
import sys
import time
from pathlib import Path

import labels_io

ROOT = Path(__file__).resolve().parent.parent

VEHICLE_CLASSES = {"car", "truck", "bus", "van"}
T_OK = 0.30
T_MAYBE = 0.10
NESTED = 0.80
HUGE = 0.60


def area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def inside_share(small, big):
    ix = max(0.0, min(small[2], big[2]) - max(small[0], big[0]))
    iy = max(0.0, min(small[3], big[3]) - max(small[1], big[1]))
    return ix * iy / max(area(small), 1e-9)


def draft_frame(dets: list[dict], frame_long: int, next_id: int) -> tuple[list[dict], int]:
    boxes = []
    for d in sorted(dets, key=lambda d: -d["score"]):
        cls = d.get("cls", d.get("coco"))
        if cls not in VEHICLE_CLASSES or d["score"] < T_MAYBE:
            continue
        boxes.append({"id": 0, "box": d["box"], "state": "ok" if d["score"] >= T_OK else "maybe",
                      "src": "teacher", "score": d["score"], "cls": cls})

    for big in boxes:
        held = [s for s in boxes if s is not big and area(big["box"]) > 1.5 * area(s["box"]) and inside_share(s["box"], big["box"]) >= NESTED]
        if len(held) == 1:
            held[0].update(state="maybe", flag="nested")
        elif len(held) > 1:
            big.update(state="maybe", flag="covers several")
    for b in boxes:
        if max(b["box"][2] - b["box"][0], b["box"][3] - b["box"][1]) > HUGE * frame_long:
            b.update(state="maybe", flag="huge")

    for b in boxes:
        b["id"] = next_id
        next_id += 1
    return boxes, next_id


def prepare(clip: str, force: bool) -> None:
    out = ROOT / "data" / "labels" / f"{clip}.json"
    if out.exists():
        if not force:
            print(f"{clip}: working copy exists, left untouched (use --force to rebuild it)")
            return
        backup = out.parent / "backup" / f"{clip}-{time.strftime('%Y%m%d-%H%M%S')}.json"
        backup.parent.mkdir(parents=True, exist_ok=True)
        backup.write_bytes(out.read_bytes())
        print(f"{clip}: old working copy backed up to {backup.relative_to(ROOT)}")

    raw = labels_io.load(ROOT / "data" / "labels_raw" / f"{clip}.json")
    meta = json.loads((ROOT / "data" / "frames" / clip / "meta.json").read_text())
    frames, next_id = {}, 1
    for name in sorted(raw["frames"]):
        boxes, next_id = draft_frame(raw["frames"][name], max(meta["width"], meta["height"]), next_id)
        frames[name] = {"reviewed": False, "boxes": boxes}

    labels_io.save(out, {
        "clip": clip, "width": meta["width"], "height": meta["height"], "fps": meta["fps"],
        "teacher": raw["teacher"], "vehicle_classes": sorted(VEHICLE_CLASSES),
        "t_ok": T_OK, "t_maybe": T_MAYBE, "frames": frames,
    })
    n_ok = sum(b["state"] == "ok" for f in frames.values() for b in f["boxes"])
    n_maybe = sum(b["state"] == "maybe" for f in frames.values() for b in f["boxes"])
    print(f"{clip}: {len(frames)} frames, {n_ok} accepted by default, {n_maybe} suggestions to decide")


def main() -> None:
    force = "--force" in sys.argv
    clips = [a for a in sys.argv[1:] if a != "--force"]
    if not clips:
        clips = sorted(p.stem for p in (ROOT / "data" / "labels_raw").glob("*.json"))
    for clip in clips:
        prepare(clip, force)


if __name__ == "__main__":
    main()
