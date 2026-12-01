"""Step 3c: what did the human review change, and is the result consistent?

Usage: uv run python src/label_stats.py [clip ...]
"""
import sys
from pathlib import Path

import labels_io
from link_draft import iou, link

ROOT = Path(__file__).resolve().parent.parent


def was_model_label(b: dict, t_ok: float) -> bool:
    if b["src"] != "teacher":
        return False
    return bool(b.get("promoted") or b.get("interp")) or (b["score"] >= t_ok and "flag" not in b)


def report(clip: str) -> dict:
    data = labels_io.load(ROOT / "data" / "labels" / f"{clip}.json")
    names = sorted(data["frames"])
    reviewed = [n for n in names if data["frames"][n]["reviewed"]]
    c = dict.fromkeys(["unchanged", "fixed", "removed", "accepted", "drawn", "ignore"], 0)
    for n in reviewed:
        for b in data["frames"][n]["boxes"]:
            model = was_model_label(b, data["t_ok"])
            if b["state"] == "ignore":
                c["ignore"] += 1
            elif b["state"] == "deleted":
                c["removed"] += model
            elif b["state"] == "ok":
                if b["src"] == "human":
                    c["drawn"] += 1
                elif not model:
                    c["accepted"] += 1
                elif "orig" in b:
                    c["fixed"] += 1
                else:
                    c["unchanged"] += 1
    final = c["unchanged"] + c["fixed"] + c["accepted"] + c["drawn"]
    draft = c["unchanged"] + c["fixed"] + c["removed"]
    print(f"\n{clip}: {len(reviewed)} of {len(names)} frames reviewed")
    print(f"  model draft {draft} labels -> final {final} labels")
    print(f"  unchanged {c['unchanged']} | fixed {c['fixed']} | removed {c['removed']} | "
          f"added {c['accepted'] + c['drawn']} (accepted suggestions {c['accepted']}, drawn by hand {c['drawn']}) | "
          f"ignore regions {c['ignore']}")

    problems = []
    for n in reviewed:
        boxes = data["frames"][n]["boxes"]
        ok = [b for b in boxes if b["state"] == "ok"]
        if any(b["state"] == "maybe" for b in boxes):
            problems.append((n, "undecided suggestion left"))
        for i, a in enumerate(ok):
            if min(a["box"][2] - a["box"][0], a["box"][3] - a["box"][1]) < 6:
                problems.append((n, f"box only {a['box'][2] - a['box'][0]:.0f}x{a['box'][3] - a['box'][1]:.0f} px"))
            for b in ok[i + 1:]:
                if iou(a["box"], b["box"]) > 0.6:
                    problems.append((n, "two labels on the same vehicle"))
    if len(reviewed) == len(names):
        frames = [[b for b in data["frames"][n]["boxes"] if b["state"] == "ok"] for n in names]
        for items in link(frames):
            idx = [i for i, _ in items]
            for i0, i1 in zip(idx, idx[1:]):
                for k in range(i0 + 1, i1):
                    problems.append((names[k], "a vehicle labelled on the frames before and after is missing here"))
            w, h = data["width"], data["height"]
            edge = lambda b: b[0] < 0.02 * w or b[1] < 0.02 * h or b[2] > 0.98 * w or b[3] > 0.98 * h
            if len(items) <= 2 and not any(edge(b["box"]) for _, b in items):
                problems.append((names[idx[0]], f"vehicle labelled on only {len(items)} frame(s), away from the frame edge"))
    if len(reviewed) < len(names):
        print(f"  NOT REVIEWED: {len(names) - len(reviewed)} frames")
    if problems:
        print(f"  {len(problems)} thing(s) worth a second look:")
        for n, what in sorted(set(problems))[:40]:
            print(f"    {n}: {what}")
    else:
        print("  consistency checks: nothing flagged")
    return c


if __name__ == "__main__":
    clips = sys.argv[1:] or sorted(p.stem for p in (ROOT / "data" / "labels").glob("*.json"))
    for clip in clips:
        report(clip)
