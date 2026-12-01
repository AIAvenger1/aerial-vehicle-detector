"""Step 6: measure a detector separately for 0-200 m and 200-400 m.

Usage:
  uv run python src/evaluate.py --name p2p4 --pick-threshold
  uv run python src/evaluate.py --name p2p4
"""
import argparse
import json
import statistics
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from ultralytics import YOLO

import labels_io
from build_dataset import WORK_LONG
from splits import frame_index, split_frames
from distance import BANDS, band_of, distance_m

ROOT = Path(__file__).resolve().parent.parent
IOU_MATCH = 0.5
MIN_CONF = 0.01
MIN_TRACK_FRAMES = 3
BAND_NAMES = list(BANDS)


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def long_side(b) -> float:
    return max(b[2] - b[0], b[3] - b[1])


def in_any(box, regions) -> bool:
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return any(r[0] <= cx <= r[2] and r[1] <= cy <= r[3] for r in regions)


def load_frames(clip: str, mode: str, allow_unreviewed: bool) -> dict:
    """Ground truth for the frames of one clip that belong to this evaluation."""
    labels = labels_io.load(ROOT / "data" / "labels" / f"{clip}.json")
    meta = json.loads((ROOT / "data" / "frames" / clip / "meta.json").read_text())
    w, h = labels["width"], labels["height"]
    frames, skipped = [], 0
    roles = split_frames(labels, meta) if mode == "val" else {}
    for name, fr in sorted(labels["frames"].items()):
        idx = frame_index(name)
        if mode == "val" and roles[name] != "val":
            continue
        if not fr["reviewed"] and not allow_unreviewed:
            skipped += 1
            continue
        ignore = [b["box"] for b in fr["boxes"] if b["state"] == "ignore"]
        gts = [{"box": b["box"], "band": band_of(distance_m(b["box"], w, h)), "conf": None, "track": None}
               for b in fr["boxes"] if b["state"] == "ok" and not in_any(b["box"], ignore)]
        frames.append({"name": name, "t": idx / meta["fps"], "gts": gts, "ignore": ignore, "preds": []})
    return {"clip": clip, "w": w, "h": h, "sampled_fps": meta["sampled_fps"], "frames": frames, "skipped": skipped}


def predict(model, clip: dict, imgsz: int, device: str) -> None:
    for fr in clip["frames"]:
        img = cv2.imread(str(ROOT / "data" / "frames" / clip["clip"] / fr["name"]))
        r = model.predict(img, imgsz=imgsz, conf=MIN_CONF, iou=0.6, max_det=1000, device=device, verbose=False)[0]
        for box, conf in zip(r.boxes.xyxy.cpu().numpy().tolist(), r.boxes.conf.cpu().numpy().tolist()):
            if not in_any(box, fr["ignore"]):
                fr["preds"].append({"box": [round(v, 1) for v in box], "conf": round(conf, 4), "tp": False,
                                    "band": band_of(distance_m(box, clip["w"], clip["h"]))})


def match(clip: dict) -> None:
    """Greedy matching in order of confidence. Marks preds as tp and stores on each
    ground-truth box the confidence of the detection that found it."""
    for fr in clip["frames"]:
        for p in sorted(fr["preds"], key=lambda p: -p["conf"]):
            best, best_iou = None, IOU_MATCH
            for g in fr["gts"]:
                if g["conf"] is None:
                    u = iou(p["box"], g["box"])
                    if u >= best_iou:
                        best, best_iou = g, u
            if best is not None:
                best["conf"], p["tp"], p["band"] = p["conf"], True, best["band"]


def link_tracks(clip: dict) -> None:
    """Link ground-truth boxes of consecutive frames into per-vehicle tracks (overlap first, then nearest centre)."""
    active, next_id = [], 0
    for i, fr in enumerate(clip["frames"]):
        cands = []
        for a in active:
            if i - a["i"] > 2:
                continue
            for g in fr["gts"]:
                la, lg = long_side(a["box"]), long_side(g["box"])
                if not 0.5 <= la / max(lg, 1e-9) <= 2.0:
                    continue
                u = iou(a["box"], g["box"])
                d = np.hypot((a["box"][0] + a["box"][2] - g["box"][0] - g["box"][2]) / 2,
                             (a["box"][1] + a["box"][3] - g["box"][1] - g["box"][3]) / 2)
                gate = 1.5 * max(la, lg)
                if u > 0 or d <= gate:
                    cands.append((u if u > 0 else -d / gate, a, g))
        used_a, used_g = set(), set()
        for _, a, g in sorted(cands, key=lambda c: -c[0]):
            if id(a) in used_a or id(g) in used_g:
                continue
            used_a.add(id(a)); used_g.add(id(g))
            g["track"] = a["id"]; a["box"], a["i"] = g["box"], i
        for g in fr["gts"]:
            if g["track"] is None:
                g["track"] = next_id
                active.append({"id": next_id, "box": g["box"], "i": i})
                next_id += 1


def average_precision(preds: list, n_gt: int) -> float:
    """Area under the precision-recall curve (all-point interpolation). preds: (conf, is_tp)."""
    if n_gt == 0 or not preds:
        return float("nan")
    preds = sorted(preds, key=lambda p: -p[0])
    tp = np.cumsum([p[1] for p in preds]); fp = np.cumsum([not p[1] for p in preds])
    recall = np.concatenate([[0.0], tp / n_gt, [tp[-1] / n_gt]])
    precision = np.concatenate([[1.0], tp / (tp + fp), [0.0]])
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.sum(np.diff(recall) * precision[1:]))


def metrics(clips: list[dict], conf: float) -> dict:
    out = {}
    minutes = sum(len(c["frames"]) / c["sampled_fps"] / 60 for c in clips)
    n_frames = sum(len(c["frames"]) for c in clips)
    for band in BAND_NAMES + ["both"]:
        member = (lambda b: b in BAND_NAMES) if band == "both" else (lambda b, band=band: b == band)
        gts = [g for c in clips for f in c["frames"] for g in f["gts"] if member(g["band"])]
        preds = [p for c in clips for f in c["frames"] for p in f["preds"] if member(p["band"])]
        tp = sum(g["conf"] is not None and g["conf"] >= conf for g in gts)
        fp = sum(not p["tp"] and p["conf"] >= conf for p in preds)
        fn = len(gts) - tp

        ttfd, never = [], 0
        for c in clips:
            tracks = {}
            for f in c["frames"]:
                for g in f["gts"]:
                    tracks.setdefault(g["track"], []).append((f["t"], g))
            for items in tracks.values():
                if len(items) < MIN_TRACK_FRAMES or not member(items[0][1]["band"]):
                    continue
                hit = [t for t, g in items if g["conf"] is not None and g["conf"] >= conf]
                if hit:
                    ttfd.append(hit[0] - items[0][0])
                else:
                    never += 1
        out[band] = {
            "gt": len(gts), "tp": tp, "fp": fp, "fn": fn,
            "detection_rate": tp / len(gts) if gts else float("nan"),
            "precision": tp / (tp + fp) if tp + fp else float("nan"),
            "false_alarms_per_min": fp / minutes if minutes else float("nan"),
            "false_alarms_brief_formula": fp * 60 / n_frames if n_frames else float("nan"),
            "ttfd_median_s": statistics.median(ttfd) if ttfd else float("nan"),
            "ttfd_mean_s": statistics.mean(ttfd) if ttfd else float("nan"),
            "tracks": len(ttfd) + never, "tracks_never_detected": never,
            "ap50": average_precision([(p["conf"], p["tp"]) for p in preds], len(gts)),
        }
        r, p = out[band]["detection_rate"], out[band]["precision"]
        out[band]["f1"] = 2 * r * p / (r + p) if r + p > 0 else 0.0
    out["_frames"], out["_minutes"] = n_frames, minutes
    return out


def no_nan(o):
    """NaN is not valid JSON; write it as null."""
    if isinstance(o, float) and o != o:
        return None
    if isinstance(o, dict):
        return {k: no_nan(v) for k, v in o.items()}
    return [no_nan(v) for v in o] if isinstance(o, list) else o


def table(m: dict, conf: float, title: str) -> str:
    a, b, both = m["0-200m"], m["200-400m"], m["both"]
    fmt = lambda v, d=2: "n/a" if v != v else f"{v:.{d}f}"
    rows = [
        f"### {title}", "",
        f"Confidence threshold {conf:.2f}, {m['_frames']} frames, {m['_minutes'] * 60:.1f} s of video.", "",
        "| Metric | 0-200 m | 200-400 m |", "|---|---|---|",
        f"| Ground-truth boxes | {a['gt']} | {b['gt']} |",
        f"| Detection rate TP / (TP + FN) | {fmt(a['detection_rate'])} | {fmt(b['detection_rate'])} |",
        f"| Precision TP / (TP + FP) | {fmt(a['precision'])} | {fmt(b['precision'])} |",
        f"| False alarms / min of video | {fmt(a['false_alarms_per_min'], 1)} | {fmt(b['false_alarms_per_min'], 1)} |",
        f"| Time to first detection, median s | {fmt(a['ttfd_median_s'])} | {fmt(b['ttfd_median_s'])} |",
        f"| Vehicles never detected | {a['tracks_never_detected']} of {a['tracks']} | {b['tracks_never_detected']} of {b['tracks']} |",
        f"| AP@0.5 | {fmt(a['ap50'])} | {fmt(b['ap50'])} |", "",
        f"mAP@0.5 over both bands: {fmt(both['ap50'])}", "",
    ]
    return "\n".join(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="run under runs/")
    ap.add_argument("--weights", default="", help="default: runs/<name>/weights/best.pt")
    ap.add_argument("--pick-threshold", action="store_true", help="choose the confidence threshold on validation")
    ap.add_argument("--imgsz", type=int, default=WORK_LONG)
    ap.add_argument("--allow-unreviewed", action="store_true", help="use frames nobody checked (pipeline tests only)")
    ap.add_argument("--diag-imgsz", type=int, default=0, help="diagnostic: override the input size")
    ap.add_argument("--diag-conf", default="", help="diagnostic: override the threshold, or 'oracle' = best on these very clips")
    ap.add_argument("--only", default="", help="diagnostic: evaluate a single eval clip")
    args = ap.parse_args()

    run = ROOT / "runs" / args.name
    weights = Path(args.weights) if args.weights else run / "weights" / "best.pt"
    mode = "val" if args.pick_threshold else "eval"
    role = "train" if mode == "val" else "eval"
    all_clips = yaml.safe_load((ROOT / "clips.yaml").read_text())["clips"]
    device = "mps" if torch.backends.mps.is_available() else ("0" if torch.cuda.is_available() else "cpu")
    model = YOLO(str(weights))

    clips = []
    diag = bool(args.diag_imgsz or args.diag_conf or args.only)
    if diag and mode != "eval":
        raise SystemExit("diagnostic flags are for the eval clips only")
    if diag:
        th = json.loads((run / "threshold.json").read_text())
        args.imgsz = args.diag_imgsz or th["imgsz"]
    elif mode == "eval":
        args.imgsz = json.loads((run / "threshold.json").read_text())["imgsz"]
    for name, info in all_clips.items():
        if info["role"] != role or not (ROOT / "data" / "labels" / f"{name}.json").exists():
            continue
        if args.only and name != args.only:
            continue
        clip = load_frames(name, mode, args.allow_unreviewed)
        if clip["skipped"]:
            print(f"note: {name}: {clip['skipped']} frames not reviewed yet, left out")
        if clip["frames"]:
            predict(model, clip, args.imgsz, device)
            match(clip)
            link_tracks(clip)
            clips.append(clip)
    if not clips:
        raise SystemExit("no reviewed frames to evaluate on")

    if mode == "val":
        grid = [round(0.05 + 0.01 * i, 2) for i in range(86)]
        def score(t):
            m = metrics(clips, t)
            f = [m[b]["f1"] for b in BAND_NAMES if m[b]["gt"]]
            return sum(f) / len(f)
        conf = max(grid, key=score)
        m = metrics(clips, conf)
        (run / "threshold.json").write_text(json.dumps(
            {"conf": conf, "imgsz": args.imgsz, "chosen_on": "validation part of training clips",
             "criterion": "mean F1 of the two distance bands", "reviewed_only": not args.allow_unreviewed}, indent=1))
        title = f"Validation (training clips), run `{args.name}`, imgsz {args.imgsz}"
    else:
        th = json.loads((run / "threshold.json").read_text())
        conf = th["conf"]
        if args.diag_conf == "oracle":
            grid = [round(0.02 + 0.01 * i, 2) for i in range(89)]
            def f1(t):
                mm = metrics(clips, t)
                f = [mm[b]["f1"] for b in BAND_NAMES if mm[b]["gt"]]
                return sum(f) / len(f)
            conf = max(grid, key=f1)
        elif args.diag_conf:
            conf = float(args.diag_conf)
        m = metrics(clips, conf)
        title = f"Eval clips ({', '.join(c['clip'] for c in clips)}), run `{args.name}`, imgsz {args.imgsz}"
        if diag:
            title = "POST-HOC DIAGNOSTIC, NOT A CLEAN RESULT - " + title + (", threshold chosen on these clips" if args.diag_conf == "oracle" else "")

    tag = mode + ("_unverified" if mode == "eval" and args.allow_unreviewed else "")
    if diag:
        tag = f"diag_{args.only or 'all'}_{args.imgsz}_{args.diag_conf or 'valthr'}" + ("_unverified" if args.allow_unreviewed else "")
    if tag.endswith("_unverified"):
        title += " - INCLUDING FRAMES WITH UNCHECKED LABELS"
    per_clip = {c["clip"]: metrics([c], conf) for c in clips}
    text = table(m, conf, title)
    print(text)
    (run / f"metrics_{tag}.md").write_text(text)
    (run / f"metrics_{tag}.json").write_text(json.dumps(no_nan({"conf": conf, "imgsz": args.imgsz, "metrics": m, "per_clip": per_clip}), indent=1))
    labels_io.save(run / f"predictions_{tag}.json", {
        "conf": conf, "frames": {f"{c['clip']}/{f['name']}": [p for p in f["preds"] if p["conf"] >= 0.05]
                                 for c in clips for f in c["frames"]}})


if __name__ == "__main__":
    main()
