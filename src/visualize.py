"""Step 7: pictures and video of the detector at work.

Usage:
  uv run python src/visualize.py frames --name p2p4 [--mode eval] [--per-clip 4]
  uv run python src/visualize.py video  --name p2p4 --clip eval [--seconds 20]
"""
import argparse
import json
import subprocess
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

import labels_io
from distance import band_of, distance_m
from evaluate import in_any

ROOT = Path(__file__).resolve().parent.parent
OUT_LONG = 1920
GREEN, YELLOW, BLUE, RED, WHITE = (80, 220, 60), (0, 215, 255), (255, 170, 40), (60, 60, 255), (255, 255, 255)


def put(img, text, x, y, color, scale=0.55):
    cv2.putText(img, text, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def box(img, b, s, color, thick=2, dashed=False):
    x1, y1, x2, y2 = (int(round(v * s)) for v in b)
    if not dashed:
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thick)
        return
    for x in range(x1, x2, 12):
        cv2.line(img, (x, y1), (min(x + 6, x2), y1), color, thick); cv2.line(img, (x, y2), (min(x + 6, x2), y2), color, thick)
    for y in range(y1, y2, 12):
        cv2.line(img, (x1, y), (x1, min(y + 6, y2)), color, thick); cv2.line(img, (x2, y), (x2, min(y + 6, y2)), color, thick)


def frames(args) -> None:
    run = ROOT / "runs" / args.name
    saved = labels_io.load(run / f"predictions_{args.mode}.json")
    conf = saved["conf"]
    out = ROOT / "outputs" / f"{args.mode}_frames_{args.name}"
    out.mkdir(parents=True, exist_ok=True)
    by_clip = {}
    for key in sorted(saved["frames"]):
        by_clip.setdefault(key.split("/")[0], []).append(key)
    for clip, keys in by_clip.items():
        labels = labels_io.load(ROOT / "data" / "labels" / f"{clip}.json")
        w, h = labels["width"], labels["height"]
        s = OUT_LONG / max(w, h)
        step = max(1, len(keys) // args.per_clip)
        for key in keys[step // 2::step][:args.per_clip]:
            name = key.split("/")[1]
            img = cv2.resize(cv2.imread(str(ROOT / "data" / "frames" / clip / name)), (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
            fr = labels["frames"][name]
            ignore = [b["box"] for b in fr["boxes"] if b["state"] == "ignore"]
            preds = [p for p in saved["frames"][key] if p["conf"] >= conf]
            gts = [b["box"] for b in fr["boxes"] if b["state"] == "ok" and not in_any(b["box"], ignore)]
            def overlap(a, b):
                ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
                return ix * iy / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy + 1e-9)
            found = [any(p["tp"] and overlap(g, p["box"]) >= 0.5 for p in preds) for g in gts]
            for b in ignore:
                box(img, b, s, WHITE, 1, dashed=True)
            for g, ok in zip(gts, found):
                box(img, g, s, GREEN if ok else YELLOW, 2, dashed=not ok)
            for p in preds:
                col = BLUE if p["tp"] else RED
                box(img, [p["box"][0] - 3 / s, p["box"][1] - 3 / s, p["box"][2] + 3 / s, p["box"][3] + 3 / s], s, col, 1)
                put(img, f"{p['conf']:.2f} {distance_m(p['box'], w, h):.0f}m", p["box"][0] * s, p["box"][1] * s - 6, col, 0.45)
            n_fp = sum(not p["tp"] for p in preds)
            put(img, f"{clip} {name[len(clip) + 2:-4]}   found {sum(found)}/{len(gts)}   false alarms {n_fp}   threshold {conf:.2f}", 12, 28, WHITE, 0.7)
            put(img, "green: found   yellow dashed: missed   blue: detection   red: false alarm", 12, 54, WHITE, 0.55)
            cv2.imwrite(str(out / f"{name[:-4]}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"wrote frames to {out.relative_to(ROOT)}")


def video(args) -> None:
    run = ROOT / "runs" / args.name
    th = json.loads((run / "threshold.json").read_text())
    model = YOLO(str(run / "weights" / "best.pt"))
    device = "mps" if torch.backends.mps.is_available() else ("0" if torch.cuda.is_available() else "cpu")
    cap = cv2.VideoCapture(str(ROOT / "data" / "raw" / args.clip / "video.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    s = OUT_LONG / max(w, h)
    ow, oh = round(w * s) // 2 * 2, round(h * s) // 2 * 2
    out = ROOT / "outputs" / f"demo_{args.name}_{args.clip}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{ow}x{oh}", "-r", f"{fps}",
                            "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "26", "-pix_fmt", "yuv420p", str(out)],
                           stdin=subprocess.PIPE)
    n, limit = 0, int(args.seconds * fps) if args.seconds else 10 ** 9
    while n < limit:
        ok, frame = cap.read()
        if not ok:
            break
        r = model.predict(frame, imgsz=th["imgsz"], conf=th["conf"], iou=0.6, max_det=1000, device=device, verbose=False)[0]
        img = cv2.resize(frame, (ow, oh), interpolation=cv2.INTER_AREA)
        counts = {"0-200m": 0, "200-400m": 0}
        for b, c in zip(r.boxes.xyxy.cpu().numpy().tolist(), r.boxes.conf.cpu().numpy().tolist()):
            d = distance_m(b, w, h)
            band = band_of(d)
            if band:
                counts[band] += 1
            box(img, b, s, BLUE if band == "0-200m" else (YELLOW if band == "200-400m" else WHITE), 2)
            put(img, f"{c:.2f} {d:.0f}m", b[0] * s, b[1] * s - 5, WHITE, 0.45)
        put(img, f"{args.clip}  t={n / fps:5.2f}s   detections 0-200 m: {counts['0-200m']}   200-400 m: {counts['200-400m']}", 12, 28, WHITE, 0.7)
        put(img, f"blue: 0-200 m   yellow: 200-400 m   white: beyond   (threshold {th['conf']:.2f}, input {th['imgsz']} px)", 12, 54, WHITE, 0.55)
        enc.stdin.write(img.tobytes())
        n += 1
    enc.stdin.close(); enc.wait(); cap.release()
    print(f"wrote {out.relative_to(ROOT)}: {n} frames, {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("frames"); f.add_argument("--name", required=True); f.add_argument("--mode", default="eval"); f.add_argument("--per-clip", type=int, default=4)
    v = sub.add_parser("video"); v.add_argument("--name", required=True); v.add_argument("--clip", required=True); v.add_argument("--seconds", type=float, default=0)
    a = ap.parse_args()
    frames(a) if a.cmd == "frames" else video(a)
