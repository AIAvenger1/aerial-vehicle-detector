"""Step 1: pull frames out of the videos.

Usage: uv run python src/extract_frames.py [clip ...]
"""
import json
import sys
from pathlib import Path

import cv2
import yaml

ROOT = Path(__file__).resolve().parent.parent


def extract(name: str, step: int) -> dict:
    video = ROOT / "data" / "raw" / name / "video.mp4"
    out_dir = ROOT / "data" / "frames" / name
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    kept, idx = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            cv2.imwrite(str(out_dir / f"{name}_f{idx:05d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            kept.append(idx)
        idx += 1
    cap.release()

    meta = {
        "clip": name, "fps": fps, "width": width, "height": height,
        "total_frames": idx, "step": step, "sampled_fps": fps / step, "kept": kept,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta))
    return meta


def main() -> None:
    clips = yaml.safe_load((ROOT / "clips.yaml").read_text())["clips"]
    wanted = sys.argv[1:] or list(clips)
    for name in wanted:
        m = extract(name, clips[name]["step"])
        print(f"{name}: {m['width']}x{m['height']} @ {m['fps']:.2f} fps, "
              f"{m['total_frames']} frames -> kept {len(m['kept'])} ({m['sampled_fps']:.1f} fps)")


if __name__ == "__main__":
    main()
