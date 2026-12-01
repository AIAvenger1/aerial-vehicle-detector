"""Step 0: download the clips listed in clips.yaml from Pexels.

Usage: uv run python src/download_clips.py [--force] [clip ...]
"""
import shutil
import sys
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/126.0 Safari/537.36")


def download(pexels_id: int, out: Path) -> int:
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part")
    req = urllib.request.Request(f"https://www.pexels.com/download/video/{pexels_id}/", headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as f:
        shutil.copyfileobj(resp, f)
    tmp.rename(out)
    return out.stat().st_size


def main() -> None:
    args = [a for a in sys.argv[1:] if a != "--force"]
    force = "--force" in sys.argv
    clips = yaml.safe_load((ROOT / "clips.yaml").read_text())["clips"]
    for name in args or list(clips):
        out = ROOT / "data" / "raw" / name / "video.mp4"
        if out.exists() and not force:
            print(f"{name}: already on disk, skipped")
            continue
        size = download(clips[name]["pexels_id"], out)
        print(f"{name}: {size / 1e6:.1f} MB -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
