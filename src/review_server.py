"""Step 3b: local web tool for checking and fixing labels by hand.

Usage: uv run python src/review_server.py [port]      then open http://127.0.0.1:8765
"""
import json
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import labels_io

ROOT = Path(__file__).resolve().parent.parent
LABELS = ROOT / "data" / "labels"
FRAMES = ROOT / "data" / "frames"
CLIP_RE = re.compile(r"^[A-Za-z0-9_]+$")
FRAME_RE = re.compile(r"^[A-Za-z0-9_]+\.jpg$")

lock = threading.Lock()
cache: dict[str, dict] = {}


def clip_data(clip: str) -> dict:
    """Label file of a clip. Re-read whenever the file changed on disk (a pipeline script rewrote it)."""
    path = LABELS / f"{clip}.json"
    mtime = path.stat().st_mtime_ns
    if clip not in cache or cache[clip][0] != mtime:
        cache[clip] = (mtime, labels_io.load(path))
    return cache[clip][1]


def save_clip(clip: str, data: dict) -> None:
    path = LABELS / f"{clip}.json"
    labels_io.save(path, data)
    cache[clip] = (path.stat().st_mtime_ns, data)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store" if ctype.startswith(("application/json", "text/html")) else "max-age=3600")
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, obj, code: int = 200) -> None:
        self.send(code, json.dumps(obj).encode(), "application/json")

    def do_GET(self):
        parts = [p for p in self.path.split("?")[0].split("/") if p]
        if not parts:
            return self.send(200, (ROOT / "src" / "review.html").read_bytes(), "text/html; charset=utf-8")
        if parts == ["api", "clips"]:
            out = []
            with lock:
                for path in sorted(LABELS.glob("*.json")):
                    frames = clip_data(path.stem)["frames"]
                    out.append({"clip": path.stem, "frames": len(frames),
                                "reviewed": sum(f["reviewed"] for f in frames.values())})
            return self.send_json(out)
        if len(parts) == 3 and parts[:2] == ["api", "clip"] and CLIP_RE.match(parts[2]) and (LABELS / f"{parts[2]}.json").exists():
            with lock:
                return self.send_json(clip_data(parts[2]))
        if len(parts) == 3 and parts[0] == "frames" and CLIP_RE.match(parts[1]) and FRAME_RE.match(parts[2]):
            path = FRAMES / parts[1] / parts[2]
            if path.exists():
                return self.send(200, path.read_bytes(), "image/jpeg")
        self.send_json({"error": "not found"}, 404)

    def do_POST(self):
        parts = [p for p in self.path.split("/") if p]
        if len(parts) == 4 and parts[:2] == ["api", "clip"] and parts[3] == "frames" and CLIP_RE.match(parts[2]):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with lock:
                data = clip_data(parts[2])
                if any(name not in data["frames"] for name in body["frames"]):
                    return self.send_json({"error": "unknown frame"}, 404)
                for name, fr in body["frames"].items():
                    data["frames"][name] = {"reviewed": bool(fr["reviewed"]), "boxes": fr["boxes"]}
                save_clip(parts[2], data)
            return self.send_json({"saved": len(body["frames"])})
        ok = (len(parts) == 5 and parts[:2] == ["api", "clip"] and parts[3] == "frame"
              and CLIP_RE.match(parts[2]) and FRAME_RE.match(parts[4]))
        if not ok:
            return self.send_json({"error": "not found"}, 404)
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with lock:
            data = clip_data(parts[2])
            if parts[4] not in data["frames"]:
                return self.send_json({"error": "unknown frame"}, 404)
            data["frames"][parts[4]] = {"reviewed": bool(body["reviewed"]), "boxes": body["boxes"]}
            save_clip(parts[2], data)
        self.send_json({"saved": True})


def main() -> None:
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"review tool: http://127.0.0.1:{port}   (Ctrl+C to stop)", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
