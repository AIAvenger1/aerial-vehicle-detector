"""Read and write label files in a layout a person can read and git can diff."""
import json
import os
from pathlib import Path


def dump_readable(data: dict) -> str:
    lines = ["{"]
    for key, value in data.items():
        if key != "frames":
            lines.append(f"  {json.dumps(key)}: {json.dumps(value, ensure_ascii=False)},")
    lines.append('  "frames": {')
    frames = data["frames"]
    for i, (name, frame) in enumerate(frames.items()):
        comma = "," if i < len(frames) - 1 else ""
        if isinstance(frame, list):
            boxes, opening, closing = frame, f"    {json.dumps(name)}: [", "]"
        else:
            boxes = frame["boxes"]
            rest = "".join(f"{json.dumps(k)}: {json.dumps(v)}, " for k, v in frame.items() if k != "boxes")
            opening, closing = f"    {json.dumps(name)}: {{{rest}\"boxes\": [", "]}"
        if not boxes:
            lines.append(opening + closing + comma)
            continue
        lines.append(opening)
        for j, box in enumerate(boxes):
            lines.append("      " + json.dumps(box, ensure_ascii=False) + ("," if j < len(boxes) - 1 else ""))
        lines.append("    " + closing + comma)
    lines += ["  }", "}"]
    return "\n".join(lines) + "\n"


def save(path: Path | str, data: dict) -> None:
    """Write to a temporary file first, so a crash never leaves a half-written label file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(dump_readable(data), encoding="utf-8")
    os.replace(tmp, path)


def load(path: Path | str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
