"""Count the parameters of a model config, split into backbone / neck / head.

Usage: uv run python src/count_params.py models/small-p2p4.yaml [more.yaml ...]
"""
import sys

import yaml
from ultralytics.nn.tasks import DetectionModel

LIMIT = 500_000


def count(path: str) -> None:
    cfg = yaml.safe_load(open(path))
    model = DetectionModel(path, nc=1, verbose=False)
    n_backbone = len(cfg["backbone"])
    per_layer = [sum(p.numel() for p in layer.parameters()) for layer in model.model]
    backbone, head = sum(per_layer[:n_backbone]), per_layer[-1]
    total = sum(per_layer)
    assert total == sum(p.numel() for p in model.parameters())
    print(f"\n{path}   strides {[int(s) for s in model.stride.tolist()]}")
    for i, (layer, n) in enumerate(zip(model.model, per_layer)):
        part = "backbone" if i < n_backbone else "head" if i == len(per_layer) - 1 else "neck"
        print(f"  {i:2d} {part:8s} {layer.type.split('.')[-1]:9s} {n:8d}")
    print(f"  backbone {backbone:,} | neck {total - backbone - head:,} | head {head:,}")
    print(f"  TOTAL {total:,}  ({'under' if total < LIMIT else 'OVER'} the {LIMIT:,} limit, margin {LIMIT - total:,})")


if __name__ == "__main__":
    for p in sys.argv[1:] or ["models/slim-p3p5.yaml", "models/small-p2p4.yaml"]:
        count(p)
