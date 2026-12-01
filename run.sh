#!/usr/bin/env bash
# ./run.sh quick      download the clips and evaluate the shipped weights (about 5 min)
# ./run.sh full       also rebuild the dataset and retrain from the reviewed labels (about 1 h on a laptop GPU)
# ./run.sh autolabel  redo the teacher's labelling of all six clips into data/labels_raw/ (about 1 h)
# ./run.sh video      after quick or full: render the demo videos into outputs/ (needs ffmpeg)
set -euo pipefail
cd "$(dirname "$0")"
RUN=mixed_p2p4

data() {
  uv run python src/download_clips.py
  uv run python src/extract_frames.py
  mkdir -p data/labels
  cp -n labels/*.json data/labels/ || true
}

case "${1:-quick}" in
  quick)
    data
    mkdir -p runs/$RUN/weights
    cp weights/best.pt runs/$RUN/weights/best.pt
    cp results/threshold.json runs/$RUN/threshold.json
    uv run python src/evaluate.py --name $RUN
    uv run python src/visualize.py frames --name $RUN
    ;;
  full)
    data
    uv run python src/build_dataset.py --name mixed --frames all
    uv run python src/train.py models/small-p2p4.yaml --data mixed --name $RUN --epochs 100
    uv run python src/evaluate.py --name $RUN --pick-threshold
    uv run python src/evaluate.py --name $RUN
    uv run python src/visualize.py frames --name $RUN
    ;;
  autolabel)
    uv run python src/download_clips.py
    uv run python src/extract_frames.py
    for clip in train_A train_B train_C train_D eval eval_far; do
      uv run python src/autolabel.py "$clip"
    done
    ;;
  video)
    uv run python src/visualize.py video --name $RUN --clip eval
    uv run python src/visualize.py video --name $RUN --clip eval_far
    ;;
  *)
    echo "usage: ./run.sh quick | full | autolabel | video" >&2
    exit 1
    ;;
esac
