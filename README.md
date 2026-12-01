# Aerial vehicle detector under 500k parameters

Test task for ML Engineer (CV), thefourthlaw.ai. The pipeline runs end to end: unlabelled clips, model-made labels, human correction, a 479k-parameter detector, per-range metrics. **The detector does not carry over to the eval clips.** This page reports that as measured and explains it. Side experiments and the decision log are in [notes/experiments.md](notes/experiments.md).

## Result

One run on the eval clips, with everything fixed beforehand on training data:

| Metric | 0-200 m | 200-400 m |
|---|---|---|
| Ground-truth boxes | 1252 | 327 |
| Detection rate TP / (TP + FN) | 0.18 | 0.00 |
| Precision TP / (TP + FP) | 0.19 | 0.00 |
| False alarms / min of video (by the brief's formula, FP x 60 / N_frames) | 1701 (176) | 426 (44) |
| Time to first detection, median over vehicles detected at all | 0.00 s (12 of 36) | 0.67 s (2 of 29) |
| AP@0.5 | 0.11 | 0.00 |

AP@0.5 over both bands pooled: 0.07. 322 frames, 33.3 s. In the right-hand column the 2 vehicles "detected" were found only after moving into the near band, and all false alarms are small objects in the near clip.

Detector: `models/small-p2p4.yaml`, 479,403 parameters, [weights/best.pt](weights/best.pt), threshold 0.35, input 1920 px. Eval frames with predictions and ground truth: [results/frames/](results/frames/); video: [near clip](results/demo_eval.mp4), [far clip](results/demo_eval_far.mp4). On held-out frames of the *training* clips the same model finds 78% and 77%; section 5 gives the causes of the gap.

## 1. Data

| Clip | Role | Pexels id | Scene | Frames |
|---|---|---|---|---|
| train_A | train | 8968356 | motorway cloverleaf, high, top-down, 1080p | 72 at 3.7 fps |
| train_B | train | 5382494 | camera flies along a road, oblique, 4K | 125 at 4 fps |
| train_C | train | 8457857 | motorway, camera tilts up to the horizon, 4K | 68 at 4 fps |
| train_D | train | 3405804 | city intersection, top-down, 4K | 92 at 3.7 fps |
| eval | eval | 32179597 | city road, low, top-down, portrait 4K | 306 at 10 fps |
| eval_far | eval, **added** | 4404160 | motorway interchange from high up, oblique, 4K | 118 at 6 fps |

**Rule 4 applied.** In the given eval clip every labelled vehicle is closer than 140 m by the distance model below (median 31 m), so its 200-400 m band is empty. I added `eval_far` ("Drone Shot of a Busy Road"), picked from eight Pexels candidates because about 20 vehicles per frame fall in 200-400 m.

## 2. Labels

**Teacher.** YOLOE-11l, an open-vocabulary detector prompted with `car, truck, bus, van, motorcycle`, run on the whole frame plus overlapping tiles. YOLO11x (COCO) was tried first and rejected: from above it missed most cars. No aerial dataset was used at any step. One class, `vehicle` = car, van, pickup, truck, bus; motorcycles are left out (scooter packs in train_D cannot be boxed reliably, and a 2 m bike breaks the distance model).

**Automatic steps before a human looked.** A teacher box with confidence 0.30 or more is a label; 0.10-0.30 is only a suggestion a reviewer must accept. *Temporal linking* (eval, eval_far, train_D): boxes forming a track of 5+ frames at a vehicle-like size become labels; on `eval` this took frames without any label from 94 of 306 to 0. *Motion vote* (train_A): a weak box on something that moves on asphalt becomes a label.

**Human review** in a small browser tool written for this task ([src/review.html](src/review.html)); every edit is stored and counted by `src/label_stats.py`.

| Clip | Frames reviewed | Model draft | Final labels | Added (drawn by hand) | Removed |
|---|---|---|---|---|---|
| eval | 306 of 306 | 727 | 854 | 131 (109) | 4 |
| eval_far | 16 of 118 | 864 | 754 | 82 (71) | 192 (8 by the assistant, see AI use) |
| train_A | 46 of 72 | 1124 | 1979 | 1044 (1024) | 189 |
| train_D | 24 of 92 | 617 | 650 | 43 (35) | 10 |
| train_B | 2 of 125 | 20 | 20 | 3 (3) | 3 |
| train_C | 0 of 68 | | | | |

Total: 394 frames reviewed, 1,303 boxes added (1,242 drawn by hand), 398 removed, none resized. The teacher's costliest errors: tiny vehicles (cars under 15 px on train_A's motorway, where most hand-drawn boxes are), plain rectangles seen from above (a tarp-covered truck), parts boxed as vehicles (a truck's cab), look-alikes (a pool, roofs, billboards).

**Not done.** Review took far longer than planned (train_A alone 1.5 h). In the training set every train_B, C and D frame carries unchecked teacher labels; all 35 human-checked training frames are train_A. Only 16 frames (2.7 s) of `eval_far` are checked, and the 200-400 m column rests on them. 19 train_D frames were reviewed too late to be used.

## 3. Training

Two candidates, both from scratch (no published weights fit these widths):

| | YOLO11n | S1 `slim-p3p5` | S2 `small-p2p4` (shipped) |
|---|---|---|---|
| Detection grids, px per cell (stride) | 8 / 16 / 32 | 8 / 16 / 32 | **4 / 8 / 16** |
| Channels | 16-256 | 8-104 (width 0.25 -> 0.10) | 16 / 32 / 64 / 112 |
| `reg_max` | 16 | 8 | 8 |
| Backbone / neck / head | 1,365k / 794k / 431k | 243k / 147k / 99k | 205k / 170k / 105k |
| **Parameters** (1 class, before Conv+BN fusion) | 2,590,035 | **488,701** | **479,403** |

**Why S2.** YOLO detects on three grids: fine (one cell per 8 px), medium (16 px) and coarse (32 px, for large objects). In YOLO11n 61% of the parameters build the coarse grid, yet a car at 200-400 m is 14-29 px, smaller than one coarse cell. S2 removes the coarse grid and adds a finer one (4 px). Thinner layers alone were not enough (810k at half width, because the output head does not shrink), so the head's box branch was halved too (`reg_max` 16 -> 8). Count: `uv run python src/count_params.py`.

Data: frames resized to 1920 px on the long side (the inference size) and cut into 640 px tiles: 158 training frames, 1,084 tiles, 3,878 boxes. Validation is one contiguous block per clip with a guard gap ([src/splits.py](src/splits.py)). 100 epochs each: 29 and 58 min on a laptop GPU.

## 4. Eval setup

**Distance.** Pinhole model: `Z = f_px * 4.5 m / box_long_side_px`, `f_px = (frame_long_side / 2) / tan(HFOV / 2)`. Assumptions, none verifiable from the footage: HFOV 73.7 degrees (24 mm-equivalent lens) across the long side; every vehicle 4.5 m long; the box's long side is the vehicle's length. In a 4K frame 200 m is a 58 px car, 400 m a 29 px car. An HFOV of 60 or 85 degrees would scale distances by +30% or -18%; trucks read closer than they are.

**Counting.** Each whole frame is seen once; a detection matches ground truth at IoU >= 0.5. A vehicle's band comes from its ground-truth box, a false alarm's from its own box size. Time to first detection is per vehicle track, first labelled frame to first matched frame. False alarms per minute is per minute of video; the brief's formula equals that only at 1 fps.

**Rule 1.** Checkpoint, training length, the choice of S2 over S1 and the threshold (highest mean F1 of the two bands) were decided on training clips; `--pick-threshold` only reads training clips, and the eval clips were run once. A strict reader should know: choosing the teacher, I looked at its output on 3 eval frames; checkpoint selection used validation tiles with partly unchecked labels, model and threshold choice 14 human-checked validation frames (9 train_A, 5 train_D); rows marked *diagnostic* below were run after seeing the result and are not clean.

## 5. Why it failed

| Where | Model | Detection rate 0-200 / 200-400 m | Precision |
|---|---|---|---|
| Validation, 14 frames of training clips | S1 | 0.76 / 0.71 | 0.79 / 0.90 |
| Validation, same frames | **S2** | 0.78 / 0.77 | 0.88 / 0.82 |
| **Eval, clean run** | **S2** | **0.18 / 0.00** | **0.19 / 0.00** |
| of which `eval` / `eval_far` | S2 | 0.25, - / 0.02, 0.00 | 0.18 / 0.80 |
| *Diagnostic:* `eval`, frame fed at 960 px | S2 | 0.66 / - | 0.41 |
| *Diagnostic:* `eval`, at 1920 px | S1 | 0.49 / - | 0.43 |
| *Diagnostic:* `eval_far`, best threshold for that clip | S2 | 0.22 / 0.09 | 0.26 / 0.75 |
| *Diagnostic:* `eval_far` at 2880 px, best threshold | S2 | 0.32 / 0.30 | 0.21 / 0.63 |

**Cause 1, scale (`eval`).** At the detector's input the vehicles in `eval` have a median length of 185 px. In training the median is 20 px, and only 12% of the near-band boxes are closer than 50 m, where most of `eval` lies. The model fires on the cars, but its boxes cover half a car and fail IoU 0.5 ([example](results/frames/eval_f00228.jpg)). Feeding the frame at half size lifts detection from 0.25 to 0.66 with the same weights.

**Cause 2, a choice I can trace.** Validation contained almost no large vehicles, so it preferred S2, the design without the coarse grid. On `eval` S1 detects twice as much.

**Cause 3, a new scene (`eval_far`).** Its vehicles are mostly in the trained size range (median 30 px), yet only 10 detections pass the threshold in 16 frames, and no threshold or input size makes it usable. Both models fail here. My reading, untested: four scenes and training from scratch are too little for a new background and angle.

**The process error behind them.** Validation came from the same clips as training. It measured "same scene, later frames" (0.78) and said nothing about a new scene (0.18). I chose that split to keep all four scenes in training; for decisions it was the wrong trade.

## 6. What next

1. **Validate across scenes**: hold out a whole clip. It would have shown the collapse before the eval run.
2. **More scenes**: auto-label 20-30 clips with this pipeline, spend human time on validation and eval.
3. **Cover the whole 0-200 m band in size**: zoomed crops, the coarse grid back, or input scale set from altitude.
4. **Do not train from scratch** (distil the teacher), and **finish the review**: 102 frames of `eval_far`, then train_B, C, D.

Decided not to do: retrain after seeing the eval result. The numbers would no longer be blind.

## Run it

```bash
uv sync
./run.sh quick       # download the clips, evaluate the shipped weights, redraw the frames (about 5 min)
./run.sh full        # also rebuild the dataset and retrain (about 1 h on a laptop GPU)
./run.sh autolabel   # redo the teacher's labelling of all six clips (about 1 h, 0.8 GB of teacher weights)
```

Developed on an Apple-silicon laptop; CUDA and CPU are untested. `full` uses the final labels, including frames reviewed after training started (168 training frames, not 158), so it will not reproduce the shipped weights exactly.

## AI use

I worked with Claude Code, an AI coding assistant, for the whole task. Claude wrote most of the code, ran the experiments and drafted this README under my direction. I reviewed 394 frames by hand and drew 1,242 boxes myself, made the calls on what to label by hand, what to review and what to leave out, and asked for the visual review tool and for a stronger automatic labelling pass when the first drafts were too thin.
