# Side experiments and decisions log

Kept out of the README on purpose (rule 6). Newest at the bottom.

## 1. What the clips actually contain

| Clip | Size, fps | What it shows | Vehicle size |
|---|---|---|---|
| train_A | 1920x1080, 30 | Motorway cloverleaf from high up, top-down | tiny, about 10-20 px long |
| train_B | 3840x2160, 24 | Camera looks forward along a road, few dark cars | tiny, far away |
| train_C | 3840x2160, 24 | Starts close above a motorway, tilts up to the horizon and sky | huge trucks down to small cars |
| train_D | 3840x2160, 30 | City intersection top-down, drone climbing; many motorbikes | medium, shrinking |
| eval | 2160x3840 (portrait), 30 | City road from low altitude, top-down, 2-4 vehicles per frame | very large, about 370 px long |

## 2. Choice of teacher model (3 frames per clip, judged by eye)

| Teacher | Result |
|---|---|
| YOLO11x, COCO weights, tiled | Rejected. Clip A: finds cars on the horizontal road only, misses nearly all others, scores 0.2-0.5. Eval: missed a large red car in the open; truck box covers the cab only. |
| YOLOE-11l, text prompts car/truck/bus/van/motorcycle, tiled | Chosen. Finds the red car; about twice as many cars in clip A at conf 0.5. Still misses the smallest cars on clip A's vertical motorway, and fires on a swimming pool and a roof. |
| YOLOE + extra 4x zoom (320 px tiles) on clip A | No real gain (26 -> 27 boxes at conf 0.2). Kept for clip A only because it is cheap there. |

Conclusion: the teacher is a first draft, not ground truth. Misses concentrate on the smallest vehicles, which is exactly the 200-400 m band, so the correction step matters most there.

## 3. Distance check on the trial boxes (assumptions in src/distance.py)

| Clip | Boxes | Median distance | Bands |
|---|---|---|---|
| eval | 8 | 36 m (31-40 m) | all in 0-200 m |
| train_A | 66 | 355 m | 51 in 200-400 m, 12 beyond 400 m, 3 in 0-200 m |

The eval clip has nothing in 200-400 m, so rule 4 applies: a second eval clip with distant vehicles has to be added.

## 4. Second eval clip for the 200-400 m band (rule 4)

Eight Pexels candidates were downloaded and judged from two frames each.

| Pexels id | View | Verdict |
|---|---|---|
| 4404160 | Motorway interchange from high up, steep oblique, 4K, 19.5 s | **Chosen as `eval_far`.** Teacher trial on 3 frames: 33-54 vehicles per frame, 9-21 of them in 200-400 m, the rest nearer. |
| 6543307 | Interchange, top-down, very high | Rejected: most cars 20-32 px, i.e. at or beyond 400 m. |
| 31108973 | Elevated interchange, oblique, traffic jam | Rejected: hundreds of vehicles per frame, too many to verify by hand. |
| 17907374, 12571926 | Top-down, low | Rejected: vehicles nearer than 200 m. |
| 31654696, 17671627, 19855630 | Street-level oblique / coastal road / forest road with one car | Rejected: wrong viewpoint or almost no vehicles. |

`eval_far` is sampled at 6 fps (every 4th frame, 118 frames) rather than 10 fps, because each frame holds about 40 vehicles to verify. Time-to-first-detection resolution on this clip is therefore 0.17 s.

## 5. Review draft built from the teacher output (`src/prepare_review.py`)

Classes kept: car, truck, bus, van. Score >= 0.30 accepted by default, 0.10-0.30 shown as a suggestion.

| Clip | Frames | Accepted by default | Suggestions | Accepted boxes by band (0-200 / 200-400 / beyond) |
|---|---|---|---|---|
| train_A | 72 | 1502 | 1197 | 82 / 1173 / 247 |
| train_B | 125 | 1496 | 2814 | 358 / 679 / 459 |
| train_C | 68 | 1673 | 893 | 904 / 728 / 41 |
| train_D | 92 | 1010 | 3470 | 985 / 24 / 1 |
| eval | 306 | 451 | 299 | 451 / 0 / 0 |

The given eval clip gets only 1.5 accepted boxes per frame although 2-4 vehicles are visible: the teacher is unsure on it (the red car in frame 0 scores 0.27 as "bus"), so most of its vehicles arrive as suggestions.

## 6. Temporal linking of the draft on the eval clips (`src/link_draft.py`)

On the given eval clip the teacher is unsure frame by frame (a car in plain view scores 0.15-0.3), so 94 of 306 frames had no accepted box at all. Linking teacher boxes across frames and trusting tracks of at least 5 frames whose best score reaches 0.25:

| Clip | Tracks (trusted) | Suggestions promoted | Gaps interpolated | Labels per frame before -> after | Frames with no label before -> after |
|---|---|---|---|---|---|
| eval | 27 (15) | 261 | 15 | 1.5 -> 2.4 | 94 -> 0 |
| eval_far | 617 (232) | 1175 | 288 | 38 -> 50 | - -> 0 |

Not applied to train_A, B, C: at about 4 fps a motorway car moves more than its own length between frames, so linking is unreliable there. It was later applied to train_D, whose vehicles are large and slow (section 9).

## 7. Human review of `eval` (306 frames, all reviewed)

Model draft 727 labels -> final 854. Added 131 (109 drawn by hand, 22 low-confidence suggestions accepted), removed 4, moved 0.
What the teacher got wrong here: it missed the tarp-covered box truck and the white truck on nearly every frame they appear in (seen from above they are plain rectangles), and it proposed a second box on the cab of a pickup that already had a whole-vehicle box.
Checks after review (`src/label_stats.py`): no undecided suggestions, no boxes under 6 px, no pair of labels with IoU > 0.6, no label inside another, no vehicle missing for a frame between two frames where it is labelled.

## 8. Baseline: S1 (`models/slim-p3p5.yaml`, 488,701 params) trained on the UNCHECKED teacher labels

Dataset `draft`: all 357 training frames, teacher boxes with score >= 0.30, 1822 train tiles / 468 val tiles. 80 epochs from scratch, 37 min on an M4 Pro (28 s per epoch).

| Epoch | P | R | mAP50 | mAP50-95 (validation tiles, unchecked labels) |
|---|---|---|---|---|
| 20 | 0.41 | 0.36 | 0.29 | 0.07 |
| 40 | 0.58 | 0.47 | 0.46 | 0.15 |
| 60 | 0.65 | 0.50 | 0.52 | 0.22 |
| 80 | 0.66 | 0.52 | 0.56 | 0.26 |

Still improving at epoch 80, so the final runs get more epochs. Whole-frame check with `src/evaluate.py` on the validation part (labels unchecked, so this only proves the script runs): detection rate 0.58 / 0.59 and precision 0.59 / 0.83 for 0-200 m / 200-400 m at threshold 0.28.

Training step time, batch 32 at 640 px on Apple GPU: S1 0.33 s, S2 (`models/small-p2p4.yaml`, stride-4 level) 0.79 s. On CPU both are more than 10x slower.

## 9. Second automatic pass on the training drafts (before the human recheck)

Trigger: the baseline of section 8, run on a train_A validation frame, found the cars on the left-right roads and none of the ~15 on the motorway running top to bottom. Those cars were never labelled, so the student learned them as background.

| Idea | Result |
|---|---|
| Run the teacher again on the frame rotated 90 degrees (hypothesis: it only knows side-on cars) | Rejected. 24 -> 26 confident boxes per frame. Orientation is not the cause. |
| Zoom into the strip and draw all teacher boxes down to score 0.05 | The cars there are about 8 x 14 px. The teacher sees roughly half of them, at scores 0.06-0.29, mixed with equally weak boxes on grass and signs. Score cannot separate them. |
| Motion vote, train_A only (`src/motion_draft.py`): median background of 10 aligned neighbour frames, difference, blobs | First version: about 700 blobs per frame, almost all swaying foliage and lane-marking slivers. Restricting to grey (asphalt) background pixels and to compact blobs: 25 per frame. |
| Motion vote, final | Per frame: 12.7 confident and moving, 3.6 weak-but-moving promoted to labels, 7.0 confident on road without motion (kept), 1.3 confident off road (demoted to suggestion: the pool, roofs), 6.3 moving blobs with no teacher box (masked out of training). |
| Fixed ignore strip over the top-to-bottom motorway in train_A (x 800-1030 px) | Added. Even after the motion vote a good share of its cars have no box. They are estimated at 400 m and beyond, outside both reported bands, so the strip is masked out of training instead of being left half-labelled. Rotation augmentation supplies up-down oriented cars from the other roads. |
| Temporal linking on train_D (`src/link_draft.py`) | First attempt promoted roofs, trees and road patches (static junk is perfectly consistent in time). Fixed by requiring a promoted track to be 0.25-6x the area of the teacher's confident boxes nearby in time. Labels per frame 11 -> 23.5. Same guard applied to eval_far (45.6 per frame). |

Not done for train_B and train_C: the camera travels or tilts, so neither the motion vote nor linking applies.

## 10. Human review of `train_A` (46 of 72 frames, consecutive from the start)

Model draft 1124 labels -> final 1979. Added 1044 (1024 drawn by hand, 20 suggestions accepted), removed 189, moved 0; 209 ignore regions kept. (The dataset of section 11 was built two minutes before the last of these edits; its train_A validation frames hold 313 boxes against 334 in the final labels.)
The reviewer removed the fixed ignore strip over the top-to-bottom motorway and boxed its cars by hand (about 22 boxes per frame, typically 5 x 9 px). On the 26 frames not reviewed the strip stays in place.
Time: about 1.5 hours for these 46 frames, which is why train_C was not reviewed at all and train_B and train_D only later and in part (section 15).

## 11. Dataset `mixed` used for the final runs (`src/build_dataset.py --name mixed --frames all`)

Reviewed frames plus every second unreviewed frame; validation block and guard gap as in `src/splits.py`. For train_A the validation block is the last 9 reviewed frames (none of the reviewed frames fall in the clip's last 20%).

| Clip / split | Frames | Human-checked | Tiles | Boxes | 0-200 m | 200-400 m | beyond |
|---|---|---|---|---|---|---|---|
| train_A / train | 47 | 35 | 376 | 1805 | 101 | 880 | 824 |
| train_A / val | 9 | 9 | 72 | 313 | 23 | 153 | 137 |
| train_B / train | 49 | 0 | 296 | 597 | 134 | 243 | 220 |
| train_B / val | 12 | 0 | 81 | 135 | 38 | 80 | 17 |
| train_C / train | 26 | 0 | 141 | 708 | 418 | 280 | 10 |
| train_C / val | 7 | 0 | 24 | 100 | 28 | 67 | 5 |
| train_D / train | 36 | 0 | 271 | 768 | 759 | 9 | 0 |
| train_D / val | 9 | 0 | 72 | 291 | 279 | 12 | 0 |
| Total train | 158 | 35 | 1084 | 3878 | 1412 | 1412 | 1054 |
| Total val | 37 | 9 | 249 | 839 | 368 | 312 | 159 |

## 12. Final runs on dataset `mixed` and model choice (validation only)

100 epochs each, from scratch, M4 Pro laptop GPU.

| Model | Params | Time | Best mAP50 on validation tiles | Threshold picked on 14 human-checked validation frames | Detection rate 0-200 / 200-400 m | Precision | Mean F1 of the two bands | mAP@0.5 both bands |
|---|---|---|---|---|---|---|---|---|
| S1 `slim-p3p5` | 488,701 | 29 min | 0.611 (epoch 100) | 0.29 | 0.76 / 0.71 | 0.79 / 0.90 | 0.784 | 0.77 |
| S2 `small-p2p4` | 479,403 | 58 min | 0.726 (epoch 91; `best.pt` is the best-fitness epoch, 65, mAP50 0.705) | 0.35 | 0.78 / 0.77 | 0.88 / 0.82 | 0.808 | 0.83 |

S2 chosen by the rule fixed beforehand (mean F1 of the two bands). The margin is small for 14 frames and 359 boxes. S2's gain is in the near band; the far band F1 is the same (0.792) for both, so the stride-4 level did not show the benefit it was designed for on this validation set.

## 13. Eval, clean run (S2, threshold 0.35, input 1920 px, run once)

322 frames (eval 306, eval_far 16 reviewed), 33.3 s.

| | GT | TP | FP | FN | Detection rate | Precision | AP@0.5 |
|---|---|---|---|---|---|---|---|
| eval, 0-200 m | 854 | 212 | 941 | 642 | 0.25 | 0.18 | 0.14 |
| eval, 200-400 m | 0 | 0 | 236 | 0 | - | 0.00 | - |
| eval_far, 0-200 m | 398 | 8 | 2 | 390 | 0.02 | 0.80 | 0.14 |
| eval_far, 200-400 m | 327 | 0 | 0 | 327 | 0.00 | - | 0.10 |
| both clips, 0-200 m | 1252 | 220 | 943 | 1032 | 0.18 | 0.19 | 0.11 |
| both clips, 200-400 m | 327 | 0 | 236 | 327 | 0.00 | 0.00 | 0.00 |

The 236 "200-400 m" false alarms all come from the near clip: small things (debris, umbrellas) whose box size reads as a distant vehicle.
Time to first detection: 0-200 m, 12 of 36 tracks ever detected, median 0.00 s; 200-400 m, 2 of 29 (both detected only after they had moved into the near band), median 0.67 s.
The brief's formula `FP x 60 / N_frames` would give 176 and 44 instead of 1701 and 426 false alarms per minute.

## 14. Post-hoc diagnostics (run AFTER seeing section 13; not clean measurements)

| Question | Run | Detection rate 0-200 / 200-400 m | Precision |
|---|---|---|---|
| Is `eval` a scale problem? | S2 on `eval`, frame fed at 960 px, same threshold | 0.66 / - | 0.41 |
| | S2 on `eval`, at 640 px | 0.54 / - | 0.50 |
| Would the stride-32 design have coped? | S1 on `eval`, 1920 px, its own validation threshold 0.29 | 0.49 / - | 0.43 |
| Is `eval_far` only a threshold problem? | S2 on `eval_far`, threshold chosen on that clip (0.03) | 0.22 / 0.09 | 0.26 / 0.75 |
| | S2 on `eval_far` at 2880 px, threshold chosen on that clip (0.02) | 0.32 / 0.30 | 0.21 / 0.63 |
| | S1 on `eval_far`, 1920 px, threshold 0.29 | 0.05 / 0.00 | 0.74 / - |

Vehicle long side at the detector input (1920 px working scale): `eval` median 185 px (5-95%: 91-282); `eval_far` median 30 px (16-175); training boxes median 20 px, 95th percentile 107 px, 2.6% at 150 px or more.

Reading: `eval` fails mostly on scale (objects 2-9x larger than nearly all training boxes; boxes come out half-length), and the validation set, having no large vehicles, picked the architecture without a stride-32 level. `eval_far` fails on scene: sizes are in range, yet no threshold rescues it. Validation drawn from the training clips could not show either.
The planned extra run on all 118 `eval_far` frames against unchecked labels was dropped: with a detection rate near zero it would add nothing.

## 15. Final human review counts (`uv run python src/label_stats.py`)

| Clip | Frames reviewed | Model draft | Final | Added (drawn by hand / suggestions accepted) | Removed |
|---|---|---|---|---|---|
| eval | 306 of 306 | 727 | 854 | 131 (109 / 22) | 4 |
| eval_far | 16 of 118 | 864 | 754 | 82 (71 / 11) | 192, of which 8 by the assistant after the review (5 duplicate pastes, 1 billboard, 2 slivers under 6 px) |
| train_A | 46 of 72 | 1124 | 1979 | 1044 (1024 / 20) | 189 |
| train_D | 24 of 92 | 617 | 650 | 43 (35 / 8) | 10 |
| train_B | 2 of 125 | 20 | 20 | 3 (3 / 0) | 3 |
| train_C | 0 of 68 | | | | |

Total: 394 frames, 1,303 added (1,242 drawn by hand), 398 removed, none resized.
train_D and train_B were reviewed after the training set of section 11 had been built. 5 of the train_D frames lie in its validation block and were used for model and threshold choice (14 human-checked validation frames with the 9 of train_A); the other 19 train_D frames and the 2 train_B frames were not used. A first attempt by the assistant to clean eval_far removed four whole tracks that turned out to be real vehicles; the file was restored from backup and only the 8 individual boxes above were removed.

## 16. Independent review before submission

A second pass by a separate reviewer found, among smaller things: stale train_A counts in the README (fixed), a local file path stored inside both weight files (removed; weights re-verified to give the same result), README statements stronger than the evidence (reworded: "learned four places", "trained at 100-200 m", "no large vehicles in validation", "nothing passes the threshold"), and that the README fits 4 pages only at 10 pt (trimmed from 2,335 to about 1,980 words; 4 pages at 10 pt, 5 at 11 pt).
