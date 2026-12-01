# PoseShift: findings summary

**Question.** Why does a pose action classifier transfer worse to public clips?
**Method.** Compared logistic regression, LSTM and 1D-CNN on the same
video-group split. Tested flip, ±10° rotation, ±10% scaling and keypoint noise
separately. The live-demo model is selected by validation macro-F1; the test
set is for reporting only.

## Results

| Model / condition | Accuracy | Macro-F1 | Public accuracy | Public macro-F1 | Own accuracy | Own macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| Existing LSTM checkpoint | 66.8% | 0.630 | 51.4% | 0.481 | 88.6% | 0.887 |
| Validation-selected: LSTM / none | 65.8% | 0.630 | 54.0% | 0.489 | 82.6% | 0.779 |
| Highest test accuracy: 1D-CNN / rotation | 69.4% | 0.657 | 54.7% | 0.504 | 90.4% | 0.844 |
| Highest test macro-F1: 1D-CNN / flip | 68.7% | 0.658 | 54.3% | 0.514 | 89.0% | 0.902 |

The existing LSTM scored 51.4% on public clips vs 88.6% on own clips (37.1-point
gap). The validation-selected candidate is **LSTM /
none** (validation macro-F1 0.553).
On this single test split, the 1D-CNN outperformed the no-augmentation LSTM:
CNN / rotation had the highest accuracy (69.4% vs. 65.8%), while CNN / flip had
the highest macro-F1 (0.658 vs. 0.630).
The best test-accuracy row is not automatically deployed: choosing by test
results would leak the holdout. Full 15-row ablation and plots are in the README.
Figures: [source confusion matrices](../results/pose_shift_confusion_by_source.png)
and [model/source scores](../results/pose_shift_accuracy_by_source.png).

## What the errors and diagnostics suggest

- **own:** waving → punching_kicking (7); walking → clapping (7); walking → punching_kicking (5).
- **public:** punching_kicking → clapping (28); waving → walking (24); punching_kicking → standing (19).

| Source | Frame detection | Low visibility (<0.5) | Median FPS / duration | Apparent shoulder width |
|---|---:|---:|---:|---:|
| HMDB51 | 81.7% | 25.6% | 30.000 / 2.600 | 0.127 |
| own | 97.7% | 8.9% | 29.975 / 15.328 | 0.198 |

Median FPS is essentially the same. Public clips are shorter, subjects appear
smaller in-frame, and whole-frame detection and landmark visibility are worse.
These make framing/detection plausible contributors, not proven causes.
Shoulder width is an uncalibrated distance proxy; camera angle is not labelled.
Quality rates cover extracted videos, not only test videos. Low-confidence
rates count detected landmarks below 0.5; frame detection is detected frames
divided by all raw frames. 494 public raw videos were inspected.

## Limitations and CV bullet

The own data is one person in one room; class support in the own test split is
uneven (no own punching/kicking windows). Evaluation uses one held-out split
of 70 videos; metrics are window-level
and overlapping windows from a clip are correlated. No mean or standard
deviation across seeds is reported. Treat the own score as optimistic and small
between-model differences cautiously.

> Built PoseShift, a cross-source action-recognition benchmark comparing
> logistic regression, LSTM and 1D-CNN with controlled keypoint augmentations;
> evaluated the validation-selected LSTM on held-out
> public clips (54.0% accuracy,
> 0.489 macro-F1) and analyzed source-specific
> errors and MediaPipe pose quality.
