# Pose-Based Human Action Recognition

Classifies **5 human actions** — standing, waving, walking, clapping and punching/kicking — from a body skeleton extracted from video. A 2-layer LSTM reads a one-second window of skeleton keypoints and is compared against a flattened-window logistic-regression baseline. A live webcam demo draws the skeleton and predicted action in real time.

<!-- DEMO:START -->
![Live demo](docs/demo.gif)
<!-- DEMO:END -->

_The demo is rendered as a skeleton on a plain background (`--skeleton-only`), so the camera image is not shown._

## Problem

Recognising what a person is doing is a core task for human–robot interaction, surveillance analytics, fitness apps and elder-care monitoring. Working on a **skeleton** instead of raw pixels makes the model small, fast, and independent of clothing, background and lighting.

## Method

```
video ──► MediaPipe Pose ──► normalise ──► 30-frame windows ──► baseline / LSTM ──► action
          (33 landmarks)    (hip-centred,   (30 x 99 samples)
                             shoulder-scaled)
```

1. **Keypoints.** [MediaPipe Pose](https://developers.google.com/mediapipe) returns 33 landmarks (x, y, z) per frame = 99 numbers.
2. **Normalisation.** Subtract the hip centre and divide by shoulder width, so the features ignore *where* the person stands and *how far* they are from the camera.
3. **Windows.** Each clip is cut into overlapping windows of 30 frames (stride 10); one sample has shape `(30, 99)`.
4. **Split by video, never by frame.** Whole videos are assigned to train / validation / test (about 71 / 14 / 14 %, stratified by action). Clips cut from the same HMDB51 source video are kept together in one split. Windows are created *after* the split, so overlapping windows can never leak between train and test. Assertions in the code verify this.
5. **Models.**
   - *Baseline:* standardise + logistic regression on the flattened `(30 x 99)` window.
   - *Main:* 2-layer LSTM (hidden size 64, dropout 0.3), Adam (lr 1e-3, weight decay 1e-4), class-weighted cross-entropy loss, up to 40 epochs with early stopping. The epoch with the best **validation** macro-F1 is kept; the test set is evaluated once at the end.
6. **Augmentation.** Training windows are mirrored left/right (flip x and swap left/right landmarks), and batches get small random scaling and keypoint jitter. This helps the model tolerate mirrored camera views, waving with either hand, and small changes in joint positions.

## Data

Two sources are combined:

- **HMDB51** (public dataset, [Kuehne et al., ICCV 2011](https://serre.lab.brown.edu/hmdb51.html), CC BY 4.0): clips of the classes *stand, wave, walk, clap, punch, kick* (punch and kick are merged into one class). Clips are filtered for full-body, single-person, non-bad-quality footage where enough exist, and capped per class to keep classes balanced.
- **Own phone recordings** of every action by one person in one room (15 short clips of standing and 5 longer takes of each other action), used so that no class is made only of HMDB51 footage and the model cannot learn "this person = standing". Raw videos are not committed to the repository.

The code can also import UTD-MHAD (`python main.py prepare-utd`) and supports *sitting* and *jumping*, but these were not used for the reported results: HMDB51's sitting clips mostly show sitting *down*, and only about half of its jumping clips yielded usable skeletons.

<!-- DATA:START -->
- **Clips:** 457 total (standing: 101, waving: 90, walking: 86, clapping: 93, punching_kicking: 87)
- **Sources:** 422 clips from HMDB51, 0 from UTD-MHAD, 35 own recordings (1 people: p1)
- **Split (by video / source video):** train 322 / val 65 / test 70 videos
- **Windows (30 frames, stride 10):** train 2202 / val 510 / test 530
<!-- DATA:END -->

These counts describe the last successful analysis run. Raw videos and
keypoint arrays are local data and are not committed. Re-import the datasets
and run `python main.py extract --force` if the required keypoint arrays are
missing before reproducing the table.

## Baseline and LSTM results

These historical results come from `python main.py train` and are evaluated on
held-out videos. That pipeline mirrors training windows before fitting both
models. The model/augmentation ablations below come from a separate
`python main.py analyze` run; its `none` condition does not apply the ablation
transformations. Therefore, the old logistic-regression result (37.7%) is not
the no-augmentation baseline (42.3%); it matches the flip row (37.7%). The
LSTM results also differ slightly between runs (66.8% vs. 65.8%).

<!-- RESULTS:START -->
Evaluated on held-out **test videos** that were never seen in training or model selection. This historical `train` run mirrors training windows before fitting both models; the separate PoseShift ablation below reports its own no-augmentation condition.

| Model | Test accuracy | Macro-F1 |
|---|---|---|
| Baseline: logistic regression (flattened window) | 37.7% | 0.366 |
| **LSTM** (2 layers, hidden 64, dropout 0.3) | **66.8%** | **0.630** |

Per-class results for the LSTM:

| Action | Precision | Recall | F1 | Test windows |
|---|---|---|---|---|
| standing | 0.61 | 0.72 | 0.66 | 83 |
| waving | 0.87 | 0.70 | 0.77 | 149 |
| walking | 0.68 | 0.59 | 0.63 | 92 |
| clapping | 0.69 | 0.88 | 0.77 | 128 |
| punching_kicking | 0.34 | 0.29 | 0.32 | 78 |

LSTM accuracy by data source (test windows; small groups are noisy):

| Source | Windows | Accuracy |
|---|---|---|
| HMDB51 | 311 | 51.4% |
| own | 219 | 88.6% |

Confusion matrices:

| Baseline | LSTM |
|---|---|
| ![baseline](results/confusion_matrix_baseline.png) | ![lstm](results/confusion_matrix_lstm.png) |

**Most confused action pairs**

- **LSTM:** *punching_kicking* predicted as *clapping* (28x); *waving* predicted as *walking* (24x); *punching_kicking* predicted as *standing* (19x)
- **Baseline:** *clapping* predicted as *punching_kicking* (52x); *waving* predicted as *punching_kicking* (42x); *walking* predicted as *standing* (28x)

![training curves](results/training_curves.png)
<!-- RESULTS:END -->

## PoseShift: source gap, model comparison, and augmentation ablation

The original LSTM comparison above is retained as a historical result. Run the
reproducible experiment below to regenerate the source-specific comparison,
augmentation ablation, detailed reports, and figures on the current keypoint
files and deterministic video-level splits. Re-extract first if the generated
public `.npy` files are absent:

```bash
python main.py extract --force
python main.py analyze
```

The command evaluates logistic regression, the LSTM, and a 1D-CNN with no
augmentation and with each of horizontal flip, ±10° in-plane rotation, ±10%
scaling, or Gaussian keypoint noise separately. It writes the results to
`results/pose_shift_metrics.json`, two figures to `results/pose_shift_*.png`,
and the one-page findings report to `docs/POSESHIFT_FINDINGS.md`. The demo
checkpoint is selected by validation macro-F1 and remains loadable by the
existing real-time demo.

On this single test split, the 1D-CNN outperformed the no-augmentation LSTM:
CNN + rotation had the highest accuracy (69.4% vs. 65.8%), and CNN + flip had
the highest macro-F1 (0.658 vs. 0.630). The LSTM remains the demo choice because
it scored best on validation macro-F1; these test-set wins are reported, not
used to select the model.

<!-- POSESHIFT_RESULTS:START -->
### Results from the reproducible PoseShift run

The split is by complete video/source group. Augmentation/model selection is
based on validation macro-F1; these values are held-out test results. This is
one split of 70 videos, not a multi-seed estimate.
Per-source macro-F1 averages only classes with test support; unsupported
classes are n/a.
Scores are window-level, and overlapping windows from one video are correlated.

| Model | Augmentation | Overall accuracy | Overall macro-F1 | Public accuracy | Public macro-F1 | Own accuracy | Own macro-F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| Logistic regression | none | 42.3% | 0.418 | 45.7% | 0.427 | 37.4% | 0.394 |
| Logistic regression | flip | 37.7% | 0.366 | 39.9% | 0.367 | 34.7% | 0.352 |
| Logistic regression | rotation | 42.1% | 0.413 | 43.4% | 0.401 | 40.2% | 0.410 |
| Logistic regression | scaling | 41.1% | 0.405 | 44.1% | 0.408 | 37.0% | 0.389 |
| Logistic regression | noise | 42.3% | 0.417 | 45.3% | 0.421 | 37.9% | 0.397 |
| LSTM | none | 65.8% | 0.630 | 54.0% | 0.489 | 82.6% | 0.779 |
| LSTM | flip | 67.7% | 0.635 | 50.8% | 0.466 | 91.8% | 0.906 |
| LSTM | rotation | 60.9% | 0.574 | 49.5% | 0.454 | 77.2% | 0.757 |
| LSTM | scaling | 64.0% | 0.618 | 53.4% | 0.499 | 79.0% | 0.720 |
| LSTM | noise | 60.2% | 0.582 | 51.8% | 0.481 | 72.1% | 0.679 |
| 1D-CNN | none | 60.6% | 0.584 | 54.7% | 0.505 | 68.9% | 0.735 |
| 1D-CNN | flip | 68.7% | 0.658 | 54.3% | 0.514 | 89.0% | 0.902 |
| 1D-CNN | rotation | 69.4% | 0.657 | 54.7% | 0.504 | 90.4% | 0.844 |
| 1D-CNN | scaling | 59.1% | 0.581 | 56.6% | 0.516 | 62.6% | 0.667 |
| 1D-CNN | noise | 63.0% | 0.609 | 55.9% | 0.513 | 73.1% | 0.725 |

Per-class LSTM precision, recall and F1, evaluated separately
for each test source. A class absent from a source's test split is n/a, not 0:

| Source | Action | Precision | Recall | F1 | Windows |
|---|---|---:|---:|---:|---:|
| own | standing | 0.812 | 1.000 | 0.897 | 26 |
| own | waving | 1.000 | 0.930 | 0.964 | 100 |
| own | walking | 1.000 | 0.643 | 0.783 | 42 |
| own | clapping | 0.873 | 0.941 | 0.906 | 51 |
| own | punching_kicking | n/a | n/a | n/a | 0 |
| public | standing | 0.507 | 0.597 | 0.548 | 57 |
| public | waving | 0.407 | 0.225 | 0.289 | 49 |
| public | walking | 0.509 | 0.540 | 0.524 | 50 |
| public | clapping | 0.596 | 0.844 | 0.699 | 77 |
| public | punching_kicking | 0.418 | 0.295 | 0.346 | 78 |

**Most frequent LSTM confusions**

- **own:** waving → punching_kicking (7); walking → clapping (7); walking → punching_kicking (5); walking → standing (3); clapping → standing (3).
- **public:** punching_kicking → clapping (28); waving → walking (24); punching_kicking → standing (19); walking → punching_kicking (13); standing → punching_kicking (11).

**Keypoint/video diagnostics** (`n/a` means the saved artifacts do not contain
the measurement; it is not interpreted as zero):

Low-confidence landmark rate means visibility below 0.5 among landmarks in
detected frames; frame detection rate is detected raw frames divided by all raw
frames.

| Source | Keypoint clips | Frame detection rate | Low-confidence landmark rate | Median FPS | Median clip seconds | Apparent shoulder width | Clips with metadata |
|---|---:|---:|---:|---:|---:|---:|---:|
| HMDB51 | 422 | 81.7% | 25.6% | 30.000 | 2.600 | 0.127 | 494 |
| own | 35 | 97.7% | 8.9% | 29.975 | 15.328 | 0.198 | 35 |

![Source confusion matrices](results/pose_shift_confusion_by_source.png)

![Accuracy and macro-F1 by source](results/pose_shift_accuracy_by_source.png)

Demo checkpoint selected on validation: **LSTM /
none** (macro-F1
0.553).


<!-- POSESHIFT_RESULTS:END -->

**Data limitations:** historical `.npy` files retain normalized coordinates,
not per-landmark MediaPipe visibility. This checkout has public HMDB51 source
videos in `data/raw` but currently only 35 own keypoint arrays, so regenerate
the public keypoints before running the new comparison:

```bash
python main.py extract --force
python main.py analyze
```

New extraction summaries record frame detection, FPS, dimensions, duration,
low-visibility landmark counts, and apparent shoulder width as an uncalibrated
distance proxy. Camera angle still needs manual labels or controlled capture.
Treat the own-recording score as a same-person/same-room result, not a
new-person generalization estimate.

## Limitations

- **Small, self-collected dataset.** A few people, rooms and camera angles; results will not automatically generalise to unseen people or settings.
- **Single person in frame.** MediaPipe Pose is used in single-person mode.
- **Visual dependence.** Detection degrades with poor lighting, heavy occlusion, loose clothing, or when the full body is not visible.
- **HMDB51 characteristics.** Clips come from movies and web videos with varied quality and camera motion, and many show only the upper body (MediaPipe then has to guess the legs). The `stand` class mostly shows the *transition* of standing up rather than a held pose, so own recordings are added for static standing.
- **Own data is one person in one room.** The test accuracy on own recordings is measured on held-out *takes*, but the same person, clothes and room appear in training, so it is an optimistic estimate. Accuracy on HMDB51 clips (many different people and scenes) is the more realistic figure, and it is lower.
- **Demo.** The demo video was recorded separately from the training takes, but with the same person and room, so it shows the system working in a familiar setting rather than on new people.
- **Similar poses.** There are five trained actions; sitting is not one of them. In this test split, punching/kicking was often confused with clapping or standing, and waving with walking. The confusion matrices above show the observed errors.
- **Fixed 1-second window.** The model needs ~30 frames before its first prediction, and very short actions are not handled.
- **Closed set.** Only the five trained actions can be predicted; anything else is forced into one of them.
- **One test split.** The comparison uses one held-out split of 70 videos. Its 530 windows overlap within videos and are not 530 independent samples. No mean or standard deviation across seeds is reported, so small score differences should be treated as exploratory rather than conclusive.

## Future work

More people and environments; additional actions (running, falling, hands up, squatting); a transformer or graph-convolution (ST-GCN) model; multi-person tracking; an "unknown action" class; deployment on mobile / edge devices.

## Project structure

```
.
├── main.py                 # command-line entry point
├── requirements.txt
├── setup.bat / setup.sh    # one-time environment setup
├── pose_action/
│   ├── config.py           # all settings in one place
│   ├── features.py         # normalisation + mirror augmentation
│   ├── data.py             # split-by-video + windowing
│   ├── models.py           # LSTM + checkpoint helpers
│   ├── extract.py          # videos -> keypoints
│   ├── train.py            # baseline + LSTM + evaluation
│   ├── analysis.py         # source/model/augmentation experiments
│   ├── record.py           # record clips from the webcam
│   ├── hmdb51.py           # import matching HMDB51 classes
│   ├── utd.py              # import matching UTD-MHAD actions
│   ├── demo.py             # live inference
│   ├── report.py           # fills this README from your results
│   ├── gif.py              # video -> demo GIF
│   └── check.py            # dataset sanity check
├── tests/                  # unit tests (pytest)
├── data/raw/<action>/      # your videos: p1_01.mp4, p2_03.mp4, ...
├── data/keypoints/         # extracted .npy files (generated)
├── models/                 # trained model (generated)
├── results/                # metrics, confusion matrices (generated)
└── docs/                   # demo GIF
```

## Setup

Python 3.10 or 3.11 is recommended (MediaPipe 0.10.14 requires a compatible Python).

```bash
# Windows
setup.bat
venv\Scripts\activate

# macOS / Linux
./setup.sh
source venv/bin/activate
```

## Usage

```bash
python main.py prepare-hmdb51 --src <HMDB51 folder>    # import public HMDB51 clips
python main.py prepare-utd --src <UTD-MHAD RGB folder>  # (optional) import public UTD-MHAD clips
python main.py check                                   # count clips per action / person
python main.py record --action all --person p1         # (optional) record every action with the webcam
python main.py extract                                 # videos -> normalised keypoints
python main.py train                                   # baseline + LSTM + evaluation
python main.py analyze                                 # PoseShift comparison + findings report
python main.py report                                  # write results into this README
python main.py demo                                    # live webcam demo (ESC to quit)
python main.py demo --save demo.mp4                    # also save the annotated video
python main.py demo --skeleton-only --save demo.mp4    # skeleton on a plain background (privacy)
python main.py gif                                     # outputs/demo.mp4 -> docs/demo.gif
python main.py all                                     # extract + train + report
```

Run the unit tests with `pip install -r requirements-dev.txt` then `pytest`.

## Reproducibility

Random seeds are fixed (`SEED = 42` in `pose_action/config.py`) and the video-level split is deterministic, so re-running on the same clips gives the same split.

## License

MIT — see [LICENSE](LICENSE).
