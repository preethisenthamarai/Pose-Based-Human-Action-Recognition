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
6. **Augmentation.** Training windows are also mirrored left/right (flip x, swap left/right landmarks), and each batch gets small random scaling and keypoint jitter, so the model does not depend on camera mirroring, which hand waves, or exact joint positions.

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

## Results

<!-- RESULTS:START -->
Evaluated on held-out **test videos** that were never seen in training or model selection.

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

## Limitations

- **Small, self-collected dataset.** A few people, rooms and camera angles; results will not automatically generalise to unseen people or settings.
- **Single person in frame.** MediaPipe Pose is used in single-person mode.
- **Visual dependence.** Detection degrades with poor lighting, heavy occlusion, loose clothing, or when the full body is not visible.
- **HMDB51 characteristics.** Clips come from movies and web videos with varied quality and camera motion, and many show only the upper body (MediaPipe then has to guess the legs). The `stand` class mostly shows the *transition* of standing up rather than a held pose, so own recordings are added for static standing.
- **Own data is one person in one room.** The test accuracy on own recordings is measured on held-out *takes*, but the same person, clothes and room appear in training, so it is an optimistic estimate. Accuracy on HMDB51 clips (many different people and scenes) is the more realistic figure, and it is lower.
- **Demo.** The demo video was recorded separately from the training takes, but with the same person and room, so it shows the system working in a familiar setting rather than on new people.
- **Similar poses.** Some actions look alike in a short window (standing vs. sitting, or walking vs. punching/kicking while stepping), so these are the likeliest to be confused. The confusion matrices above show what actually happened.
- **Fixed 1-second window.** The model needs ~30 frames before its first prediction, and very short actions are not handled.
- **Closed set.** Only the four trained actions can be predicted; anything else is forced into one of them.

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
