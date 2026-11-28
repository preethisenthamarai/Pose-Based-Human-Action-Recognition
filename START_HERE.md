# START HERE: what YOU need to do

Everything else (all code, folders, README, tests) is already done.
Follow these steps in order. Commands are typed in the **VS Code terminal**.

---

## 1. Install the tools (once)

1. Install **Python 3.11** from python.org (3.10 also works).
   On Windows, **tick "Add python.exe to PATH"** on the first installer screen.
   Check it: open a terminal and type `python --version`.
2. Install **VS Code** from code.visualstudio.com, then install the **Python** extension (Microsoft) from the Extensions tab.
3. (Later, for GitHub) install **Git** from git-scm.com.

## 2. Open the project

1. Unzip `pose-action-recognition.zip` somewhere easy (e.g. Desktop).
2. VS Code -> **File -> Open Folder** -> choose the `pose-action-recognition` folder.
3. Open a terminal: **Terminal -> New Terminal**.

## 3. One-time setup

**Windows:**
```
setup.bat
venv\Scripts\activate
```
**Mac / Linux:**
```
./setup.sh
source venv/bin/activate
```
This takes 3-10 minutes. You should see `(venv)` at the start of the terminal line.
Every time you open a new terminal later, run the `activate` line again.

If PowerShell says "running scripts is disabled", type
`Set-ExecutionPolicy -Scope Process Bypass` and press Enter, then try again.

## 4. Get your data (two parts)

The project has **7 actions**: `standing`, `sitting`, `waving`, `walking`, `clapping`, `jumping`, `punching_kicking`.
These are the actions that exist in the public **HMDB51** dataset. Data = HMDB51 (bulk of the clips) + optional UTD-MHAD + a few clips you record yourself.

### Part A: download and import HMDB51

1. Open **https://serre.lab.brown.edu/hmdb51.html**, go to the Download section and download the video database (**hmdb51_org.rar**, about 2 GB). The page also lists mirrors on Hugging Face if the main link is slow.
2. Extract it with **7-Zip** (free, 7-zip.org) or WinRAR. If you then see one `.rar` file per class (`clap.rar`, `jump.rar`...), extract those too. You only need these 8 folders: `clap, jump, kick, punch, sit, stand, walk, wave`.
3. You should end up with folders like `.../hmdb51_org/clap/xxx.avi`.
4. Import the matching clips (replace the path with yours, keep the quotes):
```
python main.py prepare-hmdb51 --src "C:\Users\YourName\Downloads\hmdb51_org"
```
This copies up to 100 good clips per action into `data/raw/<action>/`, balanced and filtered (full body, one person, not bad quality).

### Part A2 (optional): add UTD-MHAD for cleaner waving, clapping, boxing and walking

1. Open **https://webpages.charlotte.edu/cchen62/dataset.html**, find the **UTD-MHAD** section and download the **RGB** videos (RGB.zip, about 1.15 GB). If the link is broken, search for "UTD-MHAD dataset download".
2. Extract RGB.zip. You should see files like `a3_s1_t1_color.avi`.
3. Import (replace the path with yours):
```
python main.py prepare-utd --src "C:\Users\YourName\Downloads\RGB"
```
This adds 32 clips each of waving, clapping, punching_kicking and walking from 8 people. It is optional: skip it if you are short on time.

### Part B: record clips of your own (about 15 minutes)

HMDB51's `stand` and `sit` clips mostly show *standing up* and *sitting down*, not holding the pose, so your own clips are important for a good live demo. Record at least **15 clips of `standing` and 15 of `sitting`**, and ideally 10 of every other action:
```
python main.py record --action standing --person p1 --clips 15
python main.py record --action sitting  --person p1 --clips 15
python main.py record --action all      --person p1 --clips 10
```
(`--action all` goes through all 7 actions one by one. Use `--person p2` for a friend.)
In the window press **SPACE** for each clip (3-2-1 countdown, then 4 seconds are recorded), **Q** to finish.

What to do in each clip (whole body visible, camera 2-3 m away, good light in front of you):

| Action | What to do |
|---|---|
| `standing` | Stand still, arms down, small natural movements. Some clips hands in pockets or arms crossed. |
| `sitting` | Sit on a chair for the whole clip, camera sees head to knees. Some front, some side. |
| `waving` | Stand, raise one hand above shoulder height and wave. |
| `walking` | Walk normally across the frame (both directions) or toward the camera. |
| `clapping` | Clap at chest level in a steady rhythm. |
| `jumping` | Jump up and down on the spot (step back so you stay in frame). |
| `punching_kicking` | Throw punches or kicks, mixed across clips. |

### Check your data
```
python main.py check
```
It lists clips per action and warns you about problems.

## 5. Run the pipeline

```
python main.py extract
python main.py train
python main.py report
```
- `extract` turns videos into skeleton data (a few minutes). If a video is "SKIPPED", the body was not visible: re-record it.
- `train` trains both models and prints the accuracy. It also saves confusion-matrix images in `results/`.
- `report` automatically writes your numbers, tables and images into `README.md`.

Or do all three at once: `python main.py all`

**If accuracy is 100% / 99%:** that usually means too little variety (one person, one room). Record more clips with other people/rooms and run the three commands again.

## 6. Live demo

```
python main.py demo
```
Stand back so your whole body is visible. A label appears after ~1 second. **ESC** or **Q** quits.

To make the demo video + GIF for your README:
```
python main.py demo --save demo.mp4
python main.py gif
python main.py report
```
(`demo --save` records the annotated video while you act out the four actions for 30-60 seconds; press ESC when done.)
The GIF is saved to `docs/demo.gif` and `report` puts it in the README.

If the demo is worse than your test accuracy, record 10-15 more clips of each action with your webcam position (Option A) and re-run step 5.

## 7. Put it on GitHub (for your CV)

1. Create an account at github.com, click **New repository**, name it `pose-action-recognition`, leave it empty, create it.
2. In the VS Code terminal (replace the URL with your own repository URL):
```
git init
git add .
git commit -m "Pose-based human action recognition"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/pose-action-recognition.git
git push -u origin main
```
3. Open the repo page, check the README, tables and GIF look right, and put the link on your CV.

(Your raw videos are NOT uploaded: `.gitignore` excludes them. That is intentional.)

## Troubleshooting

| Problem | Fix |
|---|---|
| `python` not recognised | Reinstall Python and tick "Add python.exe to PATH", then reopen VS Code |
| `ModuleNotFoundError` | The venv is not active. Run the `activate` command again |
| MediaPipe error about `solutions` | `pip install mediapipe==0.10.14` and use Python 3.10 / 3.11 |
| Webcam does not open | Close Zoom/Teams/browser tabs using the camera, or add `--camera 1` |
| Many videos SKIPPED | Show your whole body, add light, step further from the camera |
| "Not enough videos for ..." | You need at least 6 clips per action (30+ recommended) |
| Standing and sitting get confused | Normal for similar poses. Add more of your own side-view clips and mention it in the README |
| `prepare-hmdb51` finds no folders | The archive is not fully extracted: extract the per-class `.rar` files too |
| Jumping or kicking leaves the frame | Move the camera further back |

## Be honest on your CV / in the README

- State your data sources (HMDB51, UTD-MHAD if used, and your own clips). The report does this for you. Cite HMDB51 if you mention it on your CV.
- Keep the Limitations section. Mentors prefer honest results to suspiciously perfect ones.
