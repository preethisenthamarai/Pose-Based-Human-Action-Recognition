"""Central configuration. Every other module imports its settings from here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# ---- Paths -----------------------------------------------------------------
DATA_RAW = ROOT / "data" / "raw"          # data/raw/<action>/<person>_<nn>.mp4
DATA_KEYPOINTS = ROOT / "data" / "keypoints"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
OUTPUT_DIR = ROOT / "outputs"
DOCS_DIR = ROOT / "docs"
MODEL_PATH = MODEL_DIR / "best_lstm.pt"

# ---- Task ------------------------------------------------------------------
# Final action set. "sitting" and "jumping" are supported by the code (HMDB51 has both) but
# were left out because HMDB51 only shows sitting DOWN and has too few usable jumping clips.
# To add one back: put its name in this list, add your own clips, run extract + train.
ACTIONS = ["standing", "waving", "walking", "clapping", "punching_kicking"]
VIDEO_EXTS = (".mp4", ".mov", ".avi", ".mkv", ".m4v")

# ---- Features --------------------------------------------------------------
NUM_LANDMARKS = 33                         # MediaPipe Pose
FEATURES = NUM_LANDMARKS * 3               # x, y, z per landmark = 99
WINDOW = 30                                # frames per sample (~1 second)
STRIDE = 10                                # step between windows
MAX_SIDE = 640                             # frames are downscaled for speed

# ---- Training --------------------------------------------------------------
SEED = 42
EPOCHS = 40
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
HIDDEN_SIZE = 64
NUM_LAYERS = 2
DROPOUT = 0.3
AUGMENT_MIRROR = True                      # left/right flip augmentation (train only)
AUG_NOISE = 0.02                           # gaussian jitter on keypoints (shoulder-width units)
AUG_SCALE = 0.10                           # random +/-10% skeleton scale
WEIGHT_DECAY = 1e-4                        # Adam L2 regularisation
CLASS_WEIGHTS = True                       # weight the loss by inverse class frequency
PATIENCE = 15                              # stop if validation F1 has not improved for N epochs

# ---- Demo ------------------------------------------------------------------
SMOOTHING = 5                              # average probabilities over N predictions
