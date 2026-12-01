"""Project-wide constants and paths.

The coursework studies speech emotion recognition (SER) on the RAVDESS corpus.
All paths are resolved relative to the repository root so that every entry point
can be launched from anywhere.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "ravdess"
MANIFEST_PATH = ROOT / "data" / "manifest.csv"
FEATURE_PATH = ROOT / "data" / "features_logmel.npz"
OUTPUT_DIR = ROOT / "outputs"
RUN_DIR = OUTPUT_DIR / "runs"
FIGURE_DIR = OUTPUT_DIR / "figures"
TABLE_DIR = OUTPUT_DIR / "tables"
MODEL_DIR = ROOT / "models"


def resolve_path(path: str | Path) -> Path:
    """Resolve a manifest path: relative entries are interpreted from the repo root."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


SAMPLE_RATE = 22050
DURATION = 3.0               # seconds, fixed crop / zero pad
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 64
FMIN = 20
FMAX = 8000

# id -> (English name, Kazakh name)
EMOTIONS = {
    1: ("neutral", "бейтарап"),
    2: ("calm", "тыныш"),
    3: ("happy", "қуаныш"),
    4: ("sad", "мұң"),
    5: ("angry", "ашу"),
    6: ("fearful", "қорқыныш"),
    7: ("disgust", "жиіркеніш"),
    8: ("surprised", "таңырқау"),
}
EMOTION_IDS = list(EMOTIONS.keys())
EMOTION_EN = [EMOTIONS[i][0] for i in EMOTION_IDS]
EMOTION_KZ = [EMOTIONS[i][1] for i in EMOTION_IDS]

# Speaker-independent split: the same actor never appears in two subsets.
TRAIN_ACTORS = list(range(1, 17))
VAL_ACTORS = list(range(17, 21))
TEST_ACTORS = list(range(21, 25))


def split_of(actor: int) -> str:
    if actor in TRAIN_ACTORS:
        return "train"
    if actor in VAL_ACTORS:
        return "val"
    if actor in TEST_ACTORS:
        return "test"
    raise ValueError(f"actor {actor} is not assigned to any subset")


def ensure_dirs() -> None:
    for path in (OUTPUT_DIR, RUN_DIR, FIGURE_DIR, TABLE_DIR, MODEL_DIR):
        path.mkdir(parents=True, exist_ok=True)
