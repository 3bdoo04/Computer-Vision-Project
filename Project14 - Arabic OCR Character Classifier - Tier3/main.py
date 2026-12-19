import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dataset

from portfolio.transfer import run

NAMES = [
    "alef",
    "beh",
    "teh",
    "theh",
    "jeem",
    "hah",
    "khah",
    "dal",
    "thal",
    "reh",
    "zain",
    "seen",
    "sheen",
    "sad",
    "dad",
    "tah",
    "zah",
    "ain",
    "ghain",
    "feh",
    "qaf",
    "kaf",
    "lam",
    "meem",
    "noon",
    "heh",
    "waw",
    "yeh",
]
TITLE = "14   /   Arabic character recognition"
SIZE = 96

if __name__ == "__main__":
    run(TITLE, NAMES, SIZE, dataset.load, prepare=dataset.segment)
