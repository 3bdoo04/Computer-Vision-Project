import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dataset

from portfolio.transfer import run

NAMES = ["Normal", "Pneumonia"]
TITLE = "18   /   PneumoniaMNIST - research only"
SIZE = 160

if __name__ == "__main__":
    run(
        TITLE,
        NAMES,
        SIZE,
        dataset.load,
    )
