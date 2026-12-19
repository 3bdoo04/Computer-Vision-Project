import argparse
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scanner import scan

from portfolio.display import panel, read, write
from portfolio.geometry import rectify


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", nargs="?", default="images/capture.jpg")
    args = parser.parse_args()
    image = read(args.image)
    page, points = rectify(image)
    clean = scan(page)
    cv.polylines(image, [points.astype(int)], True, (0, 190, 255), 5)
    write("scan.png", clean)
    h, w = clean.shape
    panel(
        "01   /   Document scanner",
        f"4 corners detected    |    {w} x {h} px    |    {np.mean(clean==0):.1%} ink",
        [("Detected page", image), ("Adaptive threshold", clean)],
        height=530,
    )


if __name__ == "__main__":
    main()
