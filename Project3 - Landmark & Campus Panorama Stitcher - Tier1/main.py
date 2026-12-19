import argparse
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stitch import stitch

from portfolio.display import panel, read, write


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "views", nargs="*", default=sorted(Path("images").glob("view*.jpg"))
    )
    images = [read(p) for p in parser.parse_args().views]
    result, stats = stitch(images)
    print("Pairwise inliers / matches", stats)
    good, total = np.sum(stats, axis=0)
    write("panorama.jpg", result)
    strip = np.hstack(
        [cv.resize(im, (int(im.shape[1] * 200 / im.shape[0]), 200)) for im in images]
    )
    panel(
        "03   /   Landmark panorama",
        f"{good}/{total} RANSAC inliers    |    {result.shape[1]} x {result.shape[0]} px",
        [("Ordered views", strip), ("Feathered panorama", result)],
        columns=1,
        height=380,
    )


if __name__ == "__main__":
    main()
