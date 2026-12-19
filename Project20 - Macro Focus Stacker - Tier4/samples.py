"""Simulate three focus planes and small camera translations from a CC0 photo."""

from pathlib import Path

import cv2 as cv
import numpy as np


def generate():
    directory = Path("images")
    source = cv.imread(str(directory / "reference.png")).astype(np.float32)
    h, w = source.shape[:2]
    y, x = np.indices((h, w))
    depth = (y / h + 0.14 * x / w) / 1.14
    blurred = cv.GaussianBlur(source, (0, 0), 4)
    for i, (plane, dx, dy) in enumerate(
        [(0.19, 3, -2), (0.50, 0, 0), (0.81, -3, 2)], 1
    ):
        amount = np.clip((np.abs(depth - plane) - 0.18) / 0.09, 0, 1)[:, :, None]
        image = source * (1 - amount) + blurred * amount
        moved = cv.warpAffine(
            image,
            np.float32([[1, 0, dx], [0, 1, dy]]),
            (w, h),
            borderMode=cv.BORDER_REFLECT,
        )
        cv.imwrite(str(directory / f"focus{i}.png"), np.uint8(moved + 0.5))


if __name__ == "__main__":
    generate()
