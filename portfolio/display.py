"""Compact result panels for headless runs."""

from pathlib import Path

import cv2 as cv
import numpy as np


def read(path):
    image = cv.imread(str(path))
    if image is None:
        raise ValueError(f"Cannot read {path}")
    return image


def write(name, image):
    Path("output").mkdir(exist_ok=True)
    if not cv.imwrite("output/" + name, image):
        raise OSError(name)


def panel(title, metric, items, columns=2, height=340):
    width = 1200
    cell = (width - 48) // columns
    rows = (len(items) + columns - 1) // columns
    canvas = np.full((135 + rows * (height + 60), width, 3), (36, 28, 19), np.uint8)

    def label(text, x, y, size, color=(245, 245, 245)):
        cv.putText(
            canvas, text, (x, y), cv.FONT_HERSHEY_DUPLEX, size, color, 1, cv.LINE_AA
        )

    label(title, 36, 53, 1.15)
    label(metric, 36, 93, 0.72, (174, 225, 89))
    for i, (caption, im) in enumerate(items):
        if im.ndim == 2:
            im = cv.cvtColor(im, cv.COLOR_GRAY2BGR)
        h, w = im.shape[:2]
        s = min((cell - 24) / w, height / h)
        tile = cv.resize(
            im,
            (int(s * w), int(s * h)),
            interpolation=cv.INTER_AREA if s < 1 else cv.INTER_LINEAR,
        )
        left = 24 + i % columns * cell
        top = 120 + i // columns * (height + 60)
        y = top + (height - len(tile)) // 2
        x = left + (cell - tile.shape[1]) // 2
        canvas[y : y + len(tile), x : x + tile.shape[1]] = tile
        label(caption, left + 12, top + height + 30, 0.62)
    write("demo.jpg", canvas)
    print(metric)
