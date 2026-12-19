"""AHCD CSV pixels are flattened column-first. Keep detached dots."""

from zipfile import ZipFile

import cv2 as cv
import numpy as np

from portfolio.transfer import download


def segment(image):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    if np.median(gray) > 127:
        gray = 255 - gray
    _, mask = cv.threshold(gray, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
    _, labels, stats, _ = cv.connectedComponentsWithStats(mask)
    valid = np.flatnonzero(stats[1:, cv.CC_STAT_AREA] >= 2) + 1
    if not len(valid):
        raise ValueError("No visible character")
    ink = np.isin(labels, valid).astype(np.uint8) * 255
    x, y, w, h = cv.boundingRect(ink)
    side = max(w, h) + max(4, max(w, h) // 4)
    canvas = np.zeros((side, side), np.uint8)
    left, top = (side - w) // 2, (side - h) // 2
    canvas[top : top + h, left : left + w] = ink[y : y + h, x : x + w]
    return cv.cvtColor(cv.resize(canvas, (64, 64)), cv.COLOR_GRAY2BGR)


def load():
    path = download(
        "ahcd.zip",
        "https://www.kaggle.com/api/v1/datasets/download/mloey1/ahcd1",
        "d658730d82932ed04db10f086ffffde635ac3c0decf3ee238251c4577d59640c",
    )
    with ZipFile(path) as archive:

        def split(name):
            def read(kind):
                member = next(p for p in archive.namelist() if f"csv{name}{kind}" in p)
                return np.loadtxt(archive.open(member), delimiter=",", dtype=np.uint8)

            images = read("Images").reshape(-1, 32, 32).transpose(0, 2, 1)
            # Training row 6050 (zero-based) is completely blank. Keep all test rows.
            keep = images.any(axis=(1, 2))
            if name == "Test":
                assert keep.all()
            return [
                segment(cv.cvtColor(a, cv.COLOR_GRAY2BGR)) for a in images[keep]
            ], read("Label")[keep].astype(int) - 1

        return split("Train"), split("Test")
