"""Balanced, reproducible subset of the PlantVillage potato collection."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import unquote

import cv2 as cv
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

from portfolio.transfer import download

NAMES = ["Early_blight", "Late_blight", "healthy"]


def load():
    def get(line):
        label, url, digest = line.split("\t")
        path = download(unquote(url.split("/")[-1]), url, digest)
        return cv.imread(str(path)), NAMES.index(label)

    with ThreadPoolExecutor(5) as pool:
        images, y = zip(*pool.map(get, Path("samples.tsv").read_text().splitlines()))
    train, test, a, b = train_test_split(
        images, y, test_size=0.25, random_state=381, stratify=y
    )
    return (train, a), (test, b)


def describe(image):
    hsv = cv.cvtColor(image, cv.COLOR_BGR2HSV)
    hist = cv.calcHist([hsv], [0, 1], None, [12, 8], [0, 180, 0, 256])
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    texture = np.histogram(
        np.abs(cv.Laplacian(gray, cv.CV_32F)), bins=16, range=(0, 256)
    )[0]
    return np.r_[hist.ravel() / hist.sum(), texture / texture.sum()]


def baseline(images, y, test, truth):
    knn = KNeighborsClassifier(5).fit([describe(im) for im in images], y)
    return knn.score([describe(im) for im in test], truth)
