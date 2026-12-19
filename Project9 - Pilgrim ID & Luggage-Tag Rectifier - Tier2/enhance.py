import cv2 as cv
import numpy as np


def correct(tag):
    # Estimate the illuminant from the brightest paper pixels in each channel.
    white = np.percentile(tag, 97, axis=(0, 1))
    neutral = np.clip(tag * (245 / np.maximum(white, 1)), 0, 255).astype("uint8")
    l, a, b = cv.split(cv.cvtColor(neutral, cv.COLOR_BGR2LAB))
    illumination = cv.GaussianBlur(
        cv.morphologyEx(l, cv.MORPH_CLOSE, np.ones((31, 31), np.uint8)), (0, 0), 12
    )
    levelled = cv.divide(l, np.maximum(illumination, 1), scale=235)
    enhanced = cv.createCLAHE(clipLimit=2, tileGridSize=(8, 8)).apply(levelled)
    return cv.cvtColor(cv.merge([enhanced, a, b]), cv.COLOR_LAB2BGR)


def spread(image):
    # Track the range of paper brightness, ignoring text in each vertical strip.
    values = [
        np.percentile(strip, 85)
        for strip in np.array_split(cv.cvtColor(image, cv.COLOR_BGR2GRAY), 12, axis=1)
    ]
    return np.ptp(values)
