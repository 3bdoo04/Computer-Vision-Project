"""Translation alignment and spatially weighted Laplacian pyramid fusion."""

import cv2 as cv
import numpy as np


def gray(image):
    return cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype(np.float32)


def align(images):
    if len(images) < 2 or any(im.shape != images[0].shape for im in images):
        raise ValueError("Use at least two frames of identical dimensions")
    h, w = images[0].shape[:2]
    if min(h, w) < 64:
        raise ValueError("Frames must be at least 64 px on each side")
    anchor = gray(images[len(images) // 2])
    window = cv.createHanningWindow((w, h), cv.CV_32F)
    frames = []
    offsets = []
    for i, im in enumerate(images):
        dx = dy = 0.0
        if i != len(images) // 2:
            (dx, dy), response = cv.phaseCorrelate(gray(im), anchor.copy(), window)
            if response < 0.06 or abs(dx) > 0.1 * w or abs(dy) > 0.1 * h:
                raise ValueError(
                    "Low alignment confidence. Use overlapping tripod shots."
                )
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        frames.append(cv.warpAffine(im, M, (w, h), borderMode=cv.BORDER_REFLECT))
        offsets.append((dx, dy))
    return frames, offsets


def sharpness(image):
    smoothed = cv.GaussianBlur(gray(image), (3, 3), 0.65)
    high = cv.Laplacian(smoothed, cv.CV_32F)
    return cv.GaussianBlur(high**2, (0, 0), 5)


def expand(image, shape):
    return cv.pyrUp(image, dstsize=(shape[1], shape[0]))


def fuse(frames):
    scores = np.stack([sharpness(im) for im in frames])
    weights = (scores + 1) ** 2
    weights /= weights.sum(axis=0)
    # Blend high-frequency detail locally and low frequencies over wider areas.
    levels = 4
    merged = [0.0] * (levels + 1)
    for frame, weight in zip(frames, weights):
        current = frame.astype(np.float32)
        for level in range(levels):
            down = cv.pyrDown(current)
            band = current - expand(down, current.shape)
            merged[level] += band * weight[:, :, None]
            current, weight = down, cv.pyrDown(weight)
        merged[-1] += current * weight[:, :, None]
    result = merged[-1]
    for band in reversed(merged[:-1]):
        result = expand(result, band.shape) + band
    selected = np.uint8(weights.argmax(axis=0) * 255 / (len(frames) - 1))
    return np.uint8(np.clip(result + 0.5, 0, 255)), cv.applyColorMap(
        selected, cv.COLORMAP_TURBO
    )
