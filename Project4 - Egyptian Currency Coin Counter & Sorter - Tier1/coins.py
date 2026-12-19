"""Measure circular objects using a red calibration square in the coin plane."""

import cv2 as cv
import numpy as np

VALUES = {21: 25, 23: 50, 25: 100}  # diameter in mm -> piastres


def calibrate(image, reference):
    if reference <= 0:
        raise ValueError("Reference size must be positive")
    hsv = cv.cvtColor(image, cv.COLOR_BGR2HSV)
    red = cv.inRange(hsv, (0, 130, 90), (10, 255, 255)) | cv.inRange(
        hsv, (170, 130, 90), (179, 255, 255)
    )
    contours, _ = cv.findContours(red, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    for contour in sorted(contours, key=cv.contourArea, reverse=True):
        rect = cv.minAreaRect(contour)
        w, h = rect[1]
        if (
            min(w, h) > 20
            and 0.9 < w / h < 1.1
            and cv.contourArea(contour) > 0.9 * w * h
        ):
            return (w + h + 2) / (2 * reference), cv.boxPoints(rect).astype(int)
    raise ValueError("Include a solid red square beside the coins.")


def outer_radius(gray, x, y, r, scale):
    # A raised inner rim can win the Hough vote. Look for the outer
    # light-to-dark boundary across many radii on a matte dark surface.
    theta = np.linspace(0, 2 * np.pi, 96, endpoint=False)
    radii = np.arange(max(1, r - int(2 * scale)), r + int(2 * scale) + 1)
    xx = x + radii[:, None] * np.cos(theta)
    yy = y + radii[:, None] * np.sin(theta)
    profile = cv.remap(
        gray, xx.astype("float32"), yy.astype("float32"), cv.INTER_LINEAR
    )
    contrast = -np.diff(np.median(profile, axis=1))
    strong = np.flatnonzero(contrast > max(8, 0.45 * contrast.max()))
    return int(radii[strong[-1]]) if len(strong) else r


def count(image, reference):
    scale, box = calibrate(image, reference)
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    cv.fillConvexPoly(gray, box, 0)
    blurred = cv.GaussianBlur(gray, (7, 7), 1.6)
    circles = cv.HoughCircles(
        blurred,
        cv.HOUGH_GRADIENT,
        dp=1,
        minDist=18 * scale,
        param1=85,
        param2=32,
        minRadius=int(9 * scale),
        maxRadius=int(14 * scale),
    )
    results = []
    if circles is not None:
        for x, y, r in np.rint(circles[0]).astype(int):
            r = outer_radius(gray, x, y, r, scale)
            diameter = r * 2 / scale
            nearest = min(VALUES, key=lambda d: abs(d - diameter))
            value = VALUES[nearest] if abs(nearest - diameter) < 1 else 0
            results.append((x, y, r, diameter, value))
    return results, scale
