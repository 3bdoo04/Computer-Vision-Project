"""Locate and rectify one prominent convex sheet."""

import cv2 as cv
import numpy as np


def corners(image):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    edges = cv.Canny(cv.GaussianBlur(gray, (5, 5), 0), 35, 95)
    edges = cv.morphologyEx(edges, cv.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv.findContours(edges, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)
    for c in sorted(contours, key=cv.contourArea, reverse=True):
        if cv.contourArea(c) < gray.size * 0.10:
            break
        polygon = cv.approxPolyDP(c, 0.02 * cv.arcLength(c, True), True)
        if len(polygon) == 4 and cv.isContourConvex(polygon):
            p = polygon.reshape(4, 2).astype(np.float32)
            if cv.contourArea(p, oriented=True) < 0:
                p = p[::-1]
            return np.roll(p, -np.argmin(p.sum(1)), axis=0)
    raise ValueError(
        "No page detected. Include all four edges against a contrasting background."
    )


def rectify(image):
    p = corners(image)
    sides = np.linalg.norm(p - np.roll(p, -1, axis=0), axis=1)
    w, h = int(max(sides[::2])), int(max(sides[1::2]))
    target = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    matrix = cv.getPerspectiveTransform(p, target)
    return cv.warpPerspective(image, matrix, (w, h)), p
