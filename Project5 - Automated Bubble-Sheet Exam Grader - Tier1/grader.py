"""Optical mark recognition for the included ten-question form."""

import cv2 as cv
import numpy as np

SIZE = (640, 840)
MARKERS = np.float32([[40, 40], [600, 40], [600, 800], [40, 800]])
COLUMNS = (190, 290, 390, 490)
ROWS = range(198, 780, 60)
LETTERS = "ABCD"


def rectify(image):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    _, ink = cv.threshold(gray, 0, 255, cv.THRESH_BINARY_INV + cv.THRESH_OTSU)
    contours, _ = cv.findContours(ink, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)
    centers = []
    for c in contours:
        area = cv.contourArea(c)
        if not 0.0003 * gray.size < area < 0.012 * gray.size:
            continue
        quad = cv.approxPolyDP(c, 0.04 * cv.arcLength(c, True), True)
        if len(quad) != 4 or not cv.isContourConvex(quad):
            continue
        (_, _), (w, h), _ = cv.minAreaRect(c)
        if min(w, h) > 0.57 * max(w, h) and area > 0.67 * w * h:
            # Hollow bubble contours can approximate a square under perspective.
            # A registration marker has a dark interior throughout.
            vertices = quad.reshape(4, 2)
            center = vertices.mean(0)
            inner = (center + 0.8 * (vertices - center)).astype(int)
            mask = np.zeros_like(gray)
            cv.fillConvexPoly(mask, inner, 255)
            if cv.mean(gray, mask=mask)[0] < 70:
                centers.append(center)
    if len(centers) != 4:
        raise ValueError(f"Expected four square markers, found {len(centers)}")
    # Sort by angle around the centroid, then rotate to the upper left.
    centers = np.float32(centers)
    dx, dy = (centers - centers.mean(0)).T
    points = centers[np.argsort(np.arctan2(dy, dx))]
    points = np.roll(points, -points.sum(1).argmin(), axis=0)
    if cv.contourArea(points) < 0.22 * gray.size:
        raise ValueError("Move closer to the sheet")
    H = cv.getPerspectiveTransform(points, MARKERS)
    return cv.warpPerspective(image, H, SIZE, borderValue=(255, 255, 255))


def measure(ink, x, y):
    patch = ink[y - 23 : y + 24, x - 23 : x + 24]
    contours, _ = cv.findContours(patch, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    for c in sorted(contours, key=cv.contourArea, reverse=True):
        (u, v), r = cv.minEnclosingCircle(c)
        if (
            14 <= r <= 21
            and np.hypot(u - 23, v - 23) < 5
            and cv.contourArea(c) > 0.7 * np.pi * r * r
        ):
            yy, xx = np.indices(patch.shape)
            center = (xx - u) ** 2 + (yy - v) ** 2 <= 11**2
            return float(np.mean(patch[center] > 0))
    return None


def grade(image, key):
    if len(key) != len(ROWS) or set(key) - set(LETTERS):
        raise ValueError("Key must contain ten letters A-D")
    sheet = rectify(image)
    gray = cv.cvtColor(sheet, cv.COLOR_BGR2GRAY)
    ink = cv.adaptiveThreshold(
        gray, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY_INV, 71, 14
    )
    answers = []
    for y, correct in zip(ROWS, key):
        ratios = [measure(ink, x, y) for x in COLUMNS]
        strong = [i for i, v in enumerate(ratios) if v is not None and v >= 0.55]
        uncertain = any(v is None or 0.15 <= v < 0.55 for v in ratios)
        if uncertain or len(strong) > 1:
            answer = "review"
        elif not strong:
            answer = "blank"
        else:
            answer = LETTERS[strong[0]]
        answers.append(answer)
        color = (45, 149, 44) if answer == correct else (45, 55, 209)
        if answer == "review":
            color = (0, 128, 230)
        for i in strong:
            cv.circle(sheet, (COLUMNS[i], y), 21, color, 3, cv.LINE_AA)
        label = {"review": "CHECK", "blank": "BLANK"}.get(
            answer, "OK" if answer == correct else "KEY " + correct
        )
        cv.putText(
            sheet,
            label,
            (535, y + 6),
            cv.FONT_HERSHEY_DUPLEX,
            0.47,
            color,
            1,
            cv.LINE_AA,
        )
    return answers, sheet
