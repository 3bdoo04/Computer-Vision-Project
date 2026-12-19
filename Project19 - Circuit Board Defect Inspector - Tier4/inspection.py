"""Register an inspection view and isolate localized appearance changes."""

import cv2 as cv
import numpy as np


def register(reference, view):
    sift = cv.SIFT_create()
    a, da = sift.detectAndCompute(cv.cvtColor(view, cv.COLOR_BGR2GRAY), None)
    b, db = sift.detectAndCompute(cv.cvtColor(reference, cv.COLOR_BGR2GRAY), None)
    if da is None or db is None or len(db) < 2:
        raise ValueError("Insufficient board texture")
    pairs = cv.BFMatcher().knnMatch(da, db, k=2)
    matches = [p for p, q in pairs if p.distance < 0.72 * q.distance]
    if len(matches) < 12:
        raise ValueError("Need 12 or more filtered feature matches")
    src = np.float32([a[p.queryIdx].pt for p in matches])
    dst = np.float32([b[p.trainIdx].pt for p in matches])
    H, inliers = cv.findHomography(src, dst, cv.RANSAC, 2.5)
    if H is None or inliers.sum() < max(12, 0.4 * len(matches)):
        raise ValueError("Poor match to reference board")
    h, w = reference.shape[:2]
    footprint = cv.warpPerspective(np.full(view.shape[:2], 255, np.uint8), H, (w, h))
    if np.mean(footprint == 255) < 0.95:
        raise ValueError("Show the complete board")
    return cv.warpPerspective(view, H, (w, h)), int(inliers.sum())


def inspect(reference, view, threshold=44, min_area=100):
    if not 0 < threshold < 255 or min_area <= 0:
        raise ValueError("Invalid detection thresholds")
    aligned, inliers = register(reference, view)

    def smooth(image):
        return cv.GaussianBlur(image.astype(np.float32), (5, 5), 1.1)

    a, b = smooth(reference), smooth(aligned)

    # A slowly varying gain reduces differences from uneven illumination.
    def field(im):
        gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
        return cv.blur(gray, (111, 111))

    gain = np.clip(field(a) / np.maximum(field(b), 1), 0.7, 1.4)
    difference = np.max(np.abs(a - b * gain[:, :, None]), axis=2)
    binary = np.uint8(difference > threshold) * 255
    binary[:6] = binary[-6:] = 0
    binary[:, :6] = binary[:, -6:] = 0
    clean = cv.morphologyEx(binary, cv.MORPH_OPEN, np.ones((3, 3), np.uint8))
    clean = cv.morphologyEx(clean, cv.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    _, _, stats, _ = cv.connectedComponentsWithStats(clean)
    regions = sorted(
        [list(map(int, row[:4])) for row in stats[1:] if row[4] >= min_area]
    )
    return aligned, np.clip(difference, 0, 255).astype(np.uint8), regions, inliers
