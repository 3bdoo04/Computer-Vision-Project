import cv2 as cv
import numpy as np


def match(source, target):
    a, da = source
    b, db = target
    if da is None or db is None or len(db) < 2:
        raise ValueError("Not enough texture")
    pairs = cv.BFMatcher().knnMatch(da, db, k=2)
    matches = [m for m, n in pairs if m.distance < 0.75 * n.distance]
    if len(matches) < 8:
        raise ValueError("Need at least 8 reliable matches between adjacent views")
    p = np.float32([a[m.queryIdx].pt for m in matches])
    q = np.float32([b[m.trainIdx].pt for m in matches])
    matrix, mask = cv.findHomography(p, q, cv.RANSAC, 3)
    if matrix is None or mask.sum() < 8:
        raise ValueError("Unreliable alignment")
    return matrix, int(mask.sum()), len(matches)


def stitch(images):
    if len(images) < 3:
        raise ValueError("Supply at least three overlapping views in order")
    sift = cv.SIFT_create()
    features = [
        sift.detectAndCompute(cv.cvtColor(im, cv.COLOR_BGR2GRAY), None) for im in images
    ]
    transforms = [np.eye(3)]
    stats = []
    for i in range(1, len(images)):
        H, good, total = match(features[i], features[i - 1])
        transforms.append(transforms[-1] @ H)
        stats.append((good, total))
    # Anchor in the middle image to limit accumulated perspective distortion.
    anchor = np.linalg.inv(transforms[len(images) // 2])
    transforms = [anchor @ H for H in transforms]
    bounds = []
    for im, H in zip(images, transforms):
        h, w = im.shape[:2]
        bounds.extend(
            cv.perspectiveTransform(np.float32([[[0, 0], [w, 0], [w, h], [0, h]]]), H)[
                0
            ]
        )
    x, y = np.floor(np.min(bounds, axis=0))
    W, H = np.ceil(np.max(bounds, axis=0) - [x, y]).astype(int)
    if not (0 < W < 30000 and 0 < H < 30000 and W * H < 50000000):
        raise ValueError("Implausible canvas size")
    offset = np.array([[1, 0, -x], [0, 1, -y], [0, 0, 1]])
    result = np.zeros((H, W, 3), np.float32)
    weights = np.zeros((H, W), np.float32)
    for im, matrix in zip(images, transforms):
        mask = np.pad(np.ones(im.shape[:2], np.uint8), 1)
        feather = cv.distanceTransform(mask, cv.DIST_L2, 3)[1:-1, 1:-1]
        # warpPerspective uses inverse mapping. Warp premultiplied colors.
        result += cv.warpPerspective(im * feather[:, :, None], offset @ matrix, (W, H))
        weights += cv.warpPerspective(feather, offset @ matrix, (W, H))
    return (
        np.clip(result / np.maximum(weights[:, :, None], 1e-6), 0, 255).astype(
            np.uint8
        ),
        stats,
    )
