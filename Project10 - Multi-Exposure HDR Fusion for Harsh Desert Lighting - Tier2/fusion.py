import cv2 as cv
import numpy as np


def merge(images, stops, gamma=2.2):
    """Estimate scene radiance from aligned frames, ignoring clipped channels."""
    if (
        not 3 <= len(images) <= 5
        or len(images) != len(stops)
        or len(set(stops)) != len(images)
    ):
        raise ValueError("Supply 3 to 5 frames with distinct matching EV offsets")
    if any(im.shape != images[0].shape for im in images):
        raise ValueError("Frames must be aligned and have identical dimensions")
    if not np.isfinite(stops).all() or np.max(np.abs(stops)) > 24:
        raise ValueError("Invalid stops")
    samples = np.stack(images).astype(np.float32) / 255
    weights = np.minimum(samples, 1 - samples) ** 2
    radiance = samples**gamma / np.exp2(np.float32(stops))[:, None, None, None]
    total = weights.sum(0)
    # Even the shortest exposure can saturate. Use its lower bound there.
    return np.divide(
        (radiance * weights).sum(0),
        total,
        out=radiance[np.argmin(stops)].copy(),
        where=total > 0,
    )


def tone_map(hdr):
    luminance = cv.cvtColor(hdr, cv.COLOR_BGR2GRAY)
    average = np.exp(np.log(luminance + 1e-6).mean())
    scaled = hdr * (0.35 / average)
    # Global Reinhard compression with a common luminance gain.
    display = scaled / (1 + cv.cvtColor(scaled, cv.COLOR_BGR2GRAY)[:, :, None])
    return np.uint8(255 * np.clip(display, 0, 1) ** (1 / 2.2) + 0.5)


def clipped(image):
    return np.mean(np.all(image >= 254, axis=2))
