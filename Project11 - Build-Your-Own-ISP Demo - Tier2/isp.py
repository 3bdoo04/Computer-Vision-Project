"""Linear RGGB pipeline with a normalized black level."""

import cv2 as cv
import numpy as np


def stages(raw, black=4096 / 65535, red=1 / 0.65, blue=1 / 0.55, gamma=2.2):
    if (
        raw is None
        or raw.ndim != 2
        or raw.dtype not in (np.uint8, np.uint16)
        or min(raw.shape) < 4
    ):
        raise ValueError(
            "Choose an 8- or 16-bit, single-channel RGGB PNG at least 4 x 4."
        )
    if not 0 <= black < 1 or min(gamma, red, blue) <= 0:
        raise ValueError("Invalid controls")
    normalized = raw.astype(np.float32) / np.iinfo(raw.dtype).max
    linear = np.clip((normalized - black) / (1 - black), 0, 1)
    rgb = cv.cvtColor(np.uint16(linear * 65535 + 0.5), cv.COLOR_BayerRGGB2RGB) / 65535.0
    balanced = np.clip(rgb * [red, 1, blue], 0, 1)
    values = [normalized, linear, rgb, balanced, balanced ** (1 / gamma)]
    names = ["Sensor mosaic", "Black level", "Demosaic", "White balance", "Gamma"]
    return {name: np.uint8(a * 255 + 0.5) for name, a in zip(names, values)}
