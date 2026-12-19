"""Draw a fictional controller board and a second capture with known faults."""

import json
from pathlib import Path

import cv2 as cv
import numpy as np


def board():
    rng = np.random.default_rng(19)
    image = np.full((640, 960, 3), (73, 86, 19), np.uint8)
    gold = (78, 186, 239)
    silk = (210, 240, 229)
    chip = (40, 37, 30)

    def rect(x, y, w, h, color):
        cv.rectangle(image, (x, y), (x + w - 1, y + h - 1), color, -1)

    def label(s, x, y, size=0.49):
        cv.putText(image, s, (x, y), cv.FONT_HERSHEY_DUPLEX, size, silk, 1, cv.LINE_AA)

    for _ in range(105):
        x, y = rng.integers((0, 0), (960, 640))
        step = rng.integers(-110, 110)
        end = (x + step, y + step)
        path = np.int32([[x, y], end, [x + step, y + step + 100]])
        cv.polylines(image, [path], False, (96, 129, 31), 3, cv.LINE_AA)
        cv.circle(image, (x, y), 5, gold, 2, cv.LINE_AA)
    for x in (38, 922):
        for y in (38, 602):
            cv.circle(image, (x, y), 22, gold, -1, cv.LINE_AA)
            cv.circle(image, (x, y), 14, chip, -1, cv.LINE_AA)
    label("NILE   /   SENSOR CONTROL", 90, 57, 0.95)
    label("REV  03     3V3     J4", 650, 50, 0.68)
    for i in range(30):
        x = 110 + 25 * i
        rect(x, 567, 18, 55, gold)
        cv.circle(image, (x + 9, 580), 5, chip, -1)
    for i, (x, y) in enumerate(
        [(114, 152), (419, 152), (714, 152), (114, 392), (419, 392), (714, 392)]
    ):
        for dx in (-19, 112):
            for dy in range(5, 100, 12):
                rect(x + dx, y + dy, 19, 6, (184, 195, 198))
        rect(x, y, 112, 104, chip)
        cv.circle(image, (x + 12, y + 12), 4, silk, -1)
        label(f"IC 0{i+1}", x + 17, y + 45, 0.63)
        label(str(7431 + i * 105), x + 17, y + 77)
        for j in range(3):
            a, b = x + 168, y + 40 * j
            rect(a, b, 56, 20, (198, 198, 188))
            rect(a + 10, b, 36, 20, (55, 51, 44))
            label(f"{i+1}0{j}", a + 13, b + 15, 0.37)
        for j in range(4):
            a, b = x + j * 34, y - 42
            rect(a, b, 18, 28, gold)
            rect(a, b + 6, 18, 16, (100, 145, 185))
    label("POWER    +    -", 55, 306, 0.66)
    label("CLK    DATA    GND", 362, 306, 0.66)
    label("STATUS    R1", 716, 306, 0.66)
    return image


def generate():
    dest = Path("images")
    dest.mkdir(exist_ok=True)
    reference = board()
    cv.imwrite(str(dest / "reference.png"), reference)
    sample = reference.copy()
    # Coordinates in the reference image, exclusively used to evaluate detection.
    faults = [[282, 192, 56, 20], [449, 182, 47, 51], [882, 472, 56, 20]]
    for box, color in zip(faults, [(73, 86, 19), (195, 199, 208), (73, 86, 19)]):
        x, y, w, h = box
        sample[y : y + h, x : x + w] = color
    H = cv.getPerspectiveTransform(
        np.float32([[0, 0], [959, 0], [959, 639], [0, 639]]),
        np.float32([[15, 29], [977, 4], [996, 648], [31, 680]]),
    )
    for name, im in [("suspect", sample), ("control", reference)]:
        view = cv.warpPerspective(im, H, (1010, 692))
        factor = np.linspace(0.84, 1.04, 1010)[None, :, None]
        cv.imwrite(
            str(dest / (name + ".jpg")), np.uint8(np.clip(view * factor, 0, 255))
        )
    (dest / "faults.json").write_text(json.dumps(faults) + "\n")


if __name__ == "__main__":
    generate()
