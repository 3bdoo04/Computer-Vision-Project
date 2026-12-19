"""Rebuild the printable template, synthetic captures and expected marks."""

import json
from pathlib import Path

import cv2 as cv
import numpy as np
from grader import COLUMNS, LETTERS, MARKERS, ROWS, SIZE

KEY = "BACDBCDABA"


def form(marks):
    sheet = np.full(SIZE[::-1] + (3,), 255, np.uint8)

    def label(text, x, y, scale=0.7):
        cv.putText(
            sheet,
            text,
            (x, y),
            cv.FONT_HERSHEY_DUPLEX,
            scale,
            (64, 47, 25),
            1,
            cv.LINE_AA,
        )

    for x, y in MARKERS.astype(int):
        cv.rectangle(sheet, (x - 17, y - 17), (x + 17, y + 17), (0, 0, 0), -1)
    label("CSE381    /    QUIZ   01", 90, 62, 1.04)
    label("Use dark ink. Fill one circle per row.", 92, 100, 0.63)
    for x, ch in zip(COLUMNS, LETTERS):
        label(ch, x - 8, 147, 0.8)
    for i, (y, mark) in enumerate(zip(ROWS, marks)):
        cv.line(sheet, (80, y - 30), (525, y - 30), (222, 222, 222), 1)
        label(f"{i+1:02}", 90, y + 8)
        for ch, x in zip(LETTERS, COLUMNS):
            cv.circle(sheet, (x, y), 16, (35, 35, 35), 2, cv.LINE_AA)
            if ch in mark:
                cv.circle(sheet, (x + 1, y - 1), 13, (28, 28, 28), -1, cv.LINE_AA)
            if mark == "partial" and ch == "D":
                cv.circle(sheet, (x, y), 6, (30, 30, 30), -1)
    return sheet


def generate():
    rng = np.random.default_rng(381)
    dest = Path("images")
    dest.mkdir(exist_ok=True)
    cv.imwrite(str(dest / "template.png"), form([""] * 10))
    expected = {}
    for i in range(12):
        marks = [
            c if rng.random() < 0.76 else rng.choice(list(LETTERS.replace(c, "")))
            for c in KEY
        ]
        if i % 4 == 0:
            marks[3] = "AC"
        if i % 4 == 1:
            marks[8] = ""
        if i % 4 == 2:
            marks[1] = "partial"
        points = np.float32([[90, 80], [735, 80], [735, 905], [90, 905]]) + rng.uniform(
            -55, 55, (4, 2)
        ).astype("float32")
        H = cv.getPerspectiveTransform(
            np.float32([[0, 0], [639, 0], [639, 839], [0, 839]]), points
        )
        photo = cv.warpPerspective(form(marks), H, (820, 990), borderValue=(78, 64, 48))
        light = np.linspace(rng.uniform(0.60, 0.92), 1, 820)[None, :, None]
        name = f"sheet{i+1:02}.jpg"
        cv.imwrite(
            str(dest / name), np.uint8(photo * light), [cv.IMWRITE_JPEG_QUALITY, 89]
        )
        expected[name] = ["review" if len(v) > 1 else v or "blank" for v in marks]
    (dest / "expected.json").write_text(json.dumps(expected, indent=2) + "\n")
    Path("key.txt").write_text(KEY + "\n")


if __name__ == "__main__":
    generate()
