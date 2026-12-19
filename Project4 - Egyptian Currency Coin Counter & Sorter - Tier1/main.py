import argparse
import sys
from pathlib import Path

import cv2 as cv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from collections import Counter

from coins import count

from portfolio.display import panel, read, write


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", nargs="?", default="images/coins.png")
    parser.add_argument(
        "--reference", type=float, default=30, help="red square side in mm"
    )
    args = parser.parse_args()
    image = read(args.image)
    found, scale = count(image, args.reference)
    annotated = image.copy()
    totals = Counter()
    for x, y, r, d, v in found:
        totals[v] += 1
        label = f"{v} pt" if v else "unknown"
        print(f"{d:.2f} mm -> {label}")
        cv.circle(annotated, (x, y), r, (107, 225, 80), 4)
        cv.putText(
            annotated,
            label,
            (x - 46, y + r + 31),
            cv.FONT_HERSHEY_DUPLEX,
            0.78,
            (255, 255, 255),
            2,
            cv.LINE_AA,
        )
    total = sum(v * n for v, n in totals.items())
    print("Counts in piastres", dict(totals))
    write("sorted.png", annotated)
    panel(
        "04   /   Egyptian coin sorter",
        f"{scale:.2f} px/mm    |    {len(found)} circles    |    {totals[0]} unknown    |    EGP {total/100:.2f}",
        [("Reference and coins", image), ("Measured denominations", annotated)],
        height=400,
    )


if __name__ == "__main__":
    main()
