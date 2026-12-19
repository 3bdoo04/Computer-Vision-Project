import argparse
import json
import sys
from pathlib import Path

import cv2 as cv
from inspection import inspect

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from portfolio.display import panel, read, write


def main():
    parser = argparse.ArgumentParser(
        description="Locate visual deviations from a reference PCB"
    )
    parser.add_argument("--reference", default="images/reference.png")
    parser.add_argument("--view", default="images/suspect.jpg")
    parser.add_argument("--threshold", type=int, default=44)
    parser.add_argument("--min-area", type=int, default=100)
    args = parser.parse_args()
    ref, view = read(args.reference), read(args.view)
    aligned, diff, regions, inliers = inspect(ref, view, args.threshold, args.min_area)
    write("aligned.png", aligned)
    heat = cv.applyColorMap(diff, cv.COLORMAP_INFERNO)
    write("difference.png", heat)
    for i, (x, y, w, h) in enumerate(regions, 1):
        cv.rectangle(aligned, (x - 7, y - 7), (x + w + 7, y + h + 7), (25, 45, 255), 5)
        cv.putText(
            aligned,
            f"#{i}",
            (x, max(26, y - 15)),
            cv.FONT_HERSHEY_DUPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv.LINE_AA,
        )
    write("inspection.png", aligned)
    Path("output/regions.json").write_text(json.dumps(regions) + "\n")
    panel(
        "19   /   Circuit board inspection",
        f"{inliers} RANSAC inliers    |    {len(regions)} regions for inspection",
        [
            ("Reference", ref),
            ("Incoming view", view),
            ("Aligned difference", heat),
            ("Inspection overlay", aligned),
        ],
        height=376,
    )


if __name__ == "__main__":
    main()
