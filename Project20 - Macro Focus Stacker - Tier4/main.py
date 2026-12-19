import argparse
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
from stack import align, fuse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from portfolio.display import panel, read, write


def main():
    parser = argparse.ArgumentParser(description="Merge a tripod focus bracket")
    parser.add_argument("photos", nargs="*")
    parser.add_argument(
        "--reference", help="Optional all-in-focus image aligned to middle frame"
    )
    args = parser.parse_args()
    if not args.photos:
        args.photos = sorted(Path("images").glob("focus*.png"))
        if not args.reference:
            args.reference = "images/reference.png"
    frames, offsets = align([read(p) for p in args.photos])
    result, selection = fuse(frames)
    print("Corrections in pixels", np.round(offsets, 2).tolist())
    metric = f"{len(frames)} frames    |    5 pyramid levels"
    if args.reference:
        ref = read(args.reference)
        if ref.shape != result.shape:
            raise ValueError("Reference has different dimensions")
        # Ignore reflected pixels at the border when scoring alignment.
        px, py = np.ceil(np.abs(offsets).max(axis=0)).astype(int) + 1

        def psnr(im):
            return cv.PSNR(ref[py:-py, px:-px], im[py:-py, px:-px])

        metric = f"PSNR    |    best input {max(map(psnr,frames)):.2f} dB    |    stack {psnr(result):.2f} dB"
    write("stack.png", result)
    write("focus-map.png", selection)
    panel(
        "20   /   Macro focus stacking",
        metric,
        [
            ("First focal plane", frames[0]),
            ("Last focal plane", frames[-1]),
            ("Dominant frame (cool to warm)", selection),
            ("Multi-focus composite", result),
        ],
        height=370,
    )


if __name__ == "__main__":
    main()
