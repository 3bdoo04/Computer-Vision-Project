import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fusion import clipped, merge, tone_map

from portfolio.display import panel, read, write


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "images",
        nargs="*",
        default=["images/ev-3.png", "images/ev0.png", "images/ev3.png"],
    )
    parser.add_argument("--ev", type=float, nargs="+", default=[-3, 0, 3])
    args = parser.parse_args()
    images = [read(path) for path in args.images]
    hdr = merge(images, args.ev)
    out = tone_map(hdr)
    write("radiance.hdr", hdr)
    write("mapped.png", out)
    base = images[np.argmin(np.abs(args.ev))]
    panel(
        "10   /   Desert exposure fusion",
        f"White clipping    |    {clipped(base):.2%} in base exposure    |    {clipped(out):.2%} after fusion",
        [(f"{ev:+g} EV", im) for ev, im in zip(args.ev, images)]
        + [("Tone mapped", out)],
        height=305,
    )


if __name__ == "__main__":
    main()
