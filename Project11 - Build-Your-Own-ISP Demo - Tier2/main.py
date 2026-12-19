import sys
from pathlib import Path

import cv2 as cv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from isp import stages

from portfolio.display import panel, write


def main():
    files = sorted(Path("images").glob("*.png"))
    for path in files:
        steps = stages(cv.imread(str(path), cv.IMREAD_UNCHANGED))
        rendered = [
            (k, cv.cvtColor(v, cv.COLOR_RGB2BGR) if v.ndim == 3 else v)
            for k, v in steps.items()
        ]
        write(path.name, rendered[-1][1])
        if path.stem == "coffee":
            panel(
                "11   /   Image signal processor",
                f"{len(files)} RGGB samples    |    16-bit input    |    5 stages    |    gamma 2.2",
                rendered
                + [("Mosaic detail (64 px)", rendered[0][1][160:224, 230:294])],
                columns=3,
                height=245,
            )


if __name__ == "__main__":
    main()
