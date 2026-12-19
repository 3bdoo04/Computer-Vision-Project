import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from enhance import correct, spread

from portfolio.display import panel, read, write
from portfolio.geometry import rectify


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", nargs="?", default="images/capture.jpg")
    args = parser.parse_args()
    image = read(args.image)
    tag, _ = rectify(image)
    clean = correct(tag)
    write("tag.png", clean)
    panel(
        "09   /   Luggage tag recovery",
        f"Paper brightness range    |    {spread(tag):.0f} to {spread(clean):.0f} gray levels",
        [("Mixed light", image), ("Rectified and corrected", clean)],
    )


if __name__ == "__main__":
    main()
