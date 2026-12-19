import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from grader import grade

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from portfolio.display import panel, read, write


def main():
    parser = argparse.ArgumentParser(description="Grade captures of the included form")
    parser.add_argument(
        "photos",
        nargs="*",
        default=sorted(Path("images").glob("sheet*.jpg")),
        type=Path,
    )
    parser.add_argument("--key", type=Path, default=Path("key.txt"))
    args = parser.parse_args()
    key = args.key.read_text().strip().upper()
    results = []
    hits = []
    for i, path in enumerate(args.photos, 1):
        image = read(path)
        answers, marked = grade(image, key)
        correct = [int(a == k) for a, k in zip(answers, key)]
        hits.append(correct)
        results.append([i, *answers, sum(correct), answers.count("review")])
        write(f"graded{i:02}.png", marked)
        if i == 1:
            example = [
                ("Capture 01", image),
                (f"Provisional score   {sum(correct)} / 10", marked),
            ]
    facility = np.mean(hits, axis=0)
    with open("output/scores.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(
            ["sheet", *[f"Q{i+1}" for i in range(len(key))], "score", "review"]
        )
        out.writerows(results)
    with open("output/items.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["question", "key", "facility"])
        out.writerows(
            (i + 1, k, round(v, 4)) for i, (k, v) in enumerate(zip(key, facility))
        )
    panel(
        "05   /   Bubble-sheet grader",
        f"{len(results)} sheets    |    mean {np.mean(hits)*10:.2f} / 10    |    {sum(row[-1] for row in results)} marks for review",
        example,
        height=620,
    )


if __name__ == "__main__":
    main()
