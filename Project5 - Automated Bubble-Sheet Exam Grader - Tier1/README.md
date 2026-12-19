# Automated Bubble-Sheet Exam Grader

CSE381 · Catalog project 5 · Tier 1

This grader reads ten multiple-choice answers per sheet and reports which questions a class found hardest. It locates four solid square markers, corrects perspective with a homography and applies adaptive thresholding. Bubble contours locate the answer centers, where the fraction of dark pixels distinguishes filled, partial and empty marks.

![Automated Bubble-Sheet Exam Grader demo output](demo.jpg)

## Result

All 120 responses on 12 simulated sheets matched the expected labels, including 6 flagged for review and 3 blanks.

## How to run

Use an activated Python 3.12 virtual environment. Keep the shared `portfolio/` display utilities in the repository root.

```bash
git clone --single-branch --branch main https://github.com/3bdoo04/Computer-Vision-Project.git
cd "Computer-Vision-Project/Project5 - Automated Bubble-Sheet Exam Grader - Tier1"
python -m pip install -r requirements.txt
python main.py
```

## Grade a quiz

1. Print [the template](images/template.png) without cropping. Fill one bubble per row using dark ink. Photograph it upright with all four markers visible and a plain background.
2. Put ten letters A–D on one line in a key file. Try `python main.py images/sheet01.jpg images/sheet02.jpg --key key.txt` or substitute your scans.
3. Match each row in `output/scores.csv` to the input order. Inspect `output/graded01.png` and subsequent numbered overlays before accepting scores. The example batch averages 7.58/10.

Green marks are correct, red marks show errors, and orange marks indicate review. A center fill of at least 55% counts as a selection. Intermediate fill from 15% to below 55%, missing contours and multiple selections trigger review. Blank and unresolved answers provisionally earn zero. In `output/items.csv`, facility is the fraction of all sheets answering an item correctly. Question 9 has the lowest facility in the demo at 50%.

## Data and limits

`python samples.py` regenerates the template, default key and 12 simulated captures with perspective changes, light gradients and intentional marking errors. The tests compare the CSV rows with [expected labels](images/expected.json). These controlled examples do not establish accuracy on handwritten forms. Use only this layout and review any faint pencil marks manually.

## What I learned

A round outline can approximate a quadrilateral after projection. Checking the darkness inside each candidate prevented a bubble from replacing a corner marker.

## Built with

Python 3.12 · OpenCV · NumPy · CSE381 Computer Vision, MSA University

[Portfolio](../README.md) · [MIT code license](../LICENSE) · Never commit API keys, passwords or personal data.
