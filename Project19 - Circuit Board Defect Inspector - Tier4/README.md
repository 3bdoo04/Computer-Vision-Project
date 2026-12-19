# Circuit Board Defect Inspector

CSE381 · Original extension 19 · Tier 4

This inspector compares an assembled circuit board with a known-good reference so a reviewer can quickly locate missing parts and surface changes. SIFT descriptors, a ratio test and RANSAC estimate the camera homography. After compensating for uneven illumination, the inspector cleans a thresholded color difference with morphology and groups changed pixels into bounding boxes.

![Circuit Board Defect Inspector demo output](demo.jpg)

## Result

Detected all 3 planted changes on a synthetic board, with 0 alerts on the unchanged control.

## How to run

Use an activated Python 3.12 virtual environment. Keep the shared `portfolio/` display utilities in the repository root.

```bash
git clone --single-branch --branch main https://github.com/3bdoo04/Computer-Vision-Project.git
cd "Computer-Vision-Project/Project19 - Circuit Board Defect Inspector - Tier4"
python -m pip install -r requirements.txt
python main.py
```

## Inspect a board

Run `python main.py --reference images/reference.png --view images/control.jpg` to check the negative control. Substitute a sharp reference and an inspection photo of the same board for your own comparison. Keep the entire board visible and use diffuse lighting. The board should occupy a similar area in both views.

- `output/aligned.png` shows the second view warped into reference coordinates.
- `output/difference.png` highlights the largest channel difference at each pixel.
- `output/inspection.png` numbers the regions in `output/regions.json`. Each box is [left, top, width, height] in reference pixels.

Adjust `--threshold 44` for the minimum color change and `--min-area 100` for the minimum connected area in pixels. Check the control after any change.

## Data and limits

`python samples.py` draws a fictional board, removes two components and adds one bright patch. It applies the same perspective shift and brightness gradient to the control and suspect views. Every detected box has intersection over union above 0.80 against the [expected boxes](images/faults.json). The test uses one design. Repetitive layouts, glare and tall components can create false alerts. Electrical faults without a visible change remain undetectable.

## What I learned

Even a small camera displacement makes unchanged traces appear different. Alignment reduced those errors, and a closing operation joined the two visible ends of a single missing component.

## Built with

Python 3.12 · OpenCV · NumPy · CSE381 Computer Vision, MSA University

[Portfolio](../README.md) · [MIT code license](../LICENSE) · Never commit API keys, passwords or personal data.
