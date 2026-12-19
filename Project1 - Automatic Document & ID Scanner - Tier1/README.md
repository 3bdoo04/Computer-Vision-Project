# Automatic Document & ID Scanner

CSE381 · Project 1 · Tier 1

A tilted phone photo can make printed notes hard to read. This scanner finds an isolated page with Canny edges and a convex four-corner contour, maps it to a rectangle with a homography, then applies adaptive Gaussian thresholding to separate ink from paper.

![Demo output for Automatic Document & ID Scanner](demo.jpg)

## Result

635 × 725 px scan with 7.7% ink on the bundled example.

## How to run

Use Python 3.12 in a fresh virtual environment. Keep the repository intact for the shared `portfolio` utilities.

```bash
git clone --single-branch --branch main https://github.com/3bdoo04/Computer-Vision-Project.git
cd "Computer-Vision-Project/Project1 - Automatic Document & ID Scanner - Tier1"
python -m pip install -r requirements.txt
python main.py
```

Run `python main.py page.jpg` to save `output/scan.png`. Include all four edges, keep the top edge roughly horizontal and use a contrasting surface. The largest visible quadrilateral wins. Output dimensions follow projected edge lengths, so scale is approximate.

## Data and limitations

The input is a simulated optics worksheet with perspective and a brightness gradient. The root test suite also checks corner localization on 36 generated poses under varied lighting. These checks do not measure performance on real phone captures.

## What I learned

Local thresholding preserves the faint lens diagram across the gradient. A clipped corner still prevents a reliable warp, even with high contrast.

## Built with

Python 3.12 · OpenCV · NumPy · CSE381 Computer Vision, MSA University

[Portfolio](../README.md) · [MIT code license](../LICENSE) · Never commit API keys, passwords or personal data.
