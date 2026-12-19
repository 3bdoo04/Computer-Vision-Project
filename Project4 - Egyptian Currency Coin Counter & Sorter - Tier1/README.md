# Egyptian Currency Coin Counter & Sorter

CSE381 · Project 4 · Tier 1

This overhead counter estimates the value of Egyptian coins on a dark surface. It calibrates pixels per millimetre from a red square, blurs the image, detects Hough circles and refines each outer edge before assigning a denomination by diameter.

![Demo output for Egyptian Currency Coin Counter & Sorter](demo.jpg)

## Result

5 coins worth EGP 3.25 at 8 px/mm, with zero unknowns.

## How to run

Use Python 3.12 in a fresh virtual environment. Keep the repository intact for the shared `portfolio` utilities.

```bash
git clone --single-branch --branch main https://github.com/3bdoo04/Computer-Vision-Project.git
cd "Computer-Vision-Project/Project4 - Egyptian Currency Coin Counter & Sorter - Tier1"
python -m pip install -r requirements.txt
python main.py
```

Run `python main.py photo.jpg --reference 30` with a red square of side 30 mm. Keep the camera perpendicular to the surface and coins separate. See `output/sorted.png` and the printed count by denomination. Edit `VALUES` for a different issue. This calibration assumes 21, 23 and 25 mm for 25, 50 and 100 piastres. Detections at least 1 mm from every bin are excluded.

## Data and limitations

The original simulated scene has one 25-piastre disk, two 50-piastre disks and two pound disks. It tests scale and counting under controlled conditions. Real coins can differ in size, wear and reflectance.

## What I learned

The inner rim on the smallest disk attracted the Hough vote. Measuring the last strong radial intensity drop recovered its 21 mm diameter.

## Built with

Python 3.12 · OpenCV · NumPy · CSE381 Computer Vision, MSA University

[Portfolio](../README.md) · [MIT code license](../LICENSE) · Never commit API keys, passwords or personal data.
