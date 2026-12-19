# Landmark & Campus Panorama Stitcher

CSE381 · Project 3 · Tier 1

This stitcher builds a wide landmark view from three or more ordered photos. SIFT descriptors, a 0.75 ratio test and RANSAC identify matching points. Mapping each view to the middle camera and feathering overlapping pixels reduces visible seams.

![Demo output for Landmark & Campus Panorama Stitcher](demo.jpg)

## Result

4,204 of 4,224 matches were RANSAC inliers across two pairs, yielding a 1,980 × 742 px panorama.

## How to run

Use Python 3.12 in a fresh virtual environment. Keep the repository intact for the shared `portfolio` utilities.

```bash
git clone --single-branch --branch main https://github.com/3bdoo04/Computer-Vision-Project.git
cd "Computer-Vision-Project/Project3 - Landmark & Campus Panorama Stitcher - Tier1"
python -m pip install -r requirements.txt
python main.py
```

Run `python main.py left.jpg center.jpg right.jpg` to save `output/panorama.jpg`. Add more paths in sweep order. Keep about 40% overlap and rotate around one viewpoint. Parallax, repeated structures and moving subjects can create ghosts.

## Data and limitations

Three overlapping crops of one photograph simulate a sweep with 40% overlap. Their simple translation explains the high inlier rate. Source for the inputs and result panel: [All Gizah Pyramids](https://commons.wikimedia.org/wiki/File:All_Gizah_Pyramids.jpg), Ricardo Liberato. Crops and derived views are shared under [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/).

## What I learned

The pairwise match counts expose weak overlaps before blending. Feathering smooths a seam but cannot correct a bad homography.

## Built with

Python 3.12 · OpenCV · NumPy · CSE381 Computer Vision, MSA University

[Portfolio](../README.md) · [MIT code license](../LICENSE) · Never commit API keys, passwords or personal data.
