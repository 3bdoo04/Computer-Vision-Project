# Macro Focus Stacker

CSE381 · Original extension 20 · Tier 4

Close-up lenses often leave only a narrow band of the subject in focus. This stacker combines differently focused shots into one detailed photograph. Phase correlation corrects translations, local Laplacian energy estimates sharpness, and a five-level pyramid blends each frequency band with spatially varying weights.

![Macro Focus Stacker demo output](demo.jpg)

## Result

On a simulated focus bracket, PSNR rose from 27.67 dB for the best aligned input to 49.34 dB for the composite.

## How to run

Use an activated Python 3.12 virtual environment. Keep the shared `portfolio/` display utilities in the repository root.

```bash
git clone --single-branch --branch main https://github.com/3bdoo04/Computer-Vision-Project.git
cd "Computer-Vision-Project/Project20 - Macro Focus Stacker - Tier4"
python -m pip install -r requirements.txt
python main.py
```

## Stack your own photos

Run `python main.py near.png middle.png far.png` with at least two equal-sized images. Keep the subject still, lock exposure and move focus progressively. The middle frame defines the output coordinates. Translation correction handles small shifts. Zoom changes, focus breathing, rotation and moving objects may cause double edges.

Open `output/stack.png` for the result and `output/focus-map.png` for the dominant frame at each pixel. Cool colors represent earlier frames and warm colors represent later frames. The composite uses continuous weights, so several frames can contribute at a boundary.

## Data and evaluation

The [Coffee photograph](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.coffee) by Rachel Michetti is CC0, courtesy of Pikolo Espresso Bar via scikit-image. `python samples.py` recreates three focus bands with simulated defocus and small translations from [the original](images/reference.png).

The reference is used for scoring only during the demo. Peak signal-to-noise ratio (PSNR) compares pixel reconstruction with this sharp source, excluding the reflected border. Higher values mean smaller errors. With custom photos the program reports PSNR only when you supply `--reference sharp.png` aligned to the middle image. The controlled score does not predict performance on a real lens.

## What I learned

Hard switches between sharp regions can introduce seams. A multiscale blend preserves small details while averaging changes in brightness over wider regions.

## Built with

Python 3.12 · OpenCV · NumPy · CSE381 Computer Vision, MSA University

[Portfolio](../README.md) · [MIT code license](../LICENSE) · Never commit API keys, passwords or personal data.
