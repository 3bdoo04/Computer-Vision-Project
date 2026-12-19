# Build-Your-Own-ISP Demo

CSE381 · Project 11 · Tier 2

An interactive image signal processor shows how a camera turns one measurement per pixel into a color image. Compare the sensor mosaic with black-level subtraction, RGGB demosaicing, white balance and gamma correction. Adjust channel gains to see how processing changes color.

![Demo output for Build-Your-Own-ISP Demo](demo.jpg)

## Result

Three 16-bit RGGB examples render through five selectable views, including the sensor input.

## How to run

Use Python 3.12 in a fresh virtual environment. Keep the repository intact for the shared `portfolio` utilities.

```bash
git clone --single-branch --branch main https://github.com/3bdoo04/Computer-Vision-Project.git
cd "Computer-Vision-Project/Project11 - Build-Your-Own-ISP Demo - Tier2"
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Select a sample or upload an 8- or 16-bit single-channel RGGB PNG. Adjust the black level, gains and gamma, then download the rendered PNG. Proprietary camera RAW containers need conversion first. Run `python main.py` for the headless batch demo in `output/`.

![Streamlit interface with the Chelsea sample](app.png)

## Data and limitations

The simulated mosaics use inverse gamma, attenuated red and blue, RGGB sampling and a 4,096-count offset. [scikit-image samples](https://scikit-image.org/docs/stable/api/skimage.data.html) include Chelsea by Stefan van der Walt and Coffee by Rachel Michetti (CC0), plus the public-domain SpaceX DSCOVR launch photo.

## What I learned

Changing gamma makes shadows easier to see while leaving the linear measurements intact. A red-only mosaic makes an incorrect Bayer pattern immediately visible.

## Built with

Python 3.12 · OpenCV · NumPy · Streamlit · CSE381 Computer Vision, MSA University

[Portfolio](../README.md) · [MIT code license](../LICENSE) · Never commit API keys, passwords or personal data.
