# Pilgrim ID & Luggage-Tag Rectifier

CSE381 · Project 9 · Tier 2

This tag reader makes printed travel information easier to inspect under mixed lighting. It rectifies a four-sided tag, estimates channel gains from bright paper, divides out uneven illumination and applies contrast-limited adaptive histogram equalization to the lightness channel.

![Demo output for Pilgrim ID & Luggage-Tag Rectifier](demo.jpg)

## Result

The range of background brightness fell from 122 to 3 gray levels on the example.

## How to run

Use Python 3.12 in a fresh virtual environment. Keep the repository intact for the shared `portfolio` utilities.

```bash
git clone --single-branch --branch main https://github.com/3bdoo04/Computer-Vision-Project.git
cd "Computer-Vision-Project/Project9 - Pilgrim ID & Luggage-Tag Rectifier - Tier2"
python -m pip install -r requirements.txt
python main.py
```

Run `python main.py tag.jpg` to write `output/tag.png`. Use a pale rectangular tag with a visible border. The reported range is the difference between the highest and lowest 85th-percentile gray values across 12 vertical strips. It measures illumination uniformity. OCR accuracy is untested.

## Data and limitations

The sample is a fictional luggage label with a simulated shadow and warm color cast. The barcode is decorative. Keep personal documents out of version control.

## What I learned

White balance removes the warm tint across the tag. Flattening the illumination before CLAHE also keeps the shadow boundary from dominating local contrast.

## Built with

Python 3.12 · OpenCV · NumPy · CSE381 Computer Vision, MSA University

[Portfolio](../README.md) · [MIT code license](../LICENSE) · Never commit API keys, passwords or personal data.
