# Multi-Exposure HDR Fusion for Harsh Desert Lighting

CSE381 · Project 10 · Tier 2

This exposure merger recovers visible detail in a scene with bright sky and deep shadows. It removes a gamma of 2.2, normalizes linear intensities by exposure time and weights midtones more heavily than clipped pixels. Reinhard compression and display gamma produce an 8-bit view.

![Demo output for Multi-Exposure HDR Fusion for Harsh Desert Lighting](demo.jpg)

## Result

White clipping dropped from 53.21% in the middle frame to 0.00% in the mapped image.

## How to run

Use Python 3.12 in a fresh virtual environment. Keep the repository intact for the shared `portfolio` utilities.

```bash
git clone --single-branch --branch main https://github.com/3bdoo04/Computer-Vision-Project.git
cd "Computer-Vision-Project/Project10 - Multi-Exposure HDR Fusion for Harsh Desert Lighting - Tier2"
python -m pip install -r requirements.txt
python main.py
```

Run `python main.py dark.png middle.png bright.png --ev -3 0 3`. Supply 3–5 aligned exposures with matching relative stops, where +1 doubles exposure. Use a tripod and fixed white balance. See `output/radiance.hdr` and `output/mapped.png`. The metric counts pixels with all channels at least 254. Tone compression alone can lower it, so the tests also check reconstructed linear intensities.

## Data and limitations

The bracket simulates three exposures of a single photo with a spatial lighting gradient. Moving subjects are unsupported. Source for the inputs and result panel: [All Gizah Pyramids](https://commons.wikimedia.org/wiki/File:All_Gizah_Pyramids.jpg), Ricardo Liberato. Crops and derived views are shared under [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/).

## What I learned

Dividing by exposure before averaging puts all frames on the same scale. A feature clipped in every exposure still has no recoverable texture.

## Built with

Python 3.12 · OpenCV · NumPy · CSE381 Computer Vision, MSA University

[Portfolio](../README.md) · [MIT code license](../LICENSE) · Never commit API keys, passwords or personal data.
