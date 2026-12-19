# Arabic OCR Character Classifier

CSE381 · Project 14 · Tier 3

This OCR experiment recognizes 28 isolated handwritten Arabic letters. Otsu thresholding and connected components isolate strokes and detached dots. A centered crop feeds a frozen MobileNetV2 and a learned logistic head, supporting experiments with digitizing handwritten Arabic.

![Demo output for Arabic OCR Character Classifier](demo.jpg)

## Result

85.36% accuracy on all 3,360 AHCD test characters.

## How to run

Use Python 3.12 in a fresh virtual environment. Keep the repository intact for the shared `portfolio` utilities.

```bash
git clone --single-branch --branch main https://github.com/3bdoo04/Computer-Vision-Project.git
cd "Computer-Vision-Project/Project14 - Arabic OCR Character Classifier - Tier3"
python -m pip install -r requirements.txt
python main.py
```

Run `python main.py character.png` on a single letter against a plain background. The crop is normalized to 64 × 64 and evaluated at 96 × 96. Names are transliterated in alphabet order in `main.py`. Joined words and page segmentation are outside the classifier. Training excludes one completely blank row at zero-based index 6050, leaving 13,439 examples.

## Reproduce the evaluation

The first run downloads the [ImageNet MobileNetV2 backbone](https://github.com/onnx/models/tree/main/validated/vision/classification/mobilenet) (about 14 MB) and verifies SHA-256. The trained head is included as `head.npz`. Demo captions show reference label → prediction. The header reports the full test split.

Run `python main.py --train` to fetch the public data, fit the head on globally pooled features and regenerate `head.npz` and [results.txt](results.txt). The report lists rows by true class and columns by prediction in the same order as the class metrics. Downloads stay in the ignored `.cache/` directory.

## Data and limitations

[AHCD](https://www.kaggle.com/datasets/mloey1/ahcd1), A. El-Sawy, M. Loey and H. El-Bakry, Arabic Handwritten Characters Recognition Using Convolutional Neural Network (2017). Database under [ODbL](https://opendatacommons.org/licenses/odbl/1-0/), sample contents under [DbCL](https://opendatacommons.org/licenses/dbcl/1-0/). The six PNGs are transposed from the column-major test CSV.

## What I learned

Discarding all but the largest component would erase detached dots. The demo still confuses theh with qaf and jeem with waw, even after retaining those components.

## Built with

Python 3.12 · OpenCV · NumPy · scikit-learn · MobileNetV2 · CSE381 Computer Vision, MSA University

[Portfolio](../README.md) · [MIT code license](../LICENSE) · Never commit API keys, passwords or personal data.
