# Medical Imaging Screening Classifier

CSE381 · Project 18 · Tier 3

This educational experiment measures how well a frozen MobileNetV2 and a class-balanced logistic head distinguish normal and pneumonia labels in pediatric chest X-rays. The evaluation includes precision, recall and a confusion matrix because the test classes are unequal. This model is for coursework only and must not guide medical decisions.

![Demo output for Medical Imaging Screening Classifier](demo.jpg)

## Result

91.67% accuracy on 624 images, with pneumonia precision 88.76% and recall 99.23%.

## How to run

Use Python 3.12 in a fresh virtual environment. Keep the repository intact for the shared `portfolio` utilities.

```bash
git clone --single-branch --branch main https://github.com/3bdoo04/Computer-Vision-Project.git
cd "Computer-Vision-Project/Project18 - Medical Imaging Screening Classifier - Tier3"
python -m pip install -r requirements.txt
python main.py
```

Run `python main.py example.png` on a de-identified benchmark image only. The model uses 160 × 160 inputs, 4,708 training images and the predefined test split. The 524 validation images are unused.

| Actual / predicted | Normal | Pneumonia |
|---|---:|---:|
| Normal | 185 | 49 |
| Pneumonia | 3 | 387 |

## Reproduce the evaluation

The first run downloads the [ImageNet MobileNetV2 backbone](https://github.com/onnx/models/tree/main/validated/vision/classification/mobilenet) (about 14 MB) and verifies SHA-256. The trained head is included as `head.npz`. Demo captions show reference label → prediction. The header reports the full test split.

Run `python main.py --train` to fetch the public data, fit the head on globally pooled features and regenerate `head.npz` and [results.txt](results.txt). The report lists rows by true class and columns by prediction in the same order as the class metrics. Downloads stay in the ignored `.cache/` directory.

## Data and limitations

[PneumoniaMNIST](https://medmnist.com/) by Yang et al., derived from Kermany et al., via the [224-pixel Parquet mirror](https://huggingface.co/datasets/danjacobellis/pneumoniamnist_224). The three de-identified samples are converted to PNG and shown with predictions under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## What I learned

The high pneumonia recall coexists with 49 false positives among 234 normal images. The first example shows one of those errors and explains why accuracy alone is insufficient.

## Built with

Python 3.12 · OpenCV · NumPy · scikit-learn · MobileNetV2 · CSE381 Computer Vision, MSA University

[Portfolio](../README.md) · [MIT code license](../LICENSE) · Never commit API keys, passwords or personal data.
