# Egyptian Crop Leaf-Disease Classifier

CSE381 · Project 13 · Tier 3

This classifier explores potato blight screening for crop monitoring. On the same split, a five-neighbor baseline uses hue, saturation and Laplacian histograms while a frozen MobileNetV2 supplies learned features to a balanced logistic classifier for healthy, early-blight and late-blight leaves.

![Demo output for Egyptian Crop Leaf-Disease Classifier](demo.jpg)

## Result

58/60 correct (96.67%) versus 55/60 (91.67%) for kNN, a gain of 5.00 percentage points.

## How to run

Use Python 3.12 in a fresh virtual environment. Keep the repository intact for the shared `portfolio` utilities.

```bash
git clone --single-branch --branch main https://github.com/3bdoo04/Computer-Vision-Project.git
cd "Computer-Vision-Project/Project13 - Egyptian Crop Leaf-Disease Classifier - Tier3"
python -m pip install -r requirements.txt
python main.py
```

Run `python main.py leaf.jpg` on one isolated potato leaf. Inputs are resized to 224 × 224. The 240-image manifest in `samples.tsv` includes 80 images per class with checksums. The stratified 75/25 image split uses seed 381. Different photos of a leaf could cross splits. Field performance in Egypt has not been measured.

## Reproduce the evaluation

The first run downloads the [ImageNet MobileNetV2 backbone](https://github.com/onnx/models/tree/main/validated/vision/classification/mobilenet) (about 14 MB) and verifies SHA-256. The trained head is included as `head.npz`. Demo captions show reference label → prediction. The header reports the full test split.

Run `python main.py --train` to fetch the public data, fit the head on globally pooled features and regenerate `head.npz` and [results.txt](results.txt). The report lists rows by true class and columns by prediction in the same order as the class metrics. Downloads stay in the ignored `.cache/` directory.

## Data and limitations

PlantVillage, Mohanty, Hughes and Salathé (2016), [dataset](https://github.com/spMohanty/PlantVillage-Dataset) and [license metadata](https://huggingface.co/datasets/mohanty/PlantVillage). Sample images and their result panel use [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).

## What I learned

The learned features improved three predictions in aggregate on this small test set. A leaf-grouped split and local field photos would better measure generalization.

## Built with

Python 3.12 · OpenCV · NumPy · scikit-learn · MobileNetV2 · CSE381 Computer Vision, MSA University

[Portfolio](../README.md) · [MIT code license](../LICENSE) · Never commit API keys, passwords or personal data.
