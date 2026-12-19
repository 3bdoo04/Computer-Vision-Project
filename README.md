# Computer vision portfolio

Twelve computer vision projects for CSE381 at MSA University explore how to recover geometry, process sensor data and evaluate learned classifiers. Catalog entries retain their numbers. Each project folder contains the implementation, sample inputs, a demo image, pinned requirements and a guide to interpreting the result. The shared [portfolio](portfolio/) package handles geometry, display and transfer learning.

![Landmark stitching result](Project3%20-%20Landmark%20%26%20Campus%20Panorama%20Stitcher%20-%20Tier1/demo.jpg)

## Projects

| Tier | Project | Measured result |
|---|---|---|
| 1 | [1 · Automatic Document & ID Scanner](Project1%20-%20Automatic%20Document%20%26%20ID%20Scanner%20-%20Tier1/) | 635 × 725 px scan with 7.7% ink on the bundled example. |
| 1 | [3 · Landmark & Campus Panorama Stitcher](Project3%20-%20Landmark%20%26%20Campus%20Panorama%20Stitcher%20-%20Tier1/) | 4,204 of 4,224 matches were RANSAC inliers across two pairs, yielding a 1,980 × 742 px panorama. |
| 1 | [4 · Egyptian Currency Coin Counter & Sorter](Project4%20-%20Egyptian%20Currency%20Coin%20Counter%20%26%20Sorter%20-%20Tier1/) | 5 coins worth EGP 3.25 at 8 px/mm, with zero unknowns. |
| 1 | [5 · Automated Bubble-Sheet Exam Grader](Project5%20-%20Automated%20Bubble-Sheet%20Exam%20Grader%20-%20Tier1/) | All 120 responses on 12 simulated sheets matched the expected labels, including 6 flagged for review and 3 blanks. |
| 2 | [9 · Pilgrim ID & Luggage-Tag Rectifier](Project9%20-%20Pilgrim%20ID%20%26%20Luggage-Tag%20Rectifier%20-%20Tier2/) | The range of background brightness fell from 122 to 3 gray levels on the example. |
| 2 | [10 · Multi-Exposure HDR Fusion for Harsh Desert Lighting](Project10%20-%20Multi-Exposure%20HDR%20Fusion%20for%20Harsh%20Desert%20Lighting%20-%20Tier2/) | White clipping dropped from 53.21% in the middle frame to 0.00% in the mapped image. |
| 2 | [11 · Build-Your-Own-ISP Demo](Project11%20-%20Build-Your-Own-ISP%20Demo%20-%20Tier2/) | Three 16-bit RGGB examples render through five selectable views, including the sensor input. |
| 3 | [13 · Egyptian Crop Leaf-Disease Classifier](Project13%20-%20Egyptian%20Crop%20Leaf-Disease%20Classifier%20-%20Tier3/) | 58/60 correct (96.67%) versus 55/60 (91.67%) for kNN, a gain of 5.00 percentage points. |
| 3 | [14 · Arabic OCR Character Classifier](Project14%20-%20Arabic%20OCR%20Character%20Classifier%20-%20Tier3/) | 85.36% accuracy on all 3,360 AHCD test characters. |
| 3 | [18 · Medical Imaging Screening Classifier](Project18%20-%20Medical%20Imaging%20Screening%20Classifier%20-%20Tier3/) | 91.67% accuracy on 624 images, with pneumonia precision 88.76% and recall 99.23%. |
| 4 | [19 · Circuit Board Defect Inspector](Project19%20-%20Circuit%20Board%20Defect%20Inspector%20-%20Tier4/) | Detected all 3 planted changes on a synthetic board, with 0 alerts on the unchanged control. |
| 4 | [20 · Macro Focus Stacker](Project20%20-%20Macro%20Focus%20Stacker%20-%20Tier4/) | On a simulated focus bracket, PSNR rose from 27.67 dB for the best aligned input to 49.34 dB for the composite. |

Projects 19 and 20 are original Tier 4 extensions beyond the 18 catalog briefs. They apply feature matching, homographies and multiscale fusion to inspection and close-up photography.

The first two tiers use controlled examples. The worksheet, coins, answer sheets and tag are synthetic. The Giza stitch and exposure bracket derive from one photograph, and the Bayer samples simulate a camera sensor. Tier 3 results use public test images. The Tier 4 demos use a synthetic circuit board and simulated focus planes derived from a photograph. Each project identifies its sources and limitations.

## How to run

Start with an activated Python 3.12 virtual environment. The full dependency list was tested on Linux x86-64. For a smaller install, follow one project’s README instead.

```bash
git clone --single-branch --branch main https://github.com/3bdoo04/Computer-Vision-Project.git
cd Computer-Vision-Project
python -m pip install -r requirements.txt
python -m unittest -v
```

The 16 tests execute every demo, including a headless version of the ISP, and check page localization on 36 simulated views. Each classifier downloads a checksum-verified backbone on first use. No GPU or account is required. Open a project directory and run `python main.py` for its demo or `python -m streamlit run app.py` in Project 11 for the interactive version. Generated files land in each project’s ignored `output/` folder.

## Privacy and reuse

Never commit API keys, passwords, personal data or private photos. Only use de-identified benchmark data for Project 18. Its predictions are for education only. Training datasets, downloaded backbones, notebook checkpoints and local outputs are excluded from Git.

The [MIT license](LICENSE) applies to the original code. The Giza photo by Ricardo Liberato and its derivatives use [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/). Other sample credits and applicable licenses appear in each project README.
