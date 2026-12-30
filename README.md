# Medical Fake Detector (CSE 281, Digital Image Processing)

## 1. Introduction
A desktop program that labels a CT, MRI or X-ray image **REAL** or **FAKE** (AI-made), names the modality, **explains every number behind the decision**, and **marks the image regions whose DIP properties deviate from the REAL reference**. It uses only classical Digital Image Processing from Lectures 1-10. It is an academic prototype, **not** a clinical or forensic tool.

## 2. Objectives
Apply the course techniques in one transparent pipeline, show every processing stage, explain the classification with measured values, localise anomalous image regions without altering the original image, and measure performance honestly on a held-out test set.

## 3. How it works
1. Read the full original image (never cropped or modified) and convert to grayscale; resize to 256x256 for comparable measurements (Lectures 2-3).
2. Apply median smoothing, contrast stretching, Sobel/Prewitt/Canny/Laplacian edge operators, Fourier high-frequency ratio, and iterative global thresholding (Lectures 4-10).
3. Extract **10 global features** (unchanged from the original project) and **10 local features for each of 64 image regions (8x8 grid of 32x32 blocks)** (Lecture 10 region splitting).
4. Scale features to the training range (full-scale contrast stretch, Lecture 4) and compute the mean vector of each of the six dataset folders.
5. **Classification (unchanged):** nearest class mean by **Euclidean distance** (Lecture 10 similarity measure) gives modality and REAL/FAKE. An exact per-feature breakdown (`(x - mean_REAL)^2 - (x - mean_FAKE)^2`) shows which measured features drove the decision.
6. **Suspicious regions:** when the verdict is FAKE, each of the 64 regions is compared at the *same position* with the per-position REAL reference statistics of the same modality using a standardized Euclidean distance (RMS z). Adjacent anomalous regions are merged (Lecture 10 region growing by merging). The threshold is the **95th percentile of genuine (REAL) training regions measured leave-one-out** — derived from training data only. Detected regions are shown as bounding boxes on a **separate copy** of the full original image, together with their measured values vs the REAL and FAKE reference averages.

**Please confirm with your instructor:** Lectures 1-10 teach no image classifier. Nearest-mean assignment reuses Lecture 10's Euclidean distance / region similarity idea; mean and standard deviation over training features are simple arithmetic built around it. Entropy is listed among region similarity measures in Lecture 10 (p. 474) and the histogram pdf comes from Lecture 5.

## 4. Techniques and lecture mapping (verified in `DIP_Lectures_1-10.pdf`)
| Technique | Lecture | Purpose in this project |
|---|---|---|
| Grayscale conversion, sampling/resizing | 2-3 | Comparable input; full RGB original kept for display |
| Contrast stretching (gray-level transformation) | 4, 5 | Global feature scaling; display stage |
| Histogram pdf / entropy, histogram equalization | 5, 10 (p. 474) | Global entropy, local region entropy, equalized display stage |
| Median filter (order-statistic smoothing); mean/Gaussian smoothing | 6 | Denoise; `original - median` estimates noise residual; Canny pre-smoothing |
| Sobel operator | 7, 8, 10 | Global and local edge strength |
| Prewitt operator | 7, 8, 10 | Local edge strength (display stage + region analysis) |
| Canny edge detection | 7, 10 | Global and local edge density |
| Laplacian | 7, 8, 10 | Fine-detail / Laplacian variance |
| Unsharp masking | 8 | Display-only stage |
| Fourier transform, magnitude spectrum, Gaussian high-pass | 9 | High-frequency power share (global + local), display stages |
| Iterative global thresholding | 10 (p. 456) | Foreground fraction (global + local), threshold display stage |
| Region splitting / region growing by merging, similarity by mean intensity, variance, entropy, Euclidean distance | 10 (pp. 442-479) | 8x8 region decomposition, standardized deviation scoring, merging adjacent anomalous blocks, bounding boxes |
| Temperature-free display heatmap / rectangle overlay | display only | Visualisation of computed scores; never alters the original image |

No deep learning, CNN, TensorFlow, PyTorch, pretrained models, or techniques outside Lectures 1-10. No extra libraries were added (NumPy, OpenCV, Pillow, Tkinter only).

## 5. Structure
```
MedicalFakeDetector/
  dataset/   (six class folders, 255 images in the supplied dataset)
  src/
    preprocessing.py      reading (gray + full RGB), grayscale, resizing, median filter
    enhancement.py        contrast stretch, equalization, unsharp, Fourier filtering
    feature_extraction.py Sobel, Prewitt, iterative threshold, 10 features, stage images
    explanation.py        64-region DIP descriptors, training-derived anomaly threshold,
                          region merging/measurement, explanation text, annotated copy
    detection.py          dataset, leakage-safe split, nearest-mean model, explanations,
                          evaluation metrics
    main.py               command line
  ui_theme.py              reusable Tkinter design system (palette, cards, buttons, icons, tables)
  gui.py                  8-section Tkinter interface (sidebar navigation + top action bar)
  run.py                  start point
  requirements.txt  README.md  REPORT.md
```

## 6-7. Libraries and installation (Windows)
Python 3.10+ with Tkinter; requires NumPy, OpenCV, Pillow. Open the project folder in VS Code or PyCharm, open the Terminal and run:

    py -m venv .venv
    .venv\Scripts\python -m pip install -r requirements.txt

Select `.venv\Scripts\python.exe` as the interpreter if desired.

## 8. Dataset organization (labels unchanged)
```
dataset/AI_CT Scan/  dataset/AI_MRI/  dataset/AI_X-ray/     -> FAKE
dataset/CT Scan/     dataset/MRI/     dataset/X-ray/        -> REAL
```
If `dataset/` holds no images, `dataset_cleaned/dataset/` is used. Folders named `excluded` are ignored. PNG, JPG, BMP, TIFF are read; damaged or unsupported files are listed as skipped. Each folder needs at least 2 images.

## 9. Run, analyze and evaluate
    .venv\Scripts\python run.py
    .venv\Scripts\python run.py --evaluate
    .venv\Scripts\python run.py --evaluate "path\to\image.png"

**Three distinct operations:**
- **Training (automatic on first Analyze):** builds the six reference class means and the per-position local reference statistics from the **training split only**. Nothing is saved to disk; it runs in memory in ~15 s.
- **Analyze:** extracts DIP features from one uploaded image, compares them with the reference averages, prints the REAL/FAKE decision with exact distances and per-feature contributions, and (for FAKE) detects and visualises suspicious regions. Does **not** compute test metrics.
- **Model Evaluation (`Train & Evaluate` / `Evaluate on Held-out Test Set`):** a separate optional section that reports Accuracy, Precision, Recall, F1, Balanced Accuracy and Confusion Matrices on the **30% held-out test split**. Near-duplicate/mirrored images are grouped so a group never crosses train/test sides.

### GUI sections
On each launch, a welcome popup greets Dr. Ashgan and is dismissed with **Let's Start** before work begins.
1. Upload Image — 2. Image Preprocessing (unchanged original + selectable stage) — 3. Feature Extraction (your values vs REAL/FAKE reference averages) — 4. Image Analysis (distances) — 5. Prediction Result — 6. Suspicious Regions Visualization (full original beside annotated copy + optional heatmap) — 7. Explanation of Results (*Why is this Image Fake?* / *Why is this Image Classified as Real?*) — 8. Model Evaluation.

## Unsupported images
A result is marked **UNSUPPORTED / UNRELIABLE** if the image is in colour, almost blank, or farther from every class mean than any training image. This is a rough filter, **not** a medical-image detector: unrelated grayscale pictures and noise can pass it. If no region exceeds the anomaly threshold, the program displays a message instead of drawing boxes. A marked region is a measured statistical deviation in DIP properties, **not proof that the region was AI-generated**.

## Measured result (supplied 255-image dataset, seed 42)
178 train, 77 test, near-duplicates grouped: 4. REAL/FAKE accuracy **0.857**, balanced accuracy **0.864**, macro F1 **0.856**; modality accuracy **0.935**. These numbers are unchanged from the original project because the 10 classification features and the Euclidean nearest-mean rule were preserved. One split of a small dataset; expect variation with another seed or images. It does not show that AI-generated medical images can be detected in general.

## Dataset limitations (include these in your report)
- Image origin is not independently verified.
- AI MRI images have the skull removed; real MRI images do not.
- AI CT images are cropped lung patches, not comparable with full real CT images.
- X-ray patient age and view may differ.
- Near-duplicates may remain; fixed sizes differ by modality (CT 128, MRI 181, X-ray 512), and resizing changes frequency content.

A high score may therefore reflect these differences (for example skull vs no skull) and **not** AI generation. Every input is forced into REAL or FAKE and one of three modalities, even an unrelated picture.

## 10. Main files
- `preprocessing.py`: reading, validation, grayscale/RGB, resizing, median filter.
- `enhancement.py`: contrast, equalization, sharpening, Fourier filtering.
- `feature_extraction.py`: Sobel, Prewitt, threshold, 10 global features, stage images.
- `explanation.py`: 64-region descriptors, training-derived anomaly threshold, region merging, region measurements, annotated copy, explanation text.
- `detection.py`: dataset, split, nearest-mean decision, exact explanation arithmetic, evaluation metrics.
- `main.py`: command line. `gui.py`: 8-section window. `run.py`: start point.

See **REPORT.md** for the full Arabic change report, lecture-by-lecture justification, the role of Test & Evaluate, and all verification tests.
