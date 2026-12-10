# Document Rectification Using Hough Transform

A classical Digital Image and Video Processing (DIVP) pipeline in Python that detects the four boundaries of an obliquely photographed A4 document using a **from-scratch Line Hough Transform**, recovers its corner coordinates via simultaneous line intersection, rectifies perspective distortion into standard A4 proportions ($1240 \times 1754$ pixels at $150\text{ DPI}$) using a 2D homography, and evaluates localization accuracy against OpenCV's `cv2.HoughLines()` and manually selected ground-truth corners.

---

## 1. Project Overview

Handheld photographs of printed documents resting on a desk are rarely captured perfectly perpendicular to the page surface. When photographed at an oblique angle of approximately $20^\circ\text{--}25^\circ$, perspective projection introduces keystone distortion: parallel page edges converge toward vanishing points, edges farther from the camera appear foreshortened, and rectangular corners skew into non-orthogonal angles.

This project solves the document rectification problem without machine learning or deep learning by:

- Detecting the four straight boundaries of a photographed A4 document on a cluttered desk.
- Calculating the four document corners by intersecting adjacent boundary lines.
- Correcting perspective distortion into a front-facing rectangular A4 document ($1240 \times 1754\text{ px}$).
- Comparing a **manually implemented Line Hough Transform** (with accumulator voting and periodic Non-Maximum Suppression) against **OpenCV's built-in `cv2.HoughLines()`** on identical inputs.
- Evaluating corner localization accuracy against manually clicked ground-truth corners using per-corner Euclidean error, Mean Error, and Root Mean Square Error (RMSE).
- Analyzing the sensitivity of detection accuracy and speed to $\rho$ resolution, $\theta$ resolution, and accumulator vote threshold.

---

## 2. Input and Output

- **INPUT:** An angled, full-resolution photograph of a spiral-bound printed A4 laboratory sheet (`input/document.jpg`, $3456 \times 4608$ pixels, $\approx 2.65\text{ MiB}$) placed on a brown wooden desk alongside desk clutter (a black laptop/device edge at top-left, a circular cable grommet at top-center, and the wooden desk's front horizontal edge below the sheet).
- **OUTPUT:** A perspective-corrected, front-facing rectangular A4 document (`output/rectified_manual.jpg` and `output/rectified_opencv.jpg`, $1240 \times 1754$ pixels, approximating $210 \times 297\text{ mm}$ at $150\text{ DPI}$).

| Input Photograph (`input/document.jpg`) | Rectified A4 Output (`output/rectified_manual.jpg`) |
| :---: | :---: |
| ![Original Input Image](input/document.jpg) | ![Rectified Document (Manual Hough)](output/rectified_manual.jpg) |

---

## 3. Project Workflow

The implemented pipeline (`main.py`) executes the following stages in order:

```text
Input Image (3456 x 4608)
→ Optional Working Resize (max_dim = 1200 → 900 x 1200, scale = 0.2604)
→ Grayscale Conversion
→ Gaussian Blur (5 x 5, sigma = 1.4)
→ Canny Edge Detection (50, 150)
→ Manual Hough Transform  |  OpenCV cv2.HoughLines() Comparison
→ Accumulator Voting (3001 x 180)
→ Peak Detection & Periodic Non-Maximum Suppression
→ Perpendicular Family Grouping & Four-Border Selection
→ Simultaneous Line Intersection & Corner Sorting [TL, TR, BR, BL]
→ Scale Corners Back to Original Coordinates
→ Homography Calculation (cv2.getPerspectiveTransform)
→ Perspective Rectification (cv2.warpPerspective → 1240 x 1754 A4)
→ Interactive Ground-Truth Selection & Euclidean / RMSE Evaluation
```

```mermaid
flowchart TD
    A["Input Photograph (input/document.jpg, 3456x4608)"] --> B["Optional Resize (max_dim=1200 -> 900x1200)"]
    B --> C["Grayscale Conversion (cv2.cvtColor)"]
    C --> D["Gaussian Blur (5x5 kernel, sigma=1.4)"]
    D --> E["Canny Edge Detection (50, 150 -> output/edges.jpg)"]
    E --> F1["Manual Hough Transform (hough_transform.py)"]
    E --> F2["OpenCV cv2.HoughLines() (evaluation.py)"]
    F1 --> G1["Accumulator Voting (3001x180 matrix)"]
    G1 --> H1["Peak Detection & Periodic NMS (0/180 wrap)"]
    F2 --> G2["Edge Support Counting & NMS Deduplication"]
    H1 --> I["Perpendicular Grouping & 4-Border Selection"]
    G2 --> I
    I --> J["Line Intersection & Corner Sorting (TL, TR, BR, BL)"]
    J --> K["Scale Corners to Original Image Space"]
    K --> L["Homography Matrix (cv2.getPerspectiveTransform)"]
    L --> M["Perspective Warp (cv2.warpPerspective -> 1240x1754 A4)"]
    M --> N["Interactive Ground-Truth Clicks & Corner Error / RMSE Evaluation"]
```

---

## 4. Technologies Used

Verified runtime versions from the execution environment:

| Component | Verified Version | Purpose |
| :--- | :--- | :--- |
| **Python** | `3.12.3` | Core language, CLI orchestrator, and pipeline modules |
| **OpenCV (`opencv-python`)** | `5.1.0` | Image I/O, grayscale, Gaussian blur, Canny edges, `cv2.HoughLines()`, `getPerspectiveTransform()`, `warpPerspective()`, interactive GUI |
| **NumPy** | `2.5.5` | Vectorized Hough accumulator voting, NMS, Cramer's-rule intersections, Euclidean/RMSE error math |
| **Matplotlib** | `3.11.2` | Accumulator heatmap, 6-panel comparison figure, parameter sweep plots |
| **Pillow** | `13.0.0` | Image backend dependency used by Matplotlib |
| **Pytest** | `9.2.0` | Automated unit and end-to-end verification tests (`tests/test_pipeline.py`) |

---

## 5. Image Preprocessing

Implemented in [`preprocess_image()`](hough_transform.py):

1. **Optional Resolution Normalization:** If `max(height, width) > max_dim` (default `1200`), a working copy is downscaled using `cv2.INTER_AREA` (`3456 x 4608` $\to$ `900 x 1200`, `scale = 0.260417`) so Canny edge thickness remains consistent and Hough voting stays fast, while recovered corners are scaled back to full resolution before warping.
2. **Grayscale Conversion:** Converts 3-channel BGR to single-channel intensity via `cv2.cvtColor(working, cv2.COLOR_BGR2GRAY)`.
3. **Gaussian Smoothing:** Applies a $5 \times 5$ Gaussian filter ($\sigma = 1.4$) via `cv2.GaussianBlur()` to suppress sensor noise and wood-grain desk texture.
4. **Canny Edge Detection:** Extracts thin 1-pixel binary contours via `cv2.Canny(blurred, 50, 150)`. On `input/document.jpg`, Canny produced **19,475** nonzero edge pixels out of $1{,}080{,}000$ working pixels (`1.80%`).

**Why edge detection is required before Hough Transform:** The Line Hough Transform operates by letting every structural boundary pixel cast votes for collinear lines. Applying Hough voting directly to raw grayscale intensities would cause dense uniform regions (such as the white paper surface) to overwhelm the accumulator. Canny reduces the image to sparse, localized, 1-pixel edge points.

![Canny Edge Detection Result](output/edges.jpg)

---

## 6. Manual Hough Transform Implementation

The Hough Transform in [`hough_transform.py`](hough_transform.py) is written **completely from scratch** using NumPy without calling `cv2.HoughLines()` or `cv2.HoughLinesP()` (verified via AST inspection in `tests/test_pipeline.py`).

### Mathematical Foundation

In Cartesian coordinates $(x, y)$, vertical lines have undefined slope ($m \to \pm\infty$). Instead, lines are parameterized in normal polar form:

$$\rho = x \cos\theta + y \sin\theta$$

- **$\rho$ (pixels):** Signed perpendicular distance from the top-left origin $(0, 0)$ to the line, spanning $[-\lceil D \rceil, +\lceil D \rceil]$ where $D = \sqrt{W^2 + H^2}$ is the image diagonal ($D = 1500.0\text{ px}$ for the $900 \times 1200$ working image). Bins are constructed symmetrically around zero: $\rho_k = (k - K)\Delta\rho$ for $k = 0, \dots, 2K$ ($3001$ bins at $\Delta\rho = 1\text{ px}$).
- **$\theta$ (radians / degrees):** Angle of the line normal over $[0, \pi)$ radians ($[0^\circ, 180^\circ)$, $180$ bins at $\Delta\theta = 1^\circ$).

### Accumulator Voting, Peak Detection, and Non-Maximum Suppression

1. **Accumulator Matrix (`compute_hough_accumulator`):** Allocates an integer array $A$ of shape `(3001, 180)`.
2. **Vectorized Voting:** Nonzero edge pixels $(x, y)$ are processed in chunks of $10{,}000$ points, computing $\rho = x \cos\theta + y \sin\theta$ across all $\theta$ bins, rounding to the nearest $\rho$ bin index, and incrementing column counts via `np.bincount()`. On `input/document.jpg`, the strongest peak accumulated **300 votes**.
3. **Peak Detection & Periodic Non-Maximum Suppression (`non_maximum_suppression`):** Candidate bins with $A[r, t] \ge T_{\text{votes}}$ (adaptive default $T_{\text{votes}} = \max(45, \operatorname{round}(0.09 \cdot \min(H, W))) = 81$) are compared against their local neighborhood ($\pm 15\text{ px}$ in $\rho$, $\pm 8^\circ$ in $\theta$). Because $(\rho, \theta \pm \pi) \equiv (-\rho, \theta)$, whenever an angular offset wraps past $0^\circ$ or $180^\circ$, the wrapped $\rho$ bin flips sign via:
   $$t_{\text{wrap}} = (t + dt) \bmod N_\theta, \qquad r_{\text{wrap}} = (2K) - (r + dr)$$
   A deterministic flat-index tie-breaker prevents equal-vote plateaus from suppressing themselves. At baseline settings, **27 distinct lines** survived NMS.

![Hough Accumulator Visualisation](output/hough_accumulator.png)

---

## 7. Document Border Detection

Simply picking the 4 strongest Hough lines fails on real photographs because dense horizontal code lines inside the page or dark desk objects often gain high vote counts. [`detect_document_borders()`](document_detection.py) solves this through geometric and edge-support filtering:

1. **Perpendicular Orientation Grouping:** Evaluates distinct orientation modes among the top `80` lines and pairs each mode $\theta_{\text{ref}}$ with its perpendicular counterpart $\theta_{\text{ref}} + 90^\circ$ (tolerance `family_angle_tol_deg = 25°`, aligning $\rho$ across the $0/\pi$ boundary, up to `25` lines per family).
2. **Quadrilateral Validation:** Evaluates opposite-border pairs $(l_{1a}, l_{1b})$ and $(l_{2a}, l_{2b})$ and rejects candidates failing:
   - Minimum intersection angle ($40^\circ$) and opposite-side convergence ($\le 25^\circ$).
   - Corners within `10%` margin of the image frame and strict convexity.
   - Area ratio in $[0.08, 0.96]$, minimum side $\ge 15\%$ of $\min(H, W)$, interior corner angles in $[40^\circ, 140^\circ]$, and aspect ratio in $[0.95, 2.6]$.
3. **Finite-Segment Edge Support & Scoring:** Samples 64 points along each of the four finite border segments against a $5 \times 5$ dilated edge map (requiring minimum side coverage $\ge 0.25$) and ranks valid quads by:
   $$\text{score} = (\text{avg\_norm\_votes})^{0.25} \cdot (\min\text{support} \cdot \text{mean support}) \cdot (\text{area\_ratio})^{0.65}$$
4. **Line Intersection & Corner Sorting:** Adjacent borders $(\rho_1, \theta_1)$ and $(\rho_2, \theta_2)$ are intersected via Cramer's rule:
   $$x = \frac{\rho_1\sin\theta_2 - \rho_2\sin\theta_1}{\sin(\theta_2 - \theta_1)}, \qquad y = \frac{\rho_2\cos\theta_1 - \rho_1\cos\theta_2}{\sin(\theta_2 - \theta_1)}$$
   Corners are sorted clockwise around their centroid and rotated so the top-left corner ($\arg\min(x + y)$) is first, yielding `[Top-Left, Top-Right, Bottom-Right, Bottom-Left]`.

![Document Border Detection Using Manual Hough](output/manual_hough_lines.jpg)

---

## 8. Perspective Transformation Using Homography

Implemented in [`rectify_document()`](rectification.py). A planar perspective transformation relates points $(x, y)$ in the oblique photograph to rectified coordinates $(u, v)$ via a $3 \times 3$ homography matrix $H$:

```text
     [ h11  h12  h13 ]       [ u' ]       [ x ]
H =  [ h21  h22  h23 ],      [ v' ] = H * [ y ],    u = u' / w',   v = v' / w'
     [ h31  h32  h33 ]       [ w' ]       [ 1 ]
```

Using the four detected source corners (scaled back to original $3456 \times 4608$ coordinates) and the four canonical A4 destination corners (matching physical A4 proportions of $210 \times 297\text{ mm}$, rendered at $1240 \times 1754$ pixels $\approx 150\text{ DPI}$):

- Top-Left $\to (0, 0)$
- Top-Right $\to (1239, 0)$
- Bottom-Right $\to (1239, 1753)$
- Bottom-Left $\to (0, 1753)$

`cv2.getPerspectiveTransform(src, dst)` solves $H$ and `cv2.warpPerspective()` resamples the original full-resolution photograph into the front-facing A4 image below.

![Rectified Document Using Manual Hough](output/rectified_manual.jpg)

---

## 9. Comparison with OpenCV

Implemented in [`opencv_hough_lines()`](evaluation.py), the second detection branch invokes `cv2.HoughLines(edges, rho=rho_res, theta=deg2rad(theta_res), threshold=threshold)` on the exact same Canny edge image and parameters.

- **Manual Accumulator vs. OpenCV:** OpenCV's C++ implementation applies only a $3 \times 3$ local-maximum check and returned **122 raw lines** without explicit vote counts. Our wrapper measures edge-pixel support within $\pm 0.5\Delta\rho$ and applies the same $(15\text{ px}, 8^\circ)$ NMS deduplication, yielding **36 candidate lines** versus **27 lines** from the manual periodic NMS.
- **Line, Corner & Rectification Comparison:** Both pipelines fed into the same border detector (`detect_document_borders`) and homography rectifier (`rectify_document`), selecting identical corner coordinates and producing identical $1240 \times 1754$ rectified A4 pages.
- **Runtime (5-run average on $900 \times 1200$ edge image):** Pure `cv2.HoughLines()` took **2.0 ms** (`8.9 ms` including Python edge-vote counting and deduplication), while the NumPy/Python manual Hough Transform took **53.4 ms**.

| OpenCV Detected Borders (`output/opencv_hough_lines.jpg`) | OpenCV Rectified Output (`output/rectified_opencv.jpg`) |
| :---: | :---: |
| ![OpenCV Hough Lines](output/opencv_hough_lines.jpg) | ![OpenCV Rectified Document](output/rectified_opencv.jpg) |

![Side-by-Side Comparison](output/corner_comparison.png)

---

## 10. Accuracy Evaluation

### Ground-Truth Corner Selection

[`select_ground_truth_corners()`](evaluation.py) displays the original photograph scaled to fit a $1200 \times 800$ preview window (`scale = 0.173611` for $3456 \times 4608$), prompts the user to click **Top-Left**, **Top-Right**, **Bottom-Right**, and **Bottom-Left** in order (supporting `'z'` undo and `'r'` reset), and divides click coordinates by the display scale to recover exact full-resolution ground-truth coordinates:

- **Ground-Truth Corners (`3456 x 4608`):** `TL: (794.88, 812.16)`, `TR: (2839.68, 766.08)`, `BR: (3047.04, 3830.40)`, `BL: (748.80, 3876.48)`.

### Corner Error Formula & Measured Results

[`compute_corner_errors()`](evaluation.py) matches detected corners to ground truth via the minimum-distance permutation over all $4! = 24$ bijections (making error metrics invariant to arbitrary point ordering) and computes Euclidean distance:

$$E = \sqrt{(x - x_{\text{actual}})^2 + (y - y_{\text{actual}})^2}, \qquad \bar{E} = \frac{1}{4}\sum_{i=1}^{4} E_i, \qquad \mathrm{RMSE} = \sqrt{\frac{1}{4}\sum_{i=1}^{4} E_i^2}$$

Actual measurements from [`output/evaluation_results.txt`](output/evaluation_results.txt) (`rho_res = 1.0 px`, `theta_res = 1.0 deg`, `threshold = 81`):

| Metric | Manual Hough Transform | OpenCV `cv2.HoughLines()` |
| :--- | :---: | :---: |
| **Top-Left Corner Error** | `32.64 px` | `32.64 px` |
| **Top-Right Corner Error** | `38.32 px` | `38.32 px` |
| **Bottom-Right Corner Error** | `194.10 px` | `194.10 px` |
| **Bottom-Left Corner Error** | `211.71 px` | `211.71 px` |
| **Mean Corner Error** | **`119.19 px`** | **`119.19 px`** |
| **Corner RMSE** | **`145.80 px`** | **`145.80 px`** |
| **Detected Lines** | `27` (after periodic NMS) | `122` raw (`36` deduplicated) |
| **Hough Stage Runtime (5-run avg)** | `53.4 ms` | `2.0 ms` raw / `8.9 ms` wrapper |
| **Rectified Output Dimensions** | `1240 x 1754 px` | `1240 x 1754 px` |

> **Why Bottom Corners Had ~200 px Error at Baseline:** At the top of the page, localization is accurate (~`8.5–10 px` in working coordinates, slightly shifted by the spiral wire loops). At the bottom, the front edge of the wooden desk lies parallel and only ~`190–210 px` below the paper bottom. Because vertical stand edges below the sheet supplied edge continuity across the gap, the outer desk edge passed finite-segment support (`0.984`) and outscored the true bottom paper edge via the outer-area term (`area_ratio^0.65`), leaving a thin wooden strip at the bottom of the rectified output.

---

## 11. Parameter Analysis

[`experiments.py`](experiments.py) sweeps $\rho$ resolution, $\theta$ resolution, and vote threshold on `input/document.jpg` around the baseline (`rho_res = 1.0`, `theta_res = 1.0`, `threshold = 81`). Actual measured results from [`output/experiments/experiment_results.txt`](output/experiments/experiment_results.txt):

| Experiment | Setting | $\Delta\rho$ (px) | $\Delta\theta$ (deg) | Threshold | Lines | Border Detected | Mean Error | RMSE | Hough Time (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A: Rho** | `rho = 1 px` | `1.0` | `1.0` | `81` | `27` | Yes | `119.19 px` | `145.80 px` | `53.9` |
| **A: Rho** | `rho = 2 px` | `2.0` | `1.0` | `81` | `91` | Yes | `116.92 px` | `143.99 px` | `124.2` |
| **A: Rho** | `rho = 5 px` | `5.0` | `1.0` | `81` | `136` | Yes | `124.27 px` | `150.89 px` | `85.7` |
| **B: Theta** | `theta = 1 deg` | `1.0` | `1.0` | `81` | `27` | Yes | `119.19 px` | `145.80 px` | `45.6` |
| **B: Theta** | `theta = 2 deg` | `1.0` | `2.0` | `81` | `15` | Yes | `118.76 px` | `146.50 px` | `19.5` |
| **B: Theta** | `theta = 5 deg` | `1.0` | `5.0` | `81` | `19` | Yes | **`49.78 px`** | **`58.51 px`** | **`8.6`** |
| **C: Threshold** | `Low (40)` | `1.0` | `1.0` | `40` | `122` | Yes | `119.19 px` | `145.80 px` | `316.3` |
| **C: Threshold** | `Medium (81)` | `1.0` | `1.0` | `81` | `27` | Yes | `119.19 px` | `145.80 px` | `46.4` |
| **C: Threshold** | `High (138)` | `1.0` | `1.0` | `138` | `6` | Yes | `119.19 px` | `145.80 px` | `39.0` |

### Observations

- **Rho Resolution ($1, 2, 5\text{ px}$):** Coarser $\rho$ bins aggregate nearby edge pixels into fewer bins, pushing many weaker lines above threshold (`27` $\to$ `91` $\to$ `136` lines), increasing NMS candidate comparisons, and degrading corner precision at `5 px` (`RMSE = 150.89 px`).
- **Theta Resolution ($1^\circ, 2^\circ, 5^\circ$):** Reducing angular bins from $180$ to $90$ and $36$ speeds up voting proportionally (`45.6 ms` $\to$ `19.5 ms` $\to$ `8.6 ms`). At `5 deg`, angular quantization shifted alignment away from the wooden desk edge onto the true bottom border of the A4 sheet, cutting RMSE from `145.80 px` down to **`58.51 px`**.
- **Vote Threshold (`40, 81, 138`):** A low threshold (`40`) introduces `122` clutter/text lines and increases NMS time nearly $7\times$ (`316.3 ms`), while a high threshold (`138`) prunes all interior text lines down to `6` dominant lines (`39.0 ms`).

| Experiment A ($\Delta\rho$) | Experiment B ($\Delta\theta$) | Experiment C (Threshold) |
| :---: | :---: | :---: |
| ![Exp A](output/experiments/exp_a_rho_resolution.png) | ![Exp B](output/experiments/exp_b_theta_resolution.png) | ![Exp C](output/experiments/exp_c_vote_threshold.png) |

---

## 12. Installation

```bash
git clone https://github.com/anujithpp/document-rectification-hough-transform.git
cd document-rectification-hough-transform

python -m venv .venv
```

Activate the virtual environment:

- **Linux / macOS:**
  ```bash
  source .venv/bin/activate
  ```
- **Windows (Command Prompt / PowerShell):**
  ```cmd
  .venv\Scripts\activate
  ```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## 13. Running the Project

Run the complete pipeline (preprocessing, manual Hough, border detection, OpenCV comparison, interactive ground-truth corner clicking, error evaluation, and parameter experiments):

```bash
python main.py --image input/document.jpg
```

### Supported CLI Options

- `--image <path>`: Input photograph path (default: `input/document.jpg`).
- `--output-dir <dir>`: Output directory (default: `output`).
- `--rho-res <float>`: Hough distance resolution in pixels (default: `1.0`).
- `--theta-res <float>`: Hough angular resolution in degrees (default: `1.0`).
- `--threshold <int>`: Minimum accumulator votes (default: adaptive `max(45, round(0.09 * min(work_h, work_w)))`).
- `--canny-low <int>` / `--canny-high <int>`: Canny hysteresis thresholds (defaults: `50`, `150`).
- `--max-dim <int>`: Maximum working dimension for edge/Hough detection; `0` disables resizing (default: `1200`).
- `--skip-gt`: Skip interactive manual corner selection.
- `--gt-corners "x1,y1;x2,y2;x3,y3;x4,y4"`: Supply ground-truth corners via CLI instead of clicking.
- `--skip-experiments`: Skip running the $\rho / \theta /$ threshold parameter sweeps.
- `--show`: Display intermediate edge and rectified preview windows interactively.

Example headless run without GUI clicking:

```bash
python main.py --image input/document.jpg --skip-gt
```

Run automated verification tests (`pytest` required):

```bash
pytest -v tests/test_pipeline.py
```

---

## 14. Project Structure

```text
document_rectification/
├── README.md                        # Project documentation & academic report
├── requirements.txt                 # Actual runtime dependencies (opencv-python, numpy, matplotlib)
├── .gitignore                       # Excludes .venv, __pycache__, .pytest_cache, IDE & large report binaries
├── main.py                          # 10-step CLI pipeline orchestrator
├── hough_transform.py               # Preprocessing, from-scratch Hough voting, periodic NMS, accumulator plot
├── document_detection.py            # Perpendicular grouping, quad validation, line intersection, TL-TR-BR-BL sorting
├── rectification.py                 # Homography calculation and 1240x1754 A4 perspective warp
├── evaluation.py                    # cv2.HoughLines() comparison, interactive GT corner UI, Euclidean/RMSE metrics
├── experiments.py                   # Parameter sweep experiments (rho, theta, vote threshold)
├── tests/
│   └── test_pipeline.py             # 6 unit & end-to-end verification tests (all passing)
├── input/
│   ├── document.jpg                 # Primary oblique 3456x4608 input photograph
│   └── sample_document.jpg          # Synthetic 1600x1200 oblique A4 sample for testing
└── output/
    ├── edges.jpg                    # Canny edge detection output
    ├── hough_accumulator.png        # Hough accumulator heatmap with detected NMS peaks
    ├── manual_hough_lines.jpg       # Manual Hough lines, 4 selected borders, and TL/TR/BR/BL corners
    ├── opencv_hough_lines.jpg       # OpenCV HoughLines candidates, 4 selected borders, and corners
    ├── rectified_manual.jpg         # Rectified A4 document (Manual Hough, 1240x1754)
    ├── rectified_opencv.jpg         # Rectified A4 document (OpenCV Hough, 1240x1754)
    ├── corner_comparison.png        # 6-panel visual & quantitative error comparison
    ├── evaluation_results.txt       # Numerical evaluation table and corner coordinates
    └── experiments/                 # Parameter sweep summary report, plots, and rectified outputs
```

---

## 15. Results and Screenshots

| 1. Original Input | 2. Canny Edge Detection | 3. Hough Accumulator | 4. Manual Hough Borders & Corners |
| :---: | :---: | :---: | :---: |
| ![Input](input/document.jpg) | ![Edges](output/edges.jpg) | ![Accumulator](output/hough_accumulator.png) | ![Manual Borders](output/manual_hough_lines.jpg) |

| 5. OpenCV Hough Borders | 6. Rectified Manual A4 | 7. Rectified OpenCV A4 | 8. Full Corner & Error Comparison |
| :---: | :---: | :---: | :---: |
| ![OpenCV Borders](output/opencv_hough_lines.jpg) | ![Rectified Manual](output/rectified_manual.jpg) | ![Rectified OpenCV](output/rectified_opencv.jpg) | ![Corner Comparison](output/corner_comparison.png) |

---

## 16. Limitations

- **Parallel Background Edges Near the Document:** As observed on `input/document.jpg`, a high-contrast desk edge parallel and close to a document edge can outscore the true paper boundary because border scoring checks edge support and outer area without evaluating interior-vs-exterior paper brightness contrast.
- **Spiral Binding Interference:** Spiral binding rings break a continuous straight edge into curved segments, slightly perturbing left-border localization (`TL` error `32.64 px`).
- **Full Border Visibility Requirement:** Intersecting four Hough lines requires all four document borders to be sufficiently visible inside the frame; cropped or heavily occluded corners cause detection to return `None`.
- **Lighting, Shadows, and Motion Blur:** Uneven shadows can introduce false Canny edges or weaken paper borders below the Hough vote threshold.
- **Parameter Sensitivity:** Coarse $\theta$ quantization (`5 deg`) can introduce slight residual skew, whereas overly high vote thresholds risk dropping foreshortened page edges.
- **Manual Ground-Truth Click Quantization:** Clicking corners on a downscaled $1200 \times 800$ display window (`scale = 0.1736`) maps a 1-pixel screen offset to $\approx 5.76\text{ pixels}$ in the $3456 \times 4608$ photograph.

---

## 17. Conclusion

This project successfully implemented a complete classical Document Rectification system using a **from-scratch Line Hough Transform**, periodic Non-Maximum Suppression across the $0^\circ/180^\circ$ boundary, geometric quadrilateral border selection, simultaneous line intersection, and $1240 \times 1754$ A4 homography rectification. Compared directly against OpenCV's `cv2.HoughLines()` on a real $3456 \times 4608$ oblique photograph, the manual implementation matched OpenCV's border recovery and rectified output identically (`Mean Error = 119.19 px`, `RMSE = 145.80 px` at baseline, improving to `49.78 px` Mean Error / `58.51 px` RMSE at `theta_res = 5 deg`), demonstrating the mathematical correctness of the manual accumulator, periodic NMS, and projective rectification pipeline.

---

## 18. References

1. R. C. Gonzalez and R. E. Woods, *Digital Image Processing*, 4th ed., Pearson, 2018.
2. P. V. C. Hough, "Method and means for recognizing complex patterns," U.S. Patent 3,069,654, Dec. 1962.
3. R. O. Duda and P. E. Hart, "Use of the Hough transformation to detect lines and curves in pictures," *Communications of the ACM*, vol. 15, no. 1, pp. 11–15, Jan. 1972.
4. J. Canny, "A computational approach to edge detection," *IEEE Transactions on Pattern Analysis and Machine Intelligence*, vol. PAMI-8, no. 6, pp. 679–698, Nov. 1986.
5. R. Hartley and A. Zisserman, *Multiple View Geometry in Computer Vision*, 2nd ed., Cambridge University Press, 2003.
6. OpenCV Official Documentation — *Hough Line Transform* and *Geometric Image Transformations* (`cv2.HoughLines`, `cv2.getPerspectiveTransform`, `cv2.warpPerspective`): https://docs.opencv.org/
7. NumPy and Matplotlib Official Documentation: https://numpy.org/doc/ and https://matplotlib.org/stable/
