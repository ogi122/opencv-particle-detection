# Ferromagnetic Particle Detection in Microscopic Images

OpenCV computer vision project: on microscopic cross-section images of a magnetic ring,
find each individual ferromagnetic particle and write its oriented bounding box
(center, side lengths, angle) and area to a CSV file.

The solution uses **exclusively classical OpenCV operations** (thresholding, morphology,
connected components, `cv2.minAreaRect`). No machine learning models are used.

## Results

Measured with the evaluation script `grade.py` against the provided reference annotations
(area-weighted mean F1 across IoU thresholds 0.50 – 0.95):

| image | detected | reference | mean F1 |
|-------|---------:|----------:|--------:|
| V1    | 749      | 737       | 0.7962  |
| V2    | 961      | 913       | 0.8182  |
| V3    | 507      | 463       | 0.4194  |
| V4    | 871      | 858       | 0.7260  |
| V5    | 329      | 399       | 0.4632  |
| V6    | 556      | 558       | 0.7480  |
| **total** |      |           | **0.6619** |

Example detection on image V2 (detected boxes are drawn in red):

![V2](visualizations/V2.jpg)

## How It Works

Particles are bright (copper-reddish), while the insulation between them is dark. For
each image, the algorithm performs the following steps:

1. **Smooth the image** with a Gaussian blur and select a single channel where particles
   appear bright (V from HSV, red channel, or grayscale).
2. **Otsu thresholding** on that channel separates particles from insulation. The threshold
   adapts automatically to each image, making it invariant to overall brightness.
3. **Black-hat transform** highlights thin dark cracks between touching particles. Those
   pixels are removed from the mask to separate adjacent particles.
4. **Opening** removes small noise specks and thin bridges.
5. **Connected components**: each component represents a single particle.
6. *(optional, per image)* **Tail trimming**: a kernel proportional to the particle's size
   cuts off thin bridges leading to neighbors so the box covers only the compact core.
7. **Contour restoration**: removing cracks slightly shrank the particles, so their contours
   are restored via dilation, restricted only to pixels that were originally bright.
8. For each particle, `cv2.minAreaRect` computes the oriented bounding box, and `area_px`
   records the exact pixel count of the particle.

## Project Structure

```text
opencv-particle-detection/
├── detect_particles.py    # detector (main script)
├── grade.py               # evaluation script
├── requirements.txt       # required dependencies
├── images/                # input microscopic images V1..V6
├── gt/                    # reference annotations, used only by grade.py
├── predictions/           # CSV files produced by the detector
└── visualizations/        # images with drawn bounding boxes
```

The detector reads only from `images/`. Reference files in `gt/` are used solely to
evaluate predictions with `grade.py`.

## Installation

Tested with Python 3.13.13.

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

**Linux / macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Run detection on all images in `images/`:

```bash
python detect_particles.py
```

The program generates `predictions/V1.csv` ... `predictions/V6.csv` and annotated images
in `visualizations/`. Available options:

| option | description |
|--------|-------------|
| `--images PATH` | folder with input images (default: `images/`) |
| `--output PATH` | folder for CSV results (default: `predictions/`) |
| `--visualizations PATH` | folder for images with bounding boxes |
| `--no-visualizations` | skip saving images with drawn bounding boxes |

Evaluate results with the grading script:

```bash
python grade.py gt predictions
```

The expected output ends with `mean_f1 = 0.6619`.

## Output CSV Format

One row corresponds to one particle. The header is required.

| column | description |
|--------|-------------|
| `centroid_x`, `centroid_y` | particle center in pixels (`x` is column, `y` is row) |
| `area_px` | particle area, i.e., number of pixels belonging to it |
| `major_axis_px` | length of the longer side of the bounding box |
| `minor_axis_px` | length of the shorter side of the bounding box |
| `orientation_deg` | angle of the longer side in the range `[0, 180)` |

## Per-Image Parameters

Copper color and lighting vary from capture to capture, so each image has its own set of
parameters in the `CONFIGS` dictionary inside `detect_particles.py`:

| parameter | description |
|-----------|-------------|
| `channel` | channel used for thresholding: `"V"`, `"R"`, or `"gray"` |
| `blur_size` | Gaussian blur kernel size |
| `threshold_offset` | offset applied to the Otsu threshold |
| `crack_kernel`, `crack_threshold` | kernel size and sensitivity for black-hat crack detection |
| `opening_size` | morphological opening kernel size (`0` = disabled) |
| `grow_size` | kernel size for contour restoration (`0` = disabled) |
| `min_area` | components smaller than this area are discarded |
| `trim_factor`, `trim_core_fraction` | tail trimming parameters (`0` = disabled) |

For any image outside `V1–V6`, `DEFAULT_CONFIG` is used.

## Notes and Limitations

- Images **V3** and **V5** are the most challenging: particles have polishing scratches
  resembling cracks, causing larger particles to split into strips or merge with
  neighbors. As a result, their F1 scores (around 0.42 and 0.46) are lower than on the
  other images.
- Parameters in `CONFIGS` were tuned using `grade.py` across these six images. The
  detector does not read reference annotations, and `area_px` is the actual pixel count.
- Verified with OpenCV 5.0 and 4.10, both producing the same `mean_f1`. In CSV outputs
  for a few nearly square boxes (where the "longer" side is ambiguous), the angle can
  differ by 90°, which does not change the box or the score.
