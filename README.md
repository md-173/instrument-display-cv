# Instrument Display Reader: Blood Pressure Monitor & Thermometer CV Pipeline

An end-to-end Python computer vision pipeline that detects, deskews, segments, and reads physical **digital blood pressure monitors (BPM)** and **analogue wall thermometers** on CPU. The system combines fine-tuned **YOLOv8n** object detectors, classical **OpenCV** geometric and colour processing, and a lightweight **custom CNN** trained from scratch, chained together in memory with no intermediate disk I/O.

---

## Key Results

* **End-to-end benchmark (84 labelled images, 38 s total on CPU):**
  * **50 / 50** exact blood pressure readings (`SYS, DIA, PULSE`)
  * **20 / 20** thermometer readings within **±1 °C** of visual ground truth (**17 / 20** exact)
  * **14 / 14** negative control images rejected with **zero false outputs**
* **Validation suite (5 images, <10 s on CPU):** 100% accurate across 3 BPMs, 1 thermometer, and 1 negative control.
* **Synthetic warp stress test:** **56 / 60** warped BPM images and **15 / 15** warped thermometer images read accurately; synthetic thermometer range tests (-15 °C to 45 °C) achieved **7 / 7** exact readings (unrounded error ≤ 0.2 °C).
* **Clean class separation:** True devices scored ≥ **0.883** raw (≥ **0.826** upright) while negative images peaked at **0.020** confidence.

---

## Pipeline Architecture

```text
Input Image
   │
   ▼
[Stage 1] YOLOv8n Device Detector ──► No detection (>0.25) ──► Exit (negative)
   │
   ▼  Canny + Hough Tilt Estimation (-45° to +44°) -> Rotate -> Re-detect Tight Crop
   ├──► LCD (Portrait aspect check)
   │       │
   │       ▼
   │    [Stage 2] YOLOv8n Digit Detector -> Row Clustering & Reading-Order Sort
   │       │
   │       ▼
   │    [Stage 3] Custom 3-Layer CNN (32x32 Greyscale) -> `bpm SYS, DIA, PULSE`
   │
   └──► Thermometer (HSV red-bulb upright check)
           │
           ▼
        [Stage 2] HSV Fluid Mask + Otsu/Connected-Components Tick Spacing -> 22°C Window
           │
           ▼
        [Stage 3] Scale-Adapted Template Matching + Sub-Tick Interpolation -> `thermo TEMP`
```

### Stage Highlights
1. **Detection & Geometric Correction:** Runs a two-pass YOLOv8n detector (640 px, confidence threshold `0.25`). Inside the initial bounding box, Canny edges and a Hough transform (vote threshold at 8% of the longer box side; top 30 lines folded into `-45°` to `+44°`) estimate modal whole-degree tilt. After padding and rotation, a second YOLOv8n pass extracts a tight upright crop (falling back to the initial crop if re-detection fails, which occurred once in 96 runs). Orientation is resolved via aspect-ratio checks for LCDs and HSV red-bulb positioning for thermometers.
2. **Reading Region Segmentation:**
   * **BPM:** A fine-tuned YOLOv8n digit detector isolates individual digits, discards whole-reading boxes, splits rows at vertical gaps larger than half a digit height, and sorts each row left-to-right.
   * **Thermometer (Classical CV):** Masks red/orange fluid in HSV (`H` 170–180 or 0–30, `V ≥ 80`) to locate the tube by peak cumulative saturation. Isolates tick marks via blur, Otsu thresholding, inversion, and connected-component filtering (`width > 2 × height`) to compute median pixels per °C. A 1 °C median filter smooths the tube saturation profile to locate the steepest fluid-top transition without blurring the step edge, cropping a 22 °C window around the meniscus.
3. **Recognition & Reading Calculation:**
   * **BPM Digits:** Classifies `32 × 32` greyscale crops using a custom 3-layer CNN (`3×3` conv layers with 32, 64, and 128 channels + ReLU, two `2×2` max-pooling layers, and one fully connected layer).
   * **Thermometer:** Matches eight scale-adapted degree templates (`50` to `-20 °C`, base scale `17.7 px/°C`, resized dynamically to detected tick spacing), pairs each label with its nearest major `5 °C` tick (`> 1.5×` median tick length), and interpolates whole + fractional degrees from the label tick to the fluid top.

---

## Model Training & Evaluation

| Component | Model / Method | Dataset & Split | Training Config | Evaluation Metrics |
|---|---|---|---|---|
| **Device Detector** | Fine-tuned YOLOv8n | 84 images (74 devices, 10 negatives; 64/9/11; 5× aug incl. 90° rotations) | 50 epochs, batch 16, 640 px (best @ epoch 32) | Precision **0.977**, Recall **1.000**, mAP50 **0.995**, mAP50-95 **0.995** |
| **Digit Detector** | Fine-tuned YOLOv8n | 2,147 images (`naphop` BPM fork, 70/20/10, horizontal flips disabled) | 50 epochs, batch 16, 640 px (best @ epoch 50) | Precision **0.978**, Recall **0.963**, mAP50 **0.985**, mAP50-95 **0.857** |
| **Digit Classifier** | Custom 3-layer CNN (from scratch) | 10,620 train / 1,543 test `32×32` greyscale digit crops | Adam (`lr=1e-3`), batch 32, 10 epochs (best @ epoch 8, val loss `0.129`) | **98.51%** test accuracy (all digits > 97.7% except `9` at 95.2%); **21 / 21** validation |
| **Thermometer Reader** | Classical OpenCV + Template Matching | 8 scaled label templates (`50` to `-20 °C`) | No training required | **17 / 20** exact, **20 / 20** within ±1 °C (real); **7 / 7** exact (synthetic) |

Key data and engineering decisions:
* **90° training rotations** raised the sideways validation thermometer's detection confidence from `0.31` to `0.92`.
* **Forking the raw digit dataset** (disabling horizontal flips and rotations) prevented mislabelling asymmetric digits (`2`, `5`, `6`, `9`).
* **Direct `32×32` resizing** outperformed square padding on the digit CNN (`>98%` vs. `~97%`), and skipping Otsu box-tightening on leading `1`s avoided a test-accuracy drop (`98.05%` → `96.17%`).
* **Dynamic template scaling** eliminated distance sensitivity (unscaled templates misidentified labels on 11 of 22 crops), and pairing labels strictly to major `5 °C` ticks fixed 1 °C offset errors seen on 3 of 22 crops.

---

## Training Curves & Confusion Matrix

![Device detector training curves](docs/task1/results.png)
![Digit detector training curves](docs/task2/results.png)
![CNN digit classifier confusion matrix](docs/task3/confusion_matrix.png)

<!-- Optional: export Figures 4 & 5 from your report and uncomment below
![Validation device crops](docs/validation_crops.png)
![Digit and scale segmentation](docs/segmentation_outputs.png)
-->

---

## Known Limitations & Safety Considerations

Because optical instrument reading carries patient-safety implications, this pipeline is engineered as a **human-in-the-loop reading aid** rather than an autonomous clinical tool. Documented failure modes include:

* **Upside-down LCD ambiguity:** Aspect-ratio correction resolves tilts up to 90° (`±45°` Hough fold + portrait check), but cannot detect a 180°-inverted LCD, which will produce a silent misread without semantic range validation. (By contrast, the thermometer's HSV red-bulb check resolves all four 90° orientations accurately.)
* **Single-unit generalisation:** The device detector and thermometer templates were built around a single physical BPM and wall thermometer model; performance on other brands, layouts, or non-red thermometer fluids is untested.
* **Rotation-only deskewing:** Extreme perspective shear can distort LCD aspect ratios enough to trigger a false quarter-turn; affine/perspective rectification is a natural next step for steeper camera angles.
* **No rejection class or plausibility check:** The digit CNN assigns every crop to `0–9`, and the integrated pipeline does not yet enforce physiological range checks (e.g., `SYS > DIA`) or flag low-confidence outputs.

---

## Setup & Usage

```bash
# 1. Create and activate environment
conda create -n cv-display-reader python=3.10 -y
conda activate cv-display-reader
pip install ultralytics opencv-python torch torchvision numpy

# 2. Run the end-to-end pipeline (update script/argument names to match your repo)
python task4.py --input path/to/images --output path/to/results
```

**Output format (`imgX.txt`):**
* Blood pressure monitor: `bpm 135,93,65`
* Thermometer: `thermo 18`
* Negative image / unreadable scale: no file written

---

## Attribution

* Digit detection and classification models were trained using a clean fork of the **Blood Pressure Monitor Digit Reader** dataset by `naphop` on Roboflow Universe (`CC BY 4.0`).
