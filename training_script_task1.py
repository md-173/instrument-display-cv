

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


# Author: Michael Durkan
# Last Modified: 2026-05-10

"""Train Task 1 device detector, a YOLOv8n fine-tuned on device photos.

Run in submission folder with python training_script_task1.py
Data used: Roboflow export of 74 provided photos plus 10 added negatives,
classes lcd and thermo, training photos augmented into 5 copies with brightness changes,
small rotations and quarter turns.
Output: best weights in data/device_detector.pt, training plots and test detections in docs/task1/.
"""

import glob
import os
import shutil
import cv2
from ultralytics import YOLO

# Config
DATA_YAML = os.path.abspath("../datasets/devices_v4/data.yaml")
TEST_IMAGES = "../datasets/devices_v4/test/images"
OUTPUT_DIR = "docs/task1"

EPOCHS = 50
BATCH = 16
IMGSZ = 640
CONF = 0.25

# Training
def train():
    """Fine-tune pretrained YOLOv8n on device images.

    Returns:
        Trained YOLO model
    """
    model = YOLO("yolov8n.pt")

    model.train(
        data=DATA_YAML,
        epochs=EPOCHS,
        batch=BATCH,
        imgsz=IMGSZ,
        project="../runs/task1",
        workers=2,
    )

    return model

# Save training plots at docs/task1/
def save_plots(run_dir):
    """Copy training plots and results into docs/task1/

    Args:
        run_dir: ultralytics run folder
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    plots = [
        "results.png",
        "confusion_matrix.png",
        "confusion_matrix_normalized.png",
        "F1_curve.png",
        "P_curve.png",
        "R_curve.png",
        "PR_curve.png",
        "val_batch0_pred.jpg",
        "val_batch0_labels.jpg",
        "results.csv",
    ]

    # Copy every file the run produced
    for name in plots:
        src = os.path.join(run_dir, name)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(OUTPUT_DIR, name))
            print(f"  Saved: {name}")

# Inference on test images
def predict(model):
    """Run trained detector on 10 test images and save with boxes

    Args:
        model: trained YOLO model
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Sort image paths
    paths = sorted(glob.glob(os.path.join(TEST_IMAGES, "*")))[:10]

    for img_path in paths:
        img = cv2.imread(img_path)
        if img is None:
            continue

        # Detect devices
        results = model.predict(
            source=img_path,
            imgsz=IMGSZ,
            conf=CONF,
            max_det=10,
            save=False,
            show=False,
            verbose=False,
        )

        result = results[0]

        # Draw bounding boxes
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            label = f"{model.names[cls_id]} {conf:.2f}"

            # Green box with black text
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            (tw, th), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )
            cv2.rectangle(img, (x1, y1 - th - 6), (x1 + tw + 4, y1),
                          (0, 255, 0), cv2.FILLED)
            cv2.putText(img, label, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        # Save annotated image
        fname = os.path.splitext(os.path.basename(img_path))[0]
        out_path = os.path.join(OUTPUT_DIR, f"{fname}_detected.png")
        cv2.imwrite(out_path, img)
        print(f"  {os.path.basename(img_path)}: "
              f"{len(result.boxes)} detection(s)")

    print(f"\nAnnotated images saved to {OUTPUT_DIR}/")


def main():
    """Train, copy best weights to data/, save plots and run test predictions"""
    # Train
    print("=" * 50)
    print("Training YOLOv8")
    print("=" * 50)
    model = train()

    # The trained model's best weights copied to data/
    best = model.trainer.best
    print(f"\nBest weights: {best}")
    shutil.copy2(best, "data/device_detector.pt")
    print("Copied to data/device_detector.pt")

    # Reload best weights for inference
    model = YOLO(best)

    # Copy training plots to docs/task1/
    print("\nSaving training plots...")
    run_dir = os.path.dirname(os.path.dirname(best))
    save_plots(run_dir)

    # Predict on test images
    print("\n" + "=" * 50)
    print("Inference on test images")
    print("=" * 50)
    predict(model)


if __name__ == "__main__":
    main()
