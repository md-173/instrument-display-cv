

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

"""
Task 4: Complete Perception Pipeline
Find the device of each imgX.jpg with task1 extract_reading_region(), returning the upright
crop of its reading region.
Blood Pressure Monitor: Task 2 detect_digits() and reading_order_rows() provide the digit boxes in rows.
predict_digit() of the cnn model classifies each box, with the three rows being SYS, DIA and PULSE.
Thermometer: Task 2 thermo_crop() crops the scale at the fluid top and task 3 read_thermometer()
gets the value.
Negative images return no file.

Input: Directory of images
Output: Text file with 'bpm SYS,DIA,PULSE' or 'thermo TEMP' saved at output/task4/ for each positive
image.
"""

import os
import glob
import cv2
import torch
from ultralytics import YOLO

from digit_cnn import load_model, predict_digit
from task1 import extract_reading_region
from task2 import detect_digits, reading_order_rows, thermo_crop
from task3 import read_thermometer


OUTPUT_DIR = os.path.join("output", "task4")


def run_task4(image_path, config):
    """Entry point called by assignment.py

    Args:
        image_path: Path to input directory for task.
        config: Dictionary of config parameters from config.txt
    """
    # Find all jpg images in input dir
    images = sorted(glob.glob(os.path.join(image_path, "img*.jpg")))

    if not images:
        print(" [Task 4] No input images found.")
        return

    print(f" [Task 4] Found {len(images)} input image(s).")

    # Load three models: device detector, digit detector and digit CNN
    device_model = YOLO(os.path.join("data", "device_detector.pt"))
    digit_model = YOLO(os.path.join("data", "digit_detector.pt"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cnn = load_model(os.path.join("data", "digit_cnn.pth"), device)

    for img_file in images:
        basename = os.path.splitext(os.path.basename(img_file))[0]

        img = cv2.imread(img_file)
        if img is None:
            print(f" [Task 4] Could not read {img_file}. Skipping.")
            continue

        # Task 1: Detect device and extract reading region
        found = extract_reading_region(device_model, img)
        if found is None:
            # Negative: produce no output
            print(f" [Task 4] {basename}.jpg -> NEGATIVE (no output)")
            continue

        name, crop, conf, angle = found
        if name == "thermo":
            # Thermometer: Task 2 crop, task 3 reading
            found = thermo_crop(crop)
            reading = read_thermometer(found[0]) if found else None
            if reading is None:
                print(f" [Task 4] {basename}.jpg -> thermometer scale not read (no output)")
                continue
            line = f"thermo {reading}"
            print(f" [Task 4] {basename}.jpg -> {line}")
        else:
            # BPM: Task 2 and 3 on LCD crop
            reading = read_bpm(digit_model, cnn, device, crop)
            line = f"bpm {reading}"
            print(f" [Task 4] {basename}.jpg -> {line}")

        save_output(os.path.join(OUTPUT_DIR, f"{basename}.txt"), line, output_type='txt')

def read_bpm(digit_model, cnn, device, lcd):
    """Read LCD of bpm crop.

    Args:
        digit_model: YOLO digit detector
        cnn: digit CNN
        device: torch device for CNN
        lcd: BGR LCD crop

    Returns:
        'SYS,DIA,PULSE': number for each row
    """
    rows = reading_order_rows(detect_digits(digit_model, lcd))
    numbers = []
    for row in rows:
        numbers.append("".join(str(predict_digit(cnn, lcd[y1:y2, x1:x2], device)) for x1, y1, x2, y2 in row))
    return ",".join(numbers)

def save_output(output_path, content, output_type='txt'):
    """Save a text file or image to the given path, creating directories as needed.

    Args:
        output_path: path to write the file.
        content: text or image to save
        output_type: 'txt' or 'image'
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    if output_type == 'txt':
        with open(output_path, 'w') as f:
            f.write(content)
        print(f"Text file saved at: {output_path}")
    elif output_type == 'image':
        cv2.imwrite(output_path, content)
        print(f"Image saved at: {output_path}")
    else:
        print("Unsupported output type. Use 'txt' or 'image'.")
