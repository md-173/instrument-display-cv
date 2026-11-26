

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
Task 3: Reading recognition and calculation
BPM: Each digit image classified by CNN digit_cnn.py. Weights in data/digit_cnn.pth, trained
by training_script_task3.py.
Thermometer: Fluid, tube, tick marks and fluid top are calculated with task2 functions. Printed number
next to scale is identified with template matching against the labels in data/thermo_labels. Ticks
are counted down from that label to the fluid's top, added to fraction of where it sits between two ticks
to find the temperature.

Input: Directory with lcdX/ and/or thermoX/ containing BPM digits and thermometer crops.
Output: For each BPM digit image a text file containing the recognised digit, saved at output/task3/lcdX/
        For thermometer, a text file t.txt containing estimated temperature, saved at output/task3/thermoX/
"""

import os
import glob
import cv2
import torch
import numpy as np

from digit_cnn import load_model, predict_digit
from task2 import find_fluid_and_tube, find_scale, find_fluid_top

OUTPUT_DIR = os.path.join("output", "task3")

def run_task3(image_path, config):
    """Entry point called by assignment.py.

    Args:
        image_path: Path to the input directory for this task.
        config: Dictionary of configuration parameters from config.txt.
    """

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Find all sub-directories in the input directory
    if not os.path.isdir(image_path):
        print(f"  [Task 3] Input path does not exist: {image_path}")
        return

    sub_dirs = sorted([
        d for d in os.listdir(image_path)
        if os.path.isdir(os.path.join(image_path, d))
    ])

    if not sub_dirs:
        print("  [Task 3] No sub-directories found in input.")
        return

    print(f"  [Task 3] Found {len(sub_dirs)} sub-directory(ies).")

    # Sub-directory prefix says which function to run
    for dname in sub_dirs:
        sub_dir_path = os.path.join(image_path, dname)

        if dname.startswith("lcd"):
            recognise_lcd_digits(sub_dir_path, dname)
        elif dname.startswith("thermo"):
            calculate_temperature(sub_dir_path, dname)
        else:
            print(f"  [Task 3] Unknown sub-directory: {dname}. Skipping.")

def recognise_lcd_digits(sub_dir_path, lcd_name):
    """Classify every digit image with CNN and write text file for each

    Args:
        sub_dir_path: lcdX input directory
        lcd_name: output sub-directory name
    """
    out_dir = os.path.join(OUTPUT_DIR, lcd_name)

    digit_files = sorted(glob.glob(os.path.join(sub_dir_path, "d*.png")))

    if not digit_files:
        print(f"  [Task 3] {lcd_name}: no digit images found.")
        return

    # Load CNN
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(os.path.join("data", "digit_cnn.pth"), device)

    # Classify each crop and write the digit
    for dfile in digit_files:
        dname = os.path.splitext(os.path.basename(dfile))[0]

        img = cv2.imread(dfile)
        if img is None:
            print(f"  [Task 3] {lcd_name}/{dname}: Skipped, image unreadable")
            continue

        digit = predict_digit(model, img, device)

        save_output(os.path.join(out_dir, f"{dname}.txt"), str(digit), output_type='txt')

    print(f"  [Task 3] {lcd_name}: recognised {len(digit_files)} digit(s) -> {out_dir}/")

def calculate_temperature(sub_dir_path, thermo_name):
    """Read t.png and write text file with reading

    Args:
        sub_dir_path: Input directory with t.png
        thermo_name: output sub-directory name
    """
    out_dir = os.path.join(OUTPUT_DIR, thermo_name)

    # Check t.png exists
    t_path = os.path.join(sub_dir_path, "t.png")
    if not os.path.isfile(t_path):
        print(f"  [Task 3] {thermo_name}: t.png not found. Skipping.")
        return

    # Read scale, no file written if unreadable
    temperature = read_thermometer(cv2.imread(t_path))
    if temperature is None:
        print(f"  [Task 3] {thermo_name}: scale not read. Skipping.")
        return

    save_output(os.path.join(out_dir, "t.txt"), str(temperature), output_type='txt')

    print(f"  [Task 3] {thermo_name}: estimated temperature = {temperature}")

def read_thermometer(img):
    """Read temperature from the scale crop

    Args:
        img: BGR scale crop

    Returns:
        Temperature as integer or None if not found"""
    # Find fluid, tube, ticks and fluid top with task 2 functions
    h = img.shape[0]
    fluid, tube_x = find_fluid_and_tube(img)
    ticks, tick_gap = find_scale(img, tube_x, h)
    if tick_gap is None:
        return None
    fluid_top = find_fluid_top(fluid, tube_x, ticks, tick_gap)
    tick_rows = [row for row, left, width in ticks]

    # Find the best matching number left of ticks, and its row
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    tick_left = min(left for row, left, width in ticks)
    label_value, label_row = find_label(gray[:, :tick_left], tick_gap)
    if label_value is None:
        return None

    # Find the tick of the best match label
    widths = [width for row, left, width in ticks]
    long_tick_rows = [row for row, left, width in ticks if width > 1.5 * np.median(widths)]
    label_tick = min(long_tick_rows, key=lambda row: abs(row - label_row))

    # Count the ticks down to the tick above the fluid top, plus fraction of the next gap
    above = max(row for row in tick_rows if row <= fluid_top)
    below = min(row for row in tick_rows if row > fluid_top)
    ticks_down = round((above - label_tick) / tick_gap)
    fraction = (fluid_top - above) / (below - above)
    temperature = label_value - ticks_down - fraction

    return int(round(temperature))

def find_label(labels, tick_gap):
    """Identify printed number near fluid top with template matching

    Args:
        labels: grayscale image of section left of tick marks
        tick_gap: Pixels per degree

    Returns:
        (value, row): Best-matching label's value and centre row, (None, 0) if no template fits
    """
    # Check every label for similarity and return the best with its row
    best_score, best_value, label_row = 0, None, 0
    # Scale for templates, as one degree is 17.7 px in the label images
    scale = tick_gap / 17.7
    for value in [50, 40, 30, 20, 10, 0, -10, -20]:
        # Label picture in grey and at image scale
        template = cv2.imread(os.path.join("data", "thermo_labels", f"{value}.png"), cv2.IMREAD_GRAYSCALE)
        template = cv2.resize(template, None, fx=scale, fy=scale)
        h, w = template.shape[:2]
        if h >= labels.shape[0] or w >= labels.shape[1]:
            continue

        # Slide over strip, get best score and location
        result = cv2.matchTemplate(labels, template, cv2.TM_CCOEFF_NORMED)
        _, score, _, (x, y) = cv2.minMaxLoc(result)
        if score > best_score:
            best_score, best_value, label_row = score, value, y + h / 2
    return best_value, label_row

def save_output(output_path, content, output_type='txt'):
    """Save a text file or image to the given path, creating directories as needed.

    Args:
        output_path: path to write file
        content: text/image to save
        output_type: txt or image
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
