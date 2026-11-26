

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
# Last Modified: 2026-06-10

"""Task 2: Reading Region Segmentation
BPM images: YOLOv8n digit detector finds the digits on each screen, and they
are sorted in top to bottom rows containing digits left to right. All digits are cropped
and saved.
Thermometer images: Fluid found by its HSV colour, ticks found with otsu thresholding and
connected components, and top of fluid found where tube colour rises the most. Crop is 11 degrees
above and below fluid top point.

Input: Directory with lcd and/or thermometer images.
Output: Digit images in reading order for each lcdX.png, saved in output/task2/lcdX/
        Scale image t.png for each thermoX.png, saved under output/task2/thermoX/
"""

import glob
import os

import cv2
import numpy as np
from ultralytics import YOLO

OUTPUT_DIR = os.path.join("output", "task2")

def run_task2(image_path, config):
    """Entry point called by assignment.py.

    Args:
        image_path: Path to the input directory for task.
        config: Configuration parameters from config.txt
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Find all PNG files in the input directory
    png_files = sorted(glob.glob(os.path.join(image_path, "*.png")))

    if not png_files:
        print("  [Task 2] No input images found.")
        return

    print(f"  [Task 2] Found {len(png_files)} input image(s).")

    for fpath in png_files:
        fname = os.path.basename(fpath)
        base_name = os.path.splitext(fname)[0]

        img = cv2.imread(fpath)
        if img is None:
            print(f"  [Task 2] Could not read {fname}. Skipping.")
            continue

        if fname.startswith("lcd"):
            segment_lcd(img, base_name)
        elif fname.startswith("thermo"):
            segment_thermo(img, base_name)
        else:
            print(f"  [Task 2] Unknown file type: {fname}. Skipping.")

def segment_lcd(img, lcd_name):
    """Detect digits, put in reading order, and save each under formatted names

    Args:
        img: BGR LCD crop
        lcd_name: output directory name
    """
    sub_dir = os.path.join(OUTPUT_DIR, lcd_name)

    # Load detector and find digit boxes
    model = YOLO(os.path.join("data", "digit_detector.pt"))
    boxes = detect_digits(model, img)

    if not boxes:
        print(f"  [Task 2] {lcd_name}: no digits found.")
        return

    # Give digits numbered names in reading order and save the crops
    d = 0
    for row in reading_order_rows(boxes):
        for x1, y1, x2, y2 in row:
            d += 1
            digit_img = img[y1:y2, x1:x2]

            save_output(os.path.join(sub_dir, f"d{d}.png"), digit_img, output_type='image')

    print(f"  [Task 2] {lcd_name}: saved {len(boxes)} digit images to {sub_dir}/")

def detect_digits(model, img):
    """Digit detect on the lcd crop

    Args:
        model: YOLO digit detector
        img: BGR LCD crop

    Returns:
        Digit Box list (x1, y1, x2, y2)
    """
    # Make prediction on img with digit detector model
    results = model.predict(
        source=img,
        imgsz=640,
        conf=0.25,
        max_det=20,
        save=False,
        show=False,
        verbose=False,
    )

    result = results[0]

    # Return digit boxes, skip class 10 boxes drawn around whole reading
    boxes = []
    for box in result.boxes:
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
        cls_id = int(box.cls[0])
        if model.names[cls_id] == "10":
            continue
        boxes.append((x1, y1, x2, y2))
    return boxes

def reading_order_rows(boxes):
    """Sort digits into top to bottom rows, with each row sorted left to right

    Args:
        boxes: list of (x1, y1, x2, y2)

    Returns:
        List of rows, with each row sorted left to right"""
    rows = []
    prev_top = None

    # Go through boxes sorted by their top y coord
    for box in sorted(boxes, key=lambda b: b[1]):
        x1, y1, x2, y2 = box

        # Add to new row list if cur digit is half a digit lower
        # otherwise add to cur row
        if prev_top is None or y1 - prev_top > (y2 - y1) / 2:
            rows.append([])
        rows[-1].append(box)
        prev_top = y1

    # Return the rows list with each row sorted by x1
    return [sorted(row) for row in rows]

def find_fluid_and_tube(img):
    """Find red fluid and tube column of thermometer image

    Args:
        img: BGR thermometer image

    Returns:
        fluid: greyscale image with fluid pixels red saturation as brightness
        tube_x: x position of the tube
    """
    h, w = img.shape[:2]

    # Mask red/orange fluid in HSV keeping fluid pixel saturation and dropping dark ink
    img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    red = cv2.inRange(img_hsv, (0, 0, 80), (30, 255, 255)) | cv2.inRange(img_hsv, (170, 0, 80), (180, 255, 255))
    fluid = np.where(red > 0, img_hsv[:, :, 1], 0)

    # Tube is the brightest column in the middle third of fluid image
    middle = fluid[h // 3:2 * h // 3, w // 3:2 * w // 3]
    columns = np.sum(middle, axis=0)
    tube_x = w // 3 + np.argmax(columns)

    return fluid, tube_x

def find_scale(img, tube_x, strip_bottom):
    """Find celsius tick marks on thermometer via blob analysis.

    Args:
        img: BGR thermometer image
        tube_x: x position of the tube
        strip_bottom: bottom row to check for ticks

    Returns:
        ticks: (centre row, left column, width) of ticks, top to bottom
        tick_gap: median tick spacing, or None
    """
    # Celsius ticks become white blobs. Strip left of tube blurred, thresholded, inverted
    w = img.shape[1]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    strip = gray[:strip_bottom, tube_x - w // 4:tube_x]
    blur = cv2.GaussianBlur(strip, (5, 5), 0)
    # Otsu picks threshold between ink and plastic, plastic white, ink black
    _, white = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ink = cv2.bitwise_not(white)
    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(ink, connectivity=8)

    # Keep the blobs that are ticks
    ticks = []
    for k in range(1, num_labels):
        x, y, bw, bh, area = stats[k]
        # Only keep flat blobs not touching top/bottom of strip
        if bw > 2 * bh and y + bh < strip.shape[0] and y > 0:
            ticks.append((centroids[k][1], tube_x - w // 4 + x, bw))
    ticks.sort()

    # Calculate pixels per degree
    if len(ticks) < 2:
        return ticks, None
    tick_gap = np.median(np.diff([row for row, left, width in ticks]))

    return ticks, tick_gap

def find_fluid_top(fluid, tube_x, ticks, tick_gap):
    """Find row of fluid's top

    Args:
        fluid: saturation map
        tube_x: x position of tube
        ticks: list of ticks
        tick_gap: pixels per degree

    Returns:
        Row of the fluid's top
    """
    # Strip of tube from first tick to last
    w = fluid.shape[1]
    top_tick_row, bottom_tick_row = int(ticks[0][0]), int(ticks[-1][0])
    fluid_strip = fluid[top_tick_row:bottom_tick_row, tube_x - w // 16:tube_x + w // 16]

    # Strongest pixel in each row, smoothed over one degree
    half_tick_gap = int(tick_gap / 2)
    row_saturation = np.max(fluid_strip, axis=1)
    smooth_row_saturation = np.float32(cv2.medianBlur(row_saturation, 2 * half_tick_gap + 1))

    # Ratio of saturation from row with row one degree above it
    saturation_ratio = smooth_row_saturation[2 * half_tick_gap:] / (smooth_row_saturation[:-2 * half_tick_gap] + 1)

    return top_tick_row + half_tick_gap + int(np.argmax(saturation_ratio))

def thermo_crop(img):
    """Crop thermometer around the fluid top

    Args:
        img: BGR thermometer crop

    Returns:
        (crop, fluid_top, tick_gap)
    """
    # Find the fluid, tube, scale and fluid top
    h = img.shape[0]
    fluid, tube_x = find_fluid_and_tube(img)
    ticks, tick_gap = find_scale(img, tube_x, 3 * h // 4)
    if tick_gap is None:
        return None
    fluid_top = find_fluid_top(fluid, tube_x, ticks, tick_gap)

    # Crop 22 degrees of scale focused on fluid's top
    crop_height = int(22 * tick_gap)
    y = fluid_top - crop_height // 2
    return img[y:y + crop_height, :], fluid_top, tick_gap

def segment_thermo(img, thermo_name):
    """Crop the scale around fluid top and save image

    Args:
        img: BGR thermometer crop
        thermo_name: output subdirectory name
    """
    sub_dir = os.path.join(OUTPUT_DIR, thermo_name)

    found = thermo_crop(img)
    if found is None:
        print(f"  [Task 2] {thermo_name}: no scale marks found.")
        return
    crop, fluid_top, tick_gap = found

    save_output(os.path.join(sub_dir, "t.png"), crop, output_type='image')
    print(f"  [Task 2] {thermo_name}: fluid top at row {fluid_top}, {tick_gap:.1f} px per degree; saved t.png to {sub_dir}/")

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
