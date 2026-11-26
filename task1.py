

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
# Last Modified: 2026-07-10

"""
Task 1: Device detection and reading region extraction
YOLOv8n device detector trained on annotated photos which detects if image
is a blood pressure monitor 'lcd' or wall thermometer 'thermo'. Canny edge and Hough line
detection find the tilt of the images and this is used to rotate them upright.
Detector finds a tight box for the reading region and is cropped. Thermometer crops are rotated
so bulb is at the bottom. Image with no box is negative and has no file.

Input: Directory of images.
Output: Cropped reading region of a bpm/thermometer, saved in output/task1/, nothing saved
for negative images.
"""

import glob
import os
import statistics

import cv2
import numpy as np
from ultralytics import YOLO

OUTPUT_DIR = os.path.join("output", "task1")

def run_task1(image_path, config):
    """Entry point called by assignment.py

    Args:
        image_path: Path of input directory
        config: Dict of parameters from config file
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Find all jpg images in input directory
    images = sorted(glob.glob(os.path.join(image_path, "img*.jpg")))

    if not images:
        print("  [Task 1] No input images found.")
        return

    print(f"  [Task 1] Found {len(images)} input image(s).")

    # Load YOLO device detector
    model = YOLO(os.path.join("data", "device_detector.pt"))

    for img_file in images:
        img = cv2.imread(img_file)
        if img is None:
            print(f"  [Task 1] Could not read {img_file}. Skipping.")
            continue

        # Get image number from filename
        basename = os.path.splitext(os.path.basename(img_file))[0]
        img_num = basename.replace("img", "")

        # Detect device and get upright crop or print if negative img
        found = extract_reading_region(model, img)
        if found is None:
            print(f"  [Task 1] {basename}.jpg -> NEGATIVE (no output)")
            continue

        # Save crop and print details
        name, crop, conf, angle = found
        out_name = f"{name}{img_num}.png"
        print(f"  [Task 1] {basename}.jpg -> {name.upper()} {conf:.2f}, tilt {angle:+d} deg -> {out_name}")

        save_output(os.path.join(OUTPUT_DIR, out_name), crop, output_type='image')

def extract_reading_region(model, img):
    """Find device and return upright reading region

    Args:
        model: YOLO device detector
        img: BGR image

    Returns:
        (name, crop, confidence, tilt): name of 'lcd' | 'thermo' with upright crop
        or None if negative image
    """
    # Find rough box for screen or thermometer
    rough_box = predict_device(model, img)
    if rough_box is None:
        return None

    # Find the angle of the device in the box and rotate image upright
    angle = find_angle(img, rough_box[1])
    upright = rotate_image(img, angle)

    # Find a tight box of device on rotated image
    tight_box = predict_device(model, upright)
    if tight_box is None:
        angle, upright, tight_box = 0, img, rough_box

    # Create crop, turn thermo or lcd upright
    name, (x1, y1, x2, y2), conf = tight_box
    crop = upright[y1:y2, x1:x2]
    if name == "lcd" and crop.shape[0] < crop.shape[1]:
        crop = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE if angle > 0 else cv2.ROTATE_90_COUNTERCLOCKWISE)
    if name == "thermo":
        crop = turn_thermometer(crop)
    return name, crop, conf, angle

def predict_device(model, img):
    """Device detector returns most confident box of input image

    Args:
        model: YOLO device detector
        img: BGR image

    Returns:
        (name, (x1, y1, x2, y2), confidence): name 'lcd' | 'thermo'. None return for negatives
    """
    # Make prediction on img with device detector model, at size of training images,
    # with at most 1 box, as 1 device per photo.
    results = model.predict(
        source=img,
        imgsz=640,
        conf=0.25,
        max_det=1,
        save=False,
        show=False,
        verbose=False,
    )

    result = results[0]

    # Return box's name, corners and score
    for box in result.boxes:
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        return model.names[cls_id], (x1, y1, x2, y2), conf
    return None

def find_angle(img, box):
    """Estimate the tilt of the device from the straight edges in box

    Args:
        img: BGR image
        box: (x1, y1, x2, y2) corners of box

    Returns:
        Tilt of device from -45 to 44, 0 if no lines found
    """
    # Find canny edges and Hough Lines inside box
    x1, y1, x2, y2 = box
    gray = cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, threshold1=100, threshold2=200)
    lines = cv2.HoughLines(image=edges, rho=1, theta=np.pi / 180, threshold=int(0.08 * max(gray.shape)))
    if lines is None:
        return 0

    # Tilt of the 30 strongest lines
    tilts = []
    for i in range(0, min(len(lines), 30)):
        theta = lines[i][0][1]   # Get the angle of line i
        tilts.append(round((np.degrees(theta) + 45) % 90 - 45))

    # Return most common tilt angle
    return statistics.mode(tilts)

def rotate_image(img, angle):
    """Rotate img at centre without removing corners

    Args:
        img: BGR photo
        angle: degrees anticlockwise

    Returns:
        Rotated photo padded with black border to keep corners
    """
    # Add black border so corners remain when img rotated
    rows, cols, _ = img.shape
    pad = int(np.hypot(rows, cols) - min(rows, cols)) // 2
    img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT)

    # Find centre of padded image
    rows, cols, _ = img.shape
    center = (cols // 2, rows // 2)

    # Create rotation matrix and rotate photo at centre
    R = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(img, R, (cols, rows))

def turn_thermometer(crop):
    """Turn a thermometer the right way up if on its side or upside down

    Args:
        crop: BGR thermometer image

    Returns:
        Crop of thermometer facing correct way up
    """
    # If on the side rotate to vertical facing
    if crop.shape[0] < crop.shape[1]:
        crop = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)

    # red mask in HSV (both ends of hue scale)
    img_hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    red = cv2.inRange(img_hsv, (0, 90, 60), (10, 255, 255)) | cv2.inRange(img_hsv, (170, 90, 60), (180, 255, 255))

    # If the widest row is in the top half of crop, flip
    widest_row = int(np.argmax(np.sum(red, axis=1)))
    if widest_row < crop.shape[0] / 2:
        crop = cv2.rotate(crop, cv2.ROTATE_180)
    return crop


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
