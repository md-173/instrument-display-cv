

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

"""Digit CNN used by training script and tasks 3 and 4. Every crop is preprocessed
to greyscale and resized to 32x32."""

import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms


class DigitCNN(nn.Module):
    """CNN with a single channel greyscale input. Three 3x3 convolutions,
    two 2x2 max-pools and a fully connected layer"""
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(128 * 8 * 8, 10)

    def forward(self, x):
        """Compute class scores for batch of images

        Args:
            x: batch of greyscale 32x32 digit crops.

        Returns:
           Ten scores per crop, one per digit, highest is prediction """
        # Convolution, ReLU and pooling: 32x32 -> 16x16 -> 8x8
        x = F.relu(self.conv1(x))
        x = self.pool(x)
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        x = F.relu(self.conv3(x))
        # Flatten and classify
        x = x.view(-1, 128 * 8 * 8)
        x = self.fc1(x)
        return x

def prepare_digit(img):
    """Preprocess one digit crop with greyscale and resize

    Args:
        img: BGR crop

    Returns:
        32x32 greyscale image
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (32, 32))

def predict_digit(model, img, device):
    """Classify one digit crop with trained CNN

    Args:
        model: Digit CNN
        img: BGR crop
        device: torch device for model

    Returns:
        The digit as an int
    """
    # Preprocess crop and add batch dimension
    transform = transforms.ToTensor()
    inputs = prepare_digit(img)
    inputs = transform(inputs)
    inputs = inputs.unsqueeze(0)
    inputs = inputs.to(device)
    # Forward pass without gradients, highest score is digit
    with torch.no_grad():
        outputs = model(inputs)
        _, predicted = torch.max(outputs.data, 1)
    return predicted.item()

def load_model(path, device):
    """Build CNN and load trained weights.

    Args:
        path: saved weight file (data/digit_cnn.pth)
        device: torch device to load model on

    Returns:
        DigitCNN ready for predict_digit()
    """
    model = DigitCNN().to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    return model
