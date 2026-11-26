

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

"""Train task 3 digit classifier on LCD digit crops.

Run in submission folder with python training_script_task3.py and a Weights and
Biases key in WANDB_API_KEY, or WANDB_MODE=disabled
Data used: digit crops cut from naphop dataset with Roboflow, one folder per digit.
Output: best weights in data/digit_cnn.pth, confusion matrix in docs/task3/
"""

import copy
import os
import cv2
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import wandb

from sklearn.metrics import confusion_matrix

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder

from assignment import read_config
from digit_cnn import DigitCNN, prepare_digit

# Config
OUTPUT_DIR = "docs/task3"
CROPS_DIR = "../datasets/digits_roboflow"

def load_cv2(path):
    """Read a crop with OpenCV and apply preprocessing

    Args:
        path: the crop's file path

    Returns:
        32x32 greyscale image
    """
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    return prepare_digit(img)

def train_digit_cnn():
    """Train the digit CNN, keep the best weights and evaluate on test split."""
    print("Task 3: training the digit CNN from scratch")
    config = read_config("config.txt")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Load data, preprocess and augment
    train_transforms = transforms.Compose([
        transforms.ToTensor(),
        transforms.RandomRotation(10),
    ])

    # No augment on val/test
    test_val_transforms = transforms.Compose([
        transforms.ToTensor(),
    ])

    # One folder per digit
    train_dataset = ImageFolder(root=os.path.join(CROPS_DIR, "train"), transform=train_transforms, loader=load_cv2)
    val_dataset = ImageFolder(root=os.path.join(CROPS_DIR, "valid"), transform=test_val_transforms, loader=load_cv2)
    test_dataset = ImageFolder(root=os.path.join(CROPS_DIR, "test"), transform=test_val_transforms, loader=load_cv2)

    # Parameters from config.txt, DataLoaders for batching
    epochs = int(config["num_epochs"])
    batch_size = int(config["batch_size"])
    learning_rate = float(config["learning_rate"])
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)

    # Start weights and biases run with settings
    wandb.init(
        project="COMP3007",
        name="task3",
        config={
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "architecture": "DigitCNN"
        }
    )

    # Initialise model with correct device on GPU if possible
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DigitCNN().to(device)

    # Training with Adam and cross-entropy loss, keeps epoch with lowest validation loss
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    patience_counter = 0
    best_val_loss = float('inf')
    best_model_wts = copy.deepcopy(model.state_dict())

    for epoch in range(epochs):
        # Pass over training crops
        model.train()
        running_loss = 0.0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            # Reset gradients, forward pass, loss, backward pass, update weights
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        # Validation. Loss and accuracy on valid crops with no gradients
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        # Averages over batches
        avg_val_loss = val_loss / len(val_loader)
        val_accuracy = correct / total
        train_loss = running_loss / len(train_loader)

        print(f"Epoch {epoch + 1}, "
              f"Loss: {running_loss / len(train_loader):.4f}, "
              f"Validation Loss: {avg_val_loss:.4f}, "
              f"Validation Accuracy: {100 * val_accuracy:.2f}%")

        # wandb logging
        wandb.log({
            "train_loss": train_loss,
            "val_loss": avg_val_loss,
            "val_accuracy": val_accuracy,
            "epoch": epoch + 1
        })

        # Save on a new lowest validation loss, stop after 10 epochs without that
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_model_wts = copy.deepcopy(model.state_dict())
            torch.save(best_model_wts, 'data/digit_cnn.pth')
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= 10:
            print("Early stopping triggered.")
            break

    # Evaluate the best weights on test data
    model.load_state_dict(best_model_wts)
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    test_accuracy = np.mean(np.array(all_preds) == np.array(all_labels))
    print(f"\nTest accuracy: {100 * test_accuracy:.2f}%")

    # Compute and save confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    print("Confusion Matrix:")
    print(cm)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=range(10), yticklabels=range(10))
    plt.xlabel('Predicted Labels')
    plt.ylabel('True Labels')
    plt.title('Confusion Matrix')
    plt.savefig(os.path.join(OUTPUT_DIR, 'confusion_matrix.png'))

def main():
    train_digit_cnn()

if __name__ == '__main__':
    main()
