"""
Train a simplified PointNet classifier on the Sydney Urban Objects dataset,
using the dataset's official fold-based split to avoid instance leakage.
Classes: person (pedestrian) vs vehicle (car/van/4wd/truck/bus/ute).
"""

import os
import glob
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

DATASET_ROOT = "/root/sydney_dataset/sydney-urban-objects-dataset"
OBJECTS_DIR = os.path.join(DATASET_ROOT, "objects")
FOLDS_DIR = os.path.join(DATASET_ROOT, "folds")
NUM_POINTS = 128
BATCH_SIZE = 16
EPOCHS = 40
LEARNING_RATE = 1e-3
MODEL_OUT_PATH = "/root/sydney_dataset/person_vehicle_classifier.pt"

VAL_FOLD = "fold3.txt"
TRAIN_FOLDS = ["fold0.txt", "fold1.txt", "fold2.txt"]

VEHICLE_CLASSES = {"car", "van", "4wd", "truck", "bus", "ute"}
PERSON_CLASSES = {"pedestrian"}

BIN_DTYPE = np.dtype(dict(
    names=['t', 'intensity', 'id', 'x', 'y', 'z', 'azimuth', 'range', 'pid'],
    formats=['int64', 'uint8', 'uint8', 'float32', 'float32', 'float32', 'float32', 'float32', 'int32']
))


def load_fold_filenames(fold_files):
    names = set()
    for ff in fold_files:
        path = os.path.join(FOLDS_DIR, ff)
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    names.add(line)
    return names


class SydneyObjectsDataset(Dataset):
    def __init__(self, allowed_filenames, num_points=NUM_POINTS):
        self.num_points = num_points
        self.samples = []

        for f in glob.glob(os.path.join(OBJECTS_DIR, "*.bin")):
            filename = os.path.basename(f)
            if filename not in allowed_filenames:
                continue

            class_name = filename.split(".")[0]
            if class_name in PERSON_CLASSES:
                self.samples.append((f, 0))
            elif class_name in VEHICLE_CLASSES:
                self.samples.append((f, 1))

        print(f"  loaded {len(self.samples)} samples "
              f"({sum(1 for _, l in self.samples if l == 0)} person, "
              f"{sum(1 for _, l in self.samples if l == 1)} vehicle)")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        filepath, label = self.samples[idx]

        data = np.fromfile(filepath, BIN_DTYPE)
        points = np.vstack([data['x'], data['y'], data['z']]).T.astype(np.float32)

        centroid = points.mean(axis=0)
        points = points - centroid
        scale = np.max(np.linalg.norm(points, axis=1))
        if scale > 0:
            points = points / scale

        n = points.shape[0]
        if n >= self.num_points:
            choice = np.random.choice(n, self.num_points, replace=False)
        else:
            choice = np.random.choice(n, self.num_points, replace=True)
        points = points[choice, :]

        return torch.from_numpy(points).float(), label


class SimplePointNet(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.conv1 = nn.Conv1d(3, 64, 1)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.conv3 = nn.Conv1d(128, 256, 1)
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(256)

        self.fc1 = nn.Linear(256, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, num_classes)
        self.bn4 = nn.BatchNorm1d(128)
        self.bn5 = nn.BatchNorm1d(64)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        x = x.transpose(1, 2)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = torch.max(x, 2)[0]
        x = F.relu(self.bn4(self.fc1(x)))
        x = self.dropout(x)
        x = F.relu(self.bn5(self.fc2(x)))
        x = self.fc3(x)
        return x


def train():
    train_filenames = load_fold_filenames(TRAIN_FOLDS)
    val_filenames = load_fold_filenames([VAL_FOLD])

    overlap = train_filenames & val_filenames
    print(f"Train/val filename overlap: {len(overlap)} (should be 0)")

    print("Train set:")
    train_set = SydneyObjectsDataset(train_filenames)
    print("Val set:")
    val_set = SydneyObjectsDataset(val_filenames)

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False)

    device = torch.device("cpu")
    model = SimplePointNet(num_classes=2).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        for points, labels in train_loader:
            points, labels = points.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(points)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for points, labels in val_loader:
                points, labels = points.to(device), labels.to(device)
                outputs = model(points)
                predicted = torch.argmax(outputs, dim=1)
                correct += (predicted == labels).sum().item()
                total += labels.size(0)

        val_acc = correct / total if total > 0 else 0.0
        print(f"Epoch {epoch+1:3d}/{EPOCHS}  loss={total_loss/len(train_loader):.4f}  val_acc={val_acc:.3f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), MODEL_OUT_PATH)

    print(f"\nTraining complete. Best val accuracy (on held-out fold, no leakage): {best_val_acc:.3f}")
    print(f"Model saved to: {MODEL_OUT_PATH}")


if __name__ == "__main__":
    train()
