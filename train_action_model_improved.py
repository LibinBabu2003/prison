import os
import glob
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from collections import Counter

# ======================
# CONFIG
# ======================
SKELETON_DIR = "skeletons"
T = 60
STRIDE = 10
MIN_FRAMES = 120
MAX_WINDOWS_PER_VIDEO = 200
BATCH = 64
EPOCHS = 25
LR = 1e-3
NUM_CLASSES = 4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CLASS_MAP = {
    "lying": 0,
    "sleeping": 1,
    "fighting": 2,
    "hanging": 3,
}

# ======================
# Dataset
# ======================
class SkeletonWindowDataset(Dataset):
    def __init__(self, files, T=30, stride=5, augment=False):
        self.samples = []
        self.labels = []
        self.augment = augment
        self.T = T

        for path in files:
            name = os.path.basename(path)
            cls_name = name.split("__")[0]
            if cls_name not in CLASS_MAP:
                continue
            y = CLASS_MAP[cls_name]

            data = np.load(path)  # (N, D)
            if data.shape[0] < MIN_FRAMES:
                continue

            N, D = data.shape
            windows = []
            for i in range(0, N - T + 1, stride):
                windows.append(data[i:i+T])

            if len(windows) == 0:
                continue

            if len(windows) > MAX_WINDOWS_PER_VIDEO:
                windows = random.sample(windows, MAX_WINDOWS_PER_VIDEO)

            for w in windows:
                self.samples.append(w.astype(np.float32))
                self.labels.append(y)

        self.samples = np.array(self.samples)
        self.labels = np.array(self.labels)

        print("Loaded samples:", len(self.labels))
        print("Class counts:", Counter(self.labels))

    def __len__(self):
        return len(self.labels)

    def _augment(self, x):
        if random.random() < 0.7:
            x = x + np.random.normal(0, 0.02, size=x.shape).astype(np.float32)

        if random.random() < 0.3:
            mask = np.random.rand(len(x)) > 0.1
            x2 = x[mask]
            if len(x2) < self.T:
                pad = self.T - len(x2)
                x2 = np.pad(x2, ((0, pad), (0, 0)), mode='edge')
            x = x2[:self.T]

        if random.random() < 0.3:
            D = x.shape[1]
            num_joints = D // 2
            for _ in range(4):
                j = random.randrange(0, num_joints) * 2
                x[:, j:j+2] = 0.0

        return x

    def __getitem__(self, idx):
        x = self.samples[idx]
        y = self.labels[idx]
        if self.augment:
            x = self._augment(x.copy())
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.long)

# ======================
# Model
# ======================
class TCN(nn.Module):
    def __init__(self, D, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(D, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.5),

            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.5),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        x = x.permute(0, 2, 1)  # (B, D, T)
        x = self.net(x)
        x = self.head(x)
        return x

# ======================
# Load data
# ======================
all_files = glob.glob(os.path.join(SKELETON_DIR, "*.npy"))
train_files, val_files = train_test_split(all_files, test_size=0.25, random_state=42, shuffle=True)

train_ds = SkeletonWindowDataset(train_files, T=T, stride=STRIDE, augment=True)
val_ds   = SkeletonWindowDataset(val_files,   T=T, stride=STRIDE, augment=False)

train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True)
val_loader   = DataLoader(val_ds, batch_size=BATCH, shuffle=False)

x0, _ = train_ds[0]
D = x0.shape[1]

model = TCN(D, NUM_CLASSES).to(DEVICE)

# ======================
# Class-weighted loss
# ======================
counts = Counter(train_ds.labels.tolist())
total = sum(counts.values())
weights = []
for c in range(NUM_CLASSES):
    w = total / max(1, counts.get(c, 1))
    weights.append(w)

weights = torch.tensor(weights, dtype=torch.float32, device=DEVICE)
weights = weights / weights.sum() * NUM_CLASSES

print("Class weights:", weights.detach().cpu().numpy())

criterion = nn.CrossEntropyLoss(weight=weights)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

# ======================
# Training loop
# ======================
best_val = 0.0

for epoch in range(1, EPOCHS + 1):
    model.train()
    correct = 0
    total_n = 0
    total_loss = 0.0

    for x, y in train_loader:
        x = x.to(DEVICE)
        y = y.to(DEVICE)

        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * x.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == y).sum().item()
        total_n += y.size(0)

    train_acc = correct / total_n

    model.eval()
    vcorrect = 0
    vtotal = 0
    with torch.no_grad():
        for x, y in val_loader:
            x = x.to(DEVICE)
            y = y.to(DEVICE)
            logits = model(x)
            preds = logits.argmax(dim=1)
            vcorrect += (preds == y).sum().item()
            vtotal += y.size(0)

    val_acc = vcorrect / max(1, vtotal)

    print(f"Epoch {epoch:02d} | Train acc {train_acc:.3f} | Val acc {val_acc:.3f}")

    if val_acc > best_val:
        best_val = val_acc
        torch.save(model.state_dict(), "action_model.pt")
        print("  💾 Saved best model")

print("✅ Done. Best val acc:", best_val)
