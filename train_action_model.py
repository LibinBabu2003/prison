import os
import glob
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

# ======================
# CONFIG
# ======================
SKELETON_DIR = "skeletons"
T = 30
STRIDE = 5
BATCH = 64
EPOCHS = 20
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
            N, D = data.shape

            for i in range(0, N - T + 1, stride):
                window = data[i:i+T]
                self.samples.append(window.astype(np.float32))
                self.labels.append(y)

        self.samples = np.array(self.samples)
        self.labels = np.array(self.labels)

    def __len__(self):
        return len(self.labels)

    def _augment(self, x):
        # x: (T, D)
        # small noise
        if random.random() < 0.5:
            x = x + np.random.normal(0, 0.01, size=x.shape).astype(np.float32)
        # time stretch/compress (simple)
        if random.random() < 0.3:
            idx = np.linspace(0, len(x)-1, num=len(x)).astype(int)
            x = x[idx]
        return x

    def __getitem__(self, idx):
        x = self.samples[idx]
        y = self.labels[idx]
        if self.augment:
            x = self._augment(x)
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.long)

# ======================
# Model (TCN-only, simple & effective)
# ======================
class TCN(nn.Module):
    def __init__(self, D, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(D, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Conv1d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),  # (B, 256, 1)
            nn.Flatten(),             # (B, 256)
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        # x: (B, T, D) -> (B, D, T)
        x = x.permute(0, 2, 1)
        x = self.net(x)
        x = self.head(x)
        return x

# ======================
# Load files & split by video
# ======================
all_files = glob.glob(os.path.join(SKELETON_DIR, "*.npy"))
assert len(all_files) > 0, "No skeleton files found!"

train_files, val_files = train_test_split(all_files, test_size=0.25, random_state=42, shuffle=True)

train_ds = SkeletonWindowDataset(train_files, T=T, stride=STRIDE, augment=True)
val_ds   = SkeletonWindowDataset(val_files,   T=T, stride=STRIDE, augment=False)

print("Train samples:", len(train_ds))
print("Val samples:", len(val_ds))

train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True, num_workers=0)
val_loader   = DataLoader(val_ds, batch_size=BATCH, shuffle=False, num_workers=0)

# Infer D from one sample
x0, _ = train_ds[0]
D = x0.shape[1]

model = TCN(D, NUM_CLASSES).to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

# ======================
# Training loop
# ======================
best_val = 0.0

for epoch in range(1, EPOCHS+1):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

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
        total += y.size(0)

    train_loss = total_loss / total
    train_acc = correct / total

    # Validation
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

    print(f"Epoch {epoch:02d} | Train loss {train_loss:.4f} acc {train_acc:.3f} | Val acc {val_acc:.3f}")

    if val_acc > best_val:
        best_val = val_acc
        torch.save(model.state_dict(), "action_model.pt")
        print("  💾 Saved best model")

print("✅ Training done. Best val acc:", best_val)
print("Model saved as action_model.pt")
