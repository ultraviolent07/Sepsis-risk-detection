"""
train_lstm.py — Sepsis Early Warning System
Bidirectional LSTM with attention for temporal sepsis prediction
"""

import os
import pickle
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
import matplotlib.pyplot as plt

# ── Config ────────────────────────────────────────────────────────────────────

DATA_DIR  = "data/processed"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 256
EPOCHS     = 40
LR         = 1e-3
PATIENCE   = 7       # early stopping

# Model hyperparams
INPUT_SIZE  = 11
HIDDEN_SIZE = 128
NUM_LAYERS  = 2
DROPOUT     = 0.3

print(f"Device: {DEVICE}")

# ── Dataset ───────────────────────────────────────────────────────────────────

class SepsisDataset(Dataset):
    def __init__(self, path):
        data = torch.load(path, weights_only=True)
        self.X = data["X"]   # [N, 48, 11]
        self.y = data["y"]   # [N]

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

train_ds = SepsisDataset(f"{DATA_DIR}/lstm_train.pt")
val_ds   = SepsisDataset(f"{DATA_DIR}/lstm_val.pt")
test_ds  = SepsisDataset(f"{DATA_DIR}/lstm_test.pt")

print(f"Train: {len(train_ds):,} | Val: {len(val_ds):,} | Test: {len(test_ds):,}")
print(f"Pos rate: {train_ds.y.mean():.2%}")

# Weighted sampler to handle imbalance during training
labels      = train_ds.y.numpy()
class_counts = np.bincount(labels.astype(int))
weights     = 1.0 / class_counts[labels.astype(int)]
sampler     = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False)
test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False)

# ── Model ─────────────────────────────────────────────────────────────────────

class AttentionLayer(nn.Module):
    """Soft attention over LSTM time steps — learns which hours matter most"""
    def __init__(self, hidden_size):
        super().__init__()
        self.attn = nn.Linear(hidden_size * 2, 1)  # *2 for bidirectional

    def forward(self, lstm_out):
        # lstm_out: [batch, seq_len, hidden*2]
        scores  = self.attn(lstm_out).squeeze(-1)       # [batch, seq_len]
        weights = torch.softmax(scores, dim=1)           # [batch, seq_len]
        context = (lstm_out * weights.unsqueeze(-1)).sum(dim=1)  # [batch, hidden*2]
        return context, weights

class SepsisLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, dropout):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size  = input_size,
            hidden_size = hidden_size,
            num_layers  = num_layers,
            dropout     = dropout if num_layers > 1 else 0,
            batch_first = True,
            bidirectional = True,
        )
        self.attention = AttentionLayer(hidden_size)
        self.dropout   = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        lstm_out, _ = self.lstm(x)          # [batch, seq, hidden*2]
        context, attn_weights = self.attention(lstm_out)
        context = self.dropout(context)
        logits  = self.classifier(context).squeeze(-1)
        return logits, attn_weights

model = SepsisLSTM(INPUT_SIZE, HIDDEN_SIZE, NUM_LAYERS, DROPOUT).to(DEVICE)
total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"\nModel parameters: {total_params:,}")

# ── Loss + optimizer ──────────────────────────────────────────────────────────

# Pos weight for BCE loss — additional imbalance handling on top of sampler
pos_weight = torch.tensor([class_counts[0] / class_counts[1] * 0.5]).to(DEVICE)
criterion  = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer  = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
scheduler  = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="max", patience=3, factor=0.5)

# ── Training loop ─────────────────────────────────────────────────────────────

def run_epoch(loader, train=True):
    model.train() if train else model.eval()
    total_loss, all_probs, all_labels = 0, [], []
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for X, y in loader:
            X, y = X.to(DEVICE), y.to(DEVICE)
            logits, _ = model(X)
            loss = criterion(logits, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total_loss  += loss.item() * len(y)
            all_probs.extend(torch.sigmoid(logits).cpu().detach().numpy())
            all_labels.extend(y.cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    auroc    = roc_auc_score(all_labels, all_probs)
    return avg_loss, auroc

print("\nTraining...")
print(f"{'Epoch':<7} {'Train Loss':<13} {'Train AUC':<12} {'Val Loss':<11} {'Val AUC':<10}")
print("-" * 55)

best_val_auc  = 0
patience_ctr  = 0
train_aucs, val_aucs = [], []

for epoch in range(1, EPOCHS + 1):
    tr_loss, tr_auc = run_epoch(train_loader, train=True)
    vl_loss, vl_auc = run_epoch(val_loader,   train=False)

    train_aucs.append(tr_auc)
    val_aucs.append(vl_auc)
    scheduler.step(vl_auc)

    print(f"{epoch:<7} {tr_loss:<13.4f} {tr_auc:<12.4f} {vl_loss:<11.4f} {vl_auc:<10.4f}")

    if vl_auc > best_val_auc:
        best_val_auc = vl_auc
        torch.save(model.state_dict(), f"{MODEL_DIR}/lstm_best.pt")
        patience_ctr = 0
    else:
        patience_ctr += 1
        if patience_ctr >= PATIENCE:
            print(f"\nEarly stopping at epoch {epoch}")
            break

# ── Test evaluation ───────────────────────────────────────────────────────────

print(f"\nBest val AUROC: {best_val_auc:.4f}")
print("\nEvaluating on test set...")

model.load_state_dict(torch.load(f"{MODEL_DIR}/lstm_best.pt", weights_only=True))
model.eval()

all_probs, all_labels = [], []
with torch.no_grad():
    for X, y in test_loader:
        X = X.to(DEVICE)
        logits, _ = model(X)
        all_probs.extend(torch.sigmoid(logits).cpu().numpy())
        all_labels.extend(y.numpy())

all_probs  = np.array(all_probs)
all_labels = np.array(all_labels)

auroc = roc_auc_score(all_labels, all_probs)
auprc = average_precision_score(all_labels, all_probs)
print(f"\n── Test Set Evaluation ─────────────────────────────────────")
print(f"  AUROC:  {auroc:.4f}")
print(f"  AUPRC:  {auprc:.4f}")

fpr, tpr, thresholds = roc_curve(all_labels, all_probs)
idx       = np.argmin(np.abs(tpr - 0.90))
thresh_90 = thresholds[idx]
spec_90   = 1 - fpr[idx]
print(f"  At 90% sensitivity → threshold={thresh_90:.3f}, specificity={spec_90:.3f}")

# ── Training curve ────────────────────────────────────────────────────────────

plt.figure(figsize=(8, 4))
plt.plot(train_aucs, label="Train AUROC")
plt.plot(val_aucs,   label="Val AUROC")
plt.xlabel("Epoch")
plt.ylabel("AUROC")
plt.title("LSTM Training Curve")
plt.legend()
plt.tight_layout()
plt.savefig(f"{MODEL_DIR}/lstm_training_curve.png", dpi=150)
plt.close()
print(f"\n  Saved training curve → {MODEL_DIR}/lstm_training_curve.png")

# ── Save artifacts ────────────────────────────────────────────────────────────

lstm_artifacts = {
    "input_size":   INPUT_SIZE,
    "hidden_size":  HIDDEN_SIZE,
    "num_layers":   NUM_LAYERS,
    "dropout":      DROPOUT,
    "threshold_90": float(thresh_90),
    "auroc":        auroc,
    "auprc":        auprc,
}
with open(f"{MODEL_DIR}/lstm_artifacts.pkl", "wb") as f:
    pickle.dump(lstm_artifacts, f)

print(f"\n✅ Done.")
print(f"   models/lstm_best.pt          — best model weights")
print(f"   models/lstm_artifacts.pkl    — hyperparams + threshold")
print(f"   models/lstm_training_curve.png")
