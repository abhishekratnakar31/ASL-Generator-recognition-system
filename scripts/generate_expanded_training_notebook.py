"""Generator script for Notebook 06b: WLASL-100 Unified Transformer Training on Expanded Data.

Trains the Pose Transformer with Cosine Head + Kinematic Data Augmentation
on the expanded 100-sign dataset (~1,600+ train clips vs 782 previously).
Evaluates strictly on the locked test set (20 unseen signers, zero leakage).
"""

import json
from pathlib import Path


def create_code_cell(source_code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source_code.strip().split("\n")]
    }


def create_markdown_cell(source_md: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source_md.strip().split("\n")]
    }


def build_notebook():
    cells = []

    # Cell 0: Header
    cells.append(create_markdown_cell("""
# Notebook 06b: Unified 100-Sign Transformer Training on Expanded Kinematic Data

**Objective:** Train a high-accuracy, whole-dataset ASL recognition model across all **100 ASL classes** using the expanded dataset (~2x training clips) and Strategy 2 Motion Boundary Trimming.

### Training Strategy:
1. **Whole-Dataset Scope:** 100 classes ($0 \\dots 99$) unified without category gatekeeping or cohort restrictions.
2. **Expanded Real Data:** ~1,600+ training clips (~16-20 clips/sign vs ~8 clips previously) with zero data leakage.
3. **Kinematic Data Augmentation:** Temporal time-warping ($0.85\\times - 1.15\\times$), spatial scaling, rotation jitter, and finger occlusion masking.
4. **Hyperspherical Cosine Classifier:** Normalized class prototypes with learned temperature scaling preventing majority-class collapse.
5. **Locked Zero-Leakage Benchmark:** Evaluated strictly on the 20 unseen test signers (including the locked 230 benchmark clips).
"""))

    # Cell 1: Environment & Drive Mount
    cells.append(create_code_cell("""
import importlib
import subprocess
import sys

REQUIRED = {
    "torch": "torch",
    "numpy": "numpy",
    "pandas": "pandas",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "sklearn": "scikit-learn",
    "tqdm": "tqdm",
}

missing = []
for mod_name, pip_name in REQUIRED.items():
    try:
        importlib.import_module(mod_name)
    except ImportError:
        missing.append(pip_name)

if missing:
    print("Installing missing packages:", missing)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])

import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import classification_report, f1_score, top_k_accuracy_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

# Seed for absolute reproducibility
def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

seed_everything(42)

# Colab Drive Mount
try:
    from google.colab import drive
    drive.mount("/content/drive")
    IN_COLAB = True
    print("✓ Google Drive mounted at /content/drive")
except Exception:
    IN_COLAB = False
    print("Running in local / non-Colab environment")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("PyTorch Device:", DEVICE)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
"""))

    # Cell 2: Load Expanded Kinematic Features
    cells.append(create_markdown_cell("""
## 2. Load Expanded Kinematic Features & Mappings
"""))

    cells.append(create_code_cell("""
if IN_COLAB:
    BASE_DIR = Path("/content/drive/MyDrive/ASL-Recognition")
else:
    BASE_DIR = Path("./drive/MyDrive/ASL-Recognition")

EXPANDED_ROOT = BASE_DIR / "wlasl100_expanded"
EXPANDED_FEATS = EXPANDED_ROOT / "features"
EXPANDED_META = EXPANDED_ROOT / "metadata"
MODEL_OUT_DIR = BASE_DIR / "models" / "expanded_production"
MODEL_OUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load Mappings
with open(EXPANDED_META / "class_to_id.json") as f:
    class_to_id = json.load(f)
with open(EXPANDED_META / "id_to_class.json") as f:
    id_to_class = {int(k): str(v) for k, v in json.load(f).items()}

NUM_CLASSES = len(class_to_id)
print(f"Loaded {NUM_CLASSES} classes (0: '{id_to_class[0]}' ... {NUM_CLASSES-1}: '{id_to_class[NUM_CLASSES-1]}')")

# 2. Load Feature Tensors
P_train = np.load(EXPANDED_FEATS / "P_train_expanded.npy")
Y_train = np.load(EXPANDED_FEATS / "Y_train_expanded.npy")

P_val = np.load(EXPANDED_FEATS / "P_val_expanded.npy")
Y_val = np.load(EXPANDED_FEATS / "Y_val_expanded.npy")

P_test = np.load(EXPANDED_FEATS / "P_test_expanded.npy")
Y_test = np.load(EXPANDED_FEATS / "Y_test_expanded.npy")

print("=== LOADED EXPANDED KINEMATIC TENSORS ===")
print(f"Train: {P_train.shape} (Labels: {Y_train.shape})")
print(f"Val:   {P_val.shape} (Labels: {Y_val.shape})")
print(f"Test:  {P_test.shape} (Labels: {Y_test.shape})")

# Check if 230 Benchmark set exists
bm_path_P = EXPANDED_FEATS / "P_test_benchmark_230.npy"
bm_path_Y = EXPANDED_FEATS / "Y_test_benchmark_230.npy"
HAS_BENCHMARK_230 = bm_path_P.is_file() and bm_path_Y.is_file()
if HAS_BENCHMARK_230:
    P_bm = np.load(bm_path_P)
    Y_bm = np.load(bm_path_Y)
    print(f"✓ Locked 230 Benchmark Test Set: {P_bm.shape}")
"""))

    # Cell 3: Kinematic Data Augmentation Pipeline
    cells.append(create_markdown_cell(r"""
## 3. Kinematic Data Augmentation Pipeline

Sign language trajectories benefit significantly from geometric and temporal transforms:
1. **Temporal Time-Warping:** Simulates variations in signing speed ($0.85\times$ to $1.15\times$).
2. **Spatial Scaling & Translation:** Simulates camera distance and frame repositioning ($\pm 8\%$).
3. **Planar Rotation:** Simulates camera tilt ($\pm 8^\circ$).
4. **Gaussian Joint Jitter:** Simulates keypoint detector noise ($\sigma = 0.015$).
5. **Finger Occlusion Masking:** Randomly zeroes out 1-2 finger landmark features to teach robustness to hand-over-hand occlusion.
"""))

    cells.append(create_code_cell("""
def augment_kinematics(seq: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    \"\"\"Apply kinematic augmentations to a (64, 349) sequence.\"\"\"
    T, D = seq.shape
    out = seq.copy()
    
    # Structure of 349-D:
    # 0..105:   norm_xy (53 joints x 2)
    # 106..189: hand_rel (42 joints x 2)
    # 190..295: vel (53 joints x 2)
    # 296..348: conf (53 joints)

    # 1. Temporal Time-Warping
    if rng.random() < 0.65:
        speed_factor = rng.uniform(0.85, 1.15)
        new_len = max(16, int(round(T * speed_factor)))
        orig_t = np.linspace(0.0, 1.0, T)
        warp_t = np.linspace(0.0, 1.0, new_len)
        warped = np.zeros((new_len, D), dtype=np.float32)
        for d in range(D):
            warped[:, d] = np.interp(warp_t, orig_t, out[:, d])
        # Resample back to fixed T
        resample_t = np.linspace(0.0, 1.0, T)
        for d in range(D):
            out[:, d] = np.interp(resample_t, warp_t, warped[:, d])

    # 2. Spatial Scaling & Rotation on (x, y) coordinates
    if rng.random() < 0.70:
        scale = rng.uniform(0.92, 1.08)
        theta = np.radians(rng.uniform(-8.0, 8.0))
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        rot_mat = np.array([[cos_t, -sin_t], [sin_t, cos_t]], dtype=np.float32)
        
        # Apply to norm_xy (first 106 features -> 53 pairs)
        xy_pairs = out[:, :106].reshape(T, 53, 2)
        xy_aug = (xy_pairs * scale) @ rot_mat
        out[:, :106] = xy_aug.reshape(T, 106)

    # 3. Gaussian Joint Jitter
    if rng.random() < 0.50:
        noise = rng.normal(0.0, 0.015, size=(T, 106)).astype(np.float32)
        out[:, :106] += noise

    # 4. Finger Occlusion Masking (dropout on hand_rel)
    if rng.random() < 0.35:
        # 42 hand joints in hand_rel (indices 106 to 189)
        mask_joints = rng.choice(42, size=rng.integers(1, 4), replace=False)
        for j in mask_joints:
            out[:, 106 + j*2 : 106 + (j+1)*2] = 0.0

    # Recompute velocities from augmented norm_xy
    norm_xy = out[:, :106].reshape(T, 53, 2)
    vel = np.zeros_like(norm_xy)
    vel[1:] = np.clip(norm_xy[1:] - norm_xy[:-1], -3.0, 3.0)
    out[:, 190:296] = vel.reshape(T, 106)
    
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)


class ASLKinematicDataset(Dataset):
    def __init__(self, features: np.ndarray, labels: np.ndarray, is_train: bool = False, seed: int = 42):
        self.features = features
        self.labels = labels
        self.is_train = is_train
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        feat = self.features[idx]
        if self.is_train:
            feat = augment_kinematics(feat, self.rng)
        return torch.tensor(feat, dtype=torch.float32), torch.tensor(self.labels[idx], dtype=torch.long)
"""))

    # Cell 4: Model Architecture (Transformer with Cosine Head)
    cells.append(create_markdown_cell("""
## 4. Model Architecture: High-Capacity Pose Transformer + Hyperspherical Cosine Head

### Architecture:
- **Input Projection:** LayerNorm(349) $\\to$ Linear(349, 192) $\\to$ GELU $\\to$ Dropout(0.25)
- **Positional Encoding:** Learnable temporal positional embedding ($64 \\times 192$)
- **Transformer Encoder:** 3 Layers, 4 Heads, $d_{model}=192$, $d_{ff}=512$, GELU, Pre-LN (`norm_first=True`)
- **Temporal Attention Pooling:** Learns dynamic frame attention weights to collapse $(B, 64, 192) \\to (B, 192)$
- **Hyperspherical Cosine Classifier:**
  $$z_c = s \\cdot \\frac{\\mathbf{h}^\\top \\mathbf{w}_c}{\\|\\mathbf{h}\\|_2 \\|\\mathbf{w}_c\\|_2}$$
  Scale parameter $s = \\exp(\\tau)$ enforces clean angular class boundaries on unit hypersphere.
"""))

    cells.append(create_code_cell("""
class CosineClassifier(nn.Module):
    def __init__(self, in_features: int, num_classes: int, init_scale: float = 16.0):
        super().__init__()
        self.in_features = in_features
        self.num_classes = num_classes
        self.weight = nn.Parameter(torch.empty(num_classes, in_features))
        nn.init.xavier_uniform_(self.weight)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(max(init_scale, 1.0)), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = F.normalize(x, p=2, dim=-1)
        w_norm = F.normalize(self.weight, p=2, dim=-1)
        scale = self.logit_scale.exp().clamp(min=1.0, max=50.0)
        return scale * F.linear(x_norm, w_norm)


class TemporalAttentionPool(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.Tanh(),
            nn.Linear(dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = F.softmax(self.attn(x), dim=1) # (B, T, 1)
        return torch.sum(x * weights, dim=1)     # (B, dim)


class ASLPoseTransformer(nn.Module):
    def __init__(
        self,
        input_dim: int = 349,
        embed_dim: int = 192,
        num_classes: int = 100,
        num_layers: int = 3,
        num_heads: int = 4,
        dim_feedforward: int = 512,
        dropout: float = 0.30,
        max_seq_len: int = 64,
    ):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.pos_embed = nn.Parameter(torch.randn(1, max_seq_len, embed_dim) * 0.02)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(embed_dim)
        self.pool = TemporalAttentionPool(embed_dim)
        self.classifier = CosineClassifier(embed_dim, num_classes)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        b, t, d = x.shape
        h = self.input_proj(x) + self.pos_embed[:, :t, :]
        encoded = self.norm(self.encoder(h))
        pooled = self.pool(encoded)
        logits = self.classifier(pooled)
        return {"logits": logits, "representation": pooled}
"""))

    # Cell 5: Training Setup & Cosine Annealing Loop
    cells.append(create_markdown_cell("""
## 5. Training Setup: Label Smoothing + Cosine Annealing (80 Epochs)
"""))

    cells.append(create_code_cell("""
BATCH_SIZE = 32
EPOCHS = 80
LR = 1e-3
WEIGHT_DECAY = 1e-4

train_dataset = ASLKinematicDataset(P_train, Y_train, is_train=True)
val_dataset = ASLKinematicDataset(P_val, Y_val, is_train=False)
test_dataset = ASLKinematicDataset(P_test, Y_test, is_train=False)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

model = ASLPoseTransformer(
    input_dim=349,
    embed_dim=192,
    num_classes=NUM_CLASSES,
    num_layers=3,
    num_heads=4,
    dim_feedforward=512,
    dropout=0.30
).to(DEVICE)

print(f"Total Trainable Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

# Warmup + Cosine Decay
warmup_epochs = 5
def lr_lambda(epoch):
    if epoch < warmup_epochs:
        return float(epoch + 1) / float(warmup_epochs)
    progress = float(epoch - warmup_epochs) / float(max(1, EPOCHS - warmup_epochs))
    return 0.5 * (1.0 + math.cos(math.pi * progress))

scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
"""))

    # Cell 6: Training Loop Execution
    cells.append(create_markdown_cell("""
## 6. Execute Master Training Pipeline
"""))

    cells.append(create_code_cell("""
best_val_top1 = 0.0
best_epoch = 0
history = []
start_time = time.time()

print("=" * 80)
print(f"STARTING 100-SIGN UNIFIED TRAINING ON EXPANDED DATA ({len(P_train)} CLIPS)")
print("=" * 80)

for epoch in range(1, EPOCHS + 1):
    # --- Train ---
    model.train()
    train_loss = 0.0
    correct = 0
    total = 0
    
    for x_b, y_b in train_loader:
        x_b, y_b = x_b.to(DEVICE), y_b.to(DEVICE)
        optimizer.zero_grad()
        out = model(x_b)
        loss = criterion(out["logits"], y_b)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        train_loss += loss.item() * len(y_b)
        preds = out["logits"].argmax(dim=-1)
        correct += (preds == y_b).sum().item()
        total += len(y_b)
        
    scheduler.step()
    train_loss /= total
    train_acc = (correct / total) * 100.0
    
    # --- Validation ---
    model.eval()
    val_loss = 0.0
    val_preds = []
    val_targets = []
    val_probs = []
    
    with torch.no_grad():
        for x_b, y_b in val_loader:
            x_b, y_b = x_b.to(DEVICE), y_b.to(DEVICE)
            out = model(x_b)
            loss = criterion(out["logits"], y_b)
            val_loss += loss.item() * len(y_b)
            
            probs = F.softmax(out["logits"], dim=-1).cpu().numpy()
            val_probs.append(probs)
            val_preds.extend(out["logits"].argmax(dim=-1).cpu().numpy())
            val_targets.extend(y_b.cpu().numpy())
            
    val_loss /= len(val_targets)
    val_probs = np.concatenate(val_probs, axis=0)
    val_targets = np.array(val_targets)
    
    val_top1 = (np.array(val_preds) == val_targets).mean() * 100.0
    val_top5 = top_k_accuracy_score(val_targets, val_probs, k=5, labels=np.arange(NUM_CLASSES)) * 100.0
    
    is_best = val_top1 > best_val_top1
    if is_best:
        best_val_top1 = val_top1
        best_epoch = epoch
        # Save best model checkpoint
        ckpt = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "config": {
                "pose_dim": 349,
                "hidden_dim": 192,
                "embed_dim": 192,
                "dropout": 0.30,
                "backbone": "transformer",
                "mode": "pose_only",
                "use_cosine_classifier": True,
                "num_classes": NUM_CLASSES,
            },
            "class_to_id": class_to_id,
            "id_to_class": id_to_class,
            "val_metrics": {"top1": val_top1, "top5": val_top5, "loss": val_loss},
        }
        torch.save(ckpt, MODEL_OUT_DIR / "best_model.pt")
        
    history.append({
        "epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
        "val_loss": val_loss, "val_top1": val_top1, "val_top5": val_top5,
        "lr": scheduler.get_last_lr()[0]
    })
    
    if epoch % 5 == 0 or is_best:
        mark = " ★ BEST" if is_best else ""
        print(f"Epoch [{epoch:02d}/{EPOCHS}] | Train Loss: {train_loss:.4f} Acc: {train_acc:.1f}% | Val Top-1: {val_top1:.1f}% Top-5: {val_top5:.1f}%{mark}")

total_duration = time.time() - start_time
print("=" * 80)
print(f"Master Training Complete in {total_duration/60:.1f} min! Peak Val Top-1: {best_val_top1:.2f}% (Epoch {best_epoch})")
print("=" * 80)
"""))

    # Cell 7: Locked Benchmark Test Evaluation
    cells.append(create_markdown_cell("""
## 7. Strict Locked Benchmark Evaluation (20 Unseen Test Signers, 0 Leakage)

Evaluates the saved `best_model.pt` strictly against the locked test split.
"""))

    cells.append(create_code_cell("""
# Load Best Checkpoint
best_ckpt = torch.load(MODEL_OUT_DIR / "best_model.pt", map_location=DEVICE, weights_only=False)
model.load_state_dict(best_ckpt["model_state_dict"])
model.eval()

def evaluate_test_set(test_P, test_Y, desc="Test Set"):
    test_dset = ASLKinematicDataset(test_P, test_Y, is_train=False)
    test_ld = DataLoader(test_dset, batch_size=BATCH_SIZE, shuffle=False)
    
    test_probs = []
    test_preds = []
    test_targets = []
    
    with torch.no_grad():
        for x_b, y_b in test_ld:
            x_b = x_b.to(DEVICE)
            out = model(x_b)
            probs = F.softmax(out["logits"], dim=-1).cpu().numpy()
            test_probs.append(probs)
            test_preds.extend(out["logits"].argmax(dim=-1).cpu().numpy())
            test_targets.extend(y_b.numpy())
            
    test_probs = np.concatenate(test_probs, axis=0)
    test_targets = np.array(test_targets)
    test_preds = np.array(test_preds)
    
    top1 = (test_preds == test_targets).mean() * 100.0
    top3 = top_k_accuracy_score(test_targets, test_probs, k=3, labels=np.arange(NUM_CLASSES)) * 100.0
    top5 = top_k_accuracy_score(test_targets, test_probs, k=5, labels=np.arange(NUM_CLASSES)) * 100.0
    top10 = top_k_accuracy_score(test_targets, test_probs, k=10, labels=np.arange(NUM_CLASSES)) * 100.0
    macro_f1 = f1_score(test_targets, test_preds, average="macro")
    
    return {
        "desc": desc, "top1": top1, "top3": top3, "top5": top5, "top10": top10,
        "macro_f1": macro_f1, "probs": test_probs, "preds": test_preds, "targets": test_targets
    }

results_all_test = evaluate_test_set(P_test, Y_test, desc="Full Locked Test Split")
print(f"=== FULL LOCKED TEST EVALUATION RESULTS ===")
print(f"Top-1 Accuracy:  {results_all_test['top1']:.2f}%")
print(f"Top-3 Accuracy:  {results_all_test['top3']:.2f}%")
print(f"Top-5 Accuracy:  {results_all_test['top5']:.2f}%")
print(f"Top-10 Accuracy: {results_all_test['top10']:.2f}%")
print(f"Macro F1 Score:  {results_all_test['macro_f1']:.4f}")

# Direct Benchmark comparison on locked 230 clips if available
if HAS_BENCHMARK_230:
    results_bm = evaluate_test_set(P_bm, Y_bm, desc="Locked 230 Benchmark Clips")
    print(f"\\n=== LOCKED 230 BENCHMARK DIRECT COMPARISON ===")
    print(f"Top-1 Accuracy:  {results_bm['top1']:.2f}%")
    print(f"Top-5 Accuracy:  {results_bm['top5']:.2f}%")
    print(f"Top-10 Accuracy: {results_bm['top10']:.2f}%")
    bm_eval = results_bm
else:
    bm_eval = results_all_test
"""))

    # Cell 8: Comparison Scoreboard & Confusion Matrix
    cells.append(create_markdown_cell("""
## 8. Comparative Scoreboard: Baseline vs. New Expanded Dataset Model
"""))

    cells.append(create_code_cell("""
# Baseline numbers from executive summary
baseline_top1 = 41.74
baseline_top5 = 76.52
baseline_top10 = 83.91
baseline_f1 = 0.3907

new_top1 = bm_eval["top1"]
new_top5 = bm_eval["top5"]
new_top10 = bm_eval["top10"]
new_f1 = bm_eval["macro_f1"]

comparison_df = pd.DataFrame([
    {
        "Metric": "Top-1 Accuracy",
        "Baseline Winning Ensemble (Old Data)": f"{baseline_top1:.2f}%",
        "Expanded Dataset + Motion Trimmer": f"{new_top1:.2f}%",
        "Net Improvement": f"{new_top1 - baseline_top1:+.2f}%"
    },
    {
        "Metric": "Top-5 Accuracy",
        "Baseline Winning Ensemble (Old Data)": f"{baseline_top5:.2f}%",
        "Expanded Dataset + Motion Trimmer": f"{new_top5:.2f}%",
        "Net Improvement": f"{new_top5 - baseline_top5:+.2f}%"
    },
    {
        "Metric": "Top-10 Accuracy",
        "Baseline Winning Ensemble (Old Data)": f"{baseline_top10:.2f}%",
        "Expanded Dataset + Motion Trimmer": f"{new_top10:.2f}%",
        "Net Improvement": f"{new_top10 - baseline_top10:+.2f}%"
    },
    {
        "Metric": "Macro F1 Score",
        "Baseline Winning Ensemble (Old Data)": f"{baseline_f1:.4f}",
        "Expanded Dataset + Motion Trimmer": f"{new_f1:.4f}",
        "Net Improvement": f"{new_f1 - baseline_f1:+.4f}"
    },
])

display(comparison_df)

# Check specifically on ACCIDENT (#0)
accident_id = class_to_id.get("accident", 0)
mask_acc = (bm_eval["targets"] == accident_id)
if np.any(mask_acc):
    acc_acc = (bm_eval["preds"][mask_acc] == accident_id).mean() * 100.0
    print(f"✓ Accuracy on 'ACCIDENT' clips: {acc_acc:.1f}% ({mask_acc.sum()} test clips)")
"""))

    # Cell 9: Production Bundle Export
    cells.append(create_markdown_cell("""
## 9. Export Production Metadata Bundle

Exports:
- `best_model.pt` (Weights ready for production)
- `production_metadata.json` (Bijective class mappings and benchmark scores)
- `test_metrics.json` (Full telemetry)
"""))

    cells.append(create_code_cell("""
production_metadata = {
    "winning_model_id": "expanded_pose_transformer_cosine",
    "num_classes": NUM_CLASSES,
    "class_to_id": class_to_id,
    "id_to_class": {str(k): v for k, v in id_to_class.items()},
    "test_metrics": {
        "top1": float(bm_eval["top1"]),
        "top3": float(bm_eval["top3"]),
        "top5": float(bm_eval["top5"]),
        "top10": float(bm_eval["top10"]),
        "macro_f1": float(bm_eval["macro_f1"]),
    },
    "trained_dataset": "wlasl100_expanded",
    "motion_trimming": "Strategy 2 Velocity Energy Profiling",
    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
}

with open(MODEL_OUT_DIR / "production_metadata.json", "w", encoding="utf-8") as f:
    json.dump(production_metadata, f, indent=2)

with open(MODEL_OUT_DIR / "test_metrics.json", "w", encoding="utf-8") as f:
    json.dump(production_metadata["test_metrics"], f, indent=2)

print("=" * 80)
print("PRODUCTION BUNDLE EXPORTED SUCCESSFULLY!")
print(f"Location: {MODEL_OUT_DIR}")
print("Files to download to local repo:")
print(f"  1. {MODEL_OUT_DIR / 'best_model.pt'} -> models/final/production_model/pose_transformer_cosine.pt")
print(f"  2. {MODEL_OUT_DIR / 'production_metadata.json'} -> models/final/production_model/production_metadata.json")
print("=" * 80)
"""))

    nb = {
        "cells": cells,
        "metadata": {
            "colab": {
                "name": "06b_wlasl100_expanded_transformer_training.ipynb",
                "provenance": []
            },
            "kernelspec": {
                "display_name": "Python 3",
                "name": "python3"
            },
            "language_info": {
                "name": "python",
                "version": "3.10"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 0
    }

    out_file = Path("notebooks/06b_wlasl100_expanded_transformer_training.ipynb")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)

    print(f"✓ Generated notebook: {out_file} ({len(cells)} cells)")


if __name__ == "__main__":
    build_notebook()
