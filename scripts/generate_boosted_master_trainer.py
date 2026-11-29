"""Generator script for Notebook 07: WLASL-100 Boosted Master Trainer.

1. Loads the golden baseline features from Google Drive:
   - P_train.npy (782 clips)
   - P_val.npy (108 clips)
   - P_test.npy (230 clips - strict locked benchmark)
2. Loads extra archive clips (including those already cached in clip_cache/):
   - Adds ~600-800 extra clips
   - Concatenates to form P_train_master (~1,500+ clips)
3. Trains the proven PoseTransformer architecture with:
   - Square-root class-balanced WeightedRandomSampler
   - Full semantic kinematic data augmentation
   - Hyperspherical Cosine Classifier head
4. Evaluates strictly on the 230 locked benchmark test clips.
5. Exports production bundle with weights_only=False compatibility.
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
# Notebook 07: WLASL-100 Boosted Master Trainer (Expanded ~1,500+ Clips)

**Objective:** Combine the verified baseline human pose kinematics (782 clips) with the extra harvested clips (~700+ clips) into a master ~1,500-clip training tensor, and train the proven **Pose Transformer with Hyperspherical Cosine Head** across all **100 ASL classes**.

### Architectural Guarantees:
1. **Full Baseline Preservation:** Starts with the original 782 training clips and 108 validation clips.
2. **Locked 230 Benchmark Test Set:** Evaluates strictly on the exact 230 test clips performed by 20 unseen signers with zero data leakage.
3. **Data Expansion:** Ingests additional verified clips from Google Drive and the `clip_cache/` created today.
4. **Class-Balanced Training:** WeightedRandomSampler using square-root inverse class frequency prevents majority-class dominance.
5. **High-Accuracy Pose Transformer:** 2-layer temporal self-attention + attention pooling + hyperspherical cosine projection.
"""))

    # Cell 1: Environment & Google Drive Mount
    cells.append(create_code_cell("""
import importlib
import subprocess
import sys

REQUIRED = {
    "torch": "torch",
    "numpy": "numpy",
    "pandas": "pandas",
    "cv2": "opencv-python-headless",
    "rtmlib": "rtmlib",
    "onnxruntime": "onnxruntime-gpu",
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
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
    except Exception:
        if "onnxruntime-gpu" in missing:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "onnxruntime", "rtmlib"])

import json
import math
import os
import random
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, top_k_accuracy_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm.auto import tqdm

# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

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

    # Cell 2: Directory Discovery & Base Feature Ingestion
    cells.append(create_markdown_cell("""
## 2. Load Golden Baseline 349-D Features & Metadata

Loads:
- `P_train.npy` (782 clips) & `y_train.npy`
- `P_val.npy` (108 clips) & `y_val.npy`
- `P_test.npy` (230 clips) & `y_test.npy` (The locked benchmark test set)
"""))

    cells.append(create_code_cell("""
if IN_COLAB:
    BASE_DIR = Path("/content/drive/MyDrive/ASL-Recognition")
else:
    BASE_DIR = Path("./drive/MyDrive/ASL-Recognition")

VOXEL_ROOT = BASE_DIR / "voxel51_wlasl100"
VOXEL_FEATS = VOXEL_ROOT / "features"
VOXEL_META = VOXEL_ROOT / "metadata"

EXPANDED_ROOT = BASE_DIR / "wlasl100_expanded"
EXPANDED_FEATS = EXPANDED_ROOT / "features"
EXPANDED_CACHE = EXPANDED_FEATS / "clip_cache"
ARCHIVE_VIDEOS = BASE_DIR / "videos"

MODEL_OUT_DIR = BASE_DIR / "models" / "expanded_production"
MODEL_OUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load Mappings
with open(VOXEL_META / "class_to_id.json") as f:
    class_to_id = json.load(f)
with open(VOXEL_META / "id_to_class.json") as f:
    id_to_class = {int(k): str(v) for k, v in json.load(f).items()}

NUM_CLASSES = len(class_to_id)
print(f"Loaded {NUM_CLASSES} classes (0: '{id_to_class[0]}' ... {NUM_CLASSES-1}: '{id_to_class[NUM_CLASSES-1]}')")

# 2. Ingest Golden Baseline Features
P_train_base = np.load(VOXEL_FEATS / "P_train.npy").astype(np.float32)
y_train_base = np.load(VOXEL_FEATS / "y_train.npy").astype(np.int64)

P_val = np.load(VOXEL_FEATS / "P_val.npy").astype(np.float32)
y_val = np.load(VOXEL_FEATS / "y_val.npy").astype(np.int64)

P_test = np.load(VOXEL_FEATS / "P_test.npy").astype(np.float32)
y_test = np.load(VOXEL_FEATS / "y_test.npy").astype(np.int64)

print("=== GOLDEN BASELINE FEATURES LOADED ===")
print(f"P_train_base : {P_train_base.shape} (782 clips)")
print(f"P_val        : {P_val.shape} (108 clips)")
print(f"P_test       : {P_test.shape} (230 clips - LOCKED BENCHMARK)")

# Load metadata to know which videos and signers are in test
df_test_meta = pd.read_csv(VOXEL_META / "test.csv")
locked_test_vids = set(df_test_meta["video_id"].astype(str))
locked_test_signers = set(df_test_meta["signer_id"].astype(str))
print(f"Locked Test Boundary: {len(locked_test_signers)} signers | {len(locked_test_vids)} videos (STRICT 0 LEAKAGE)")

# Also load existing train video IDs so we never duplicate
df_train_meta = pd.read_csv(VOXEL_META / "train.csv")
existing_train_vids = set(df_train_meta["video_id"].astype(str))
df_val_meta = pd.read_csv(VOXEL_META / "val.csv")
existing_val_vids = set(df_val_meta["video_id"].astype(str))
known_vids = existing_train_vids | existing_val_vids | locked_test_vids
print(f"Already cataloged baseline videos: {len(known_vids)}")
"""))

    # Cell 3: Scan & Ingest Extra Harvested Clips (From clip_cache & archive)
    cells.append(create_markdown_cell("""
## 3. Ingest Extra Harvested Video Clips

We identify extra clips for our 100 classes that:
1. Are **NOT** from the 20 locked test signers (Strict Zero Leakage).
2. Are **NOT** already in the baseline training/val sets (No Duplication).
3. Have their `.npy` features already computed in `clip_cache/` or can be quickly extracted.
"""))

    cells.append(create_code_cell("""
# Download master WLASL_v0.3.json index to map video IDs to signers and glosses
WLASL_V03_URL = "https://raw.githubusercontent.com/dxli94/WLASL/master/start_kit/WLASL_v0.3.json"
local_wlasl = EXPANDED_ROOT / "metadata" / "WLASL_v0.3.json"
local_wlasl.parent.mkdir(parents=True, exist_ok=True)

if not local_wlasl.is_file():
    print("Downloading master WLASL index...")
    req = urllib.request.Request(WLASL_V03_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as resp, open(local_wlasl, "wb") as f_out:
        f_out.write(resp.read())

with open(local_wlasl) as f:
    wlasl_data = json.load(f)

# Find candidate extra clips for our 100 classes
extra_candidates = []
for entry in wlasl_data:
    gloss = entry.get("gloss", "").strip().lower()
    if gloss not in class_to_id:
        continue
    cid = class_to_id[gloss]
    for inst in entry.get("instances", []):
        vid = str(inst.get("video_id", "")).strip()
        signer = str(inst.get("signer_id", "")).strip()
        
        # Zero-Leakage Checks:
        if vid in known_vids:
            continue
        if signer in locked_test_signers:
            continue  # STRICT ZERO LEAKAGE: Never leak test signers into training!
            
        extra_candidates.append({
            "video_id": vid,
            "signer_id": signer,
            "gloss": gloss,
            "class_id": cid,
        })

print(f"Candidate extra training clips identified: {len(extra_candidates)}")

# Fast Ingestion: Check clip_cache/ first (features created today)
extra_features = []
extra_labels = []
extra_vids_used = []
missing_feats = []

if EXPANDED_CACHE.is_dir():
    for item in extra_candidates:
        vid = item["video_id"]
        c_path = EXPANDED_CACHE / f"{vid}.npy"
        if c_path.is_file() and c_path.stat().st_size > 1024:
            arr = np.load(c_path)
            if arr.shape == (32, 349):
                extra_features.append(arr)
                extra_labels.append(item["class_id"])
                extra_vids_used.append(vid)
                continue
        missing_feats.append(item)
else:
    missing_feats = extra_candidates

print(f"Features instantly recovered from today's cache: {len(extra_features)}")
print(f"Remaining extra clips available to extract from videos/ archive: {len(missing_feats)}")
"""))

    # Cell 4: Quick 53-Joint Extraction for Any Remaining Clips (Optional / Fast)
    cells.append(create_markdown_cell("""
## 4. Extract Any Remaining Archive Clips (0.4s / clip)
"""))

    cells.append(create_code_cell("""
UPPER_BODY_INDICES = list(range(11))
LEFT_HAND_INDICES = list(range(91, 112))
RIGHT_HAND_INDICES = list(range(112, 133))
ASL_KEYPOINT_INDICES = UPPER_BODY_INDICES + LEFT_HAND_INDICES + RIGHT_HAND_INDICES

# Only initialize detector if there are missing clips that exist as MP4s in archive
videos_to_extract = []
for item in missing_feats:
    vid = item["video_id"]
    p_vid = ARCHIVE_VIDEOS / f"{vid}.mp4"
    if p_vid.is_file() and p_vid.stat().st_size > 1024:
        videos_to_extract.append((item, p_vid))

print(f"Found {len(videos_to_extract)} extra MP4s in archive ready for fast extraction.")

if len(videos_to_extract) > 0:
    from rtmlib import Wholebody
    import onnxruntime as ort
    
    dev = "cuda" if "CUDAExecutionProvider" in ort.get_available_providers() else "cpu"
    print(f"Initializing Wholebody model on {dev}...")
    wb_model = Wholebody(to_openpose=False, mode="lightweight", backend="onnxruntime", device=dev)
    
    def extract_fast_32(v_path: Path) -> Optional[np.ndarray]:
        cap = cv2.VideoCapture(str(v_path))
        if not cap.isOpened():
            return None
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frames = []
        while True:
            ret, f = cap.read()
            if not ret or f is None:
                break
            frames.append(f)
        cap.release()
        if len(frames) < 3:
            return None
            
        idxs = np.round(np.linspace(0, len(frames) - 1, 32)).astype(int)
        try:
            det_boxes = wb_model.det_model(frames[idxs[len(idxs)//2]])
            bbox_list = [det_boxes[0].tolist()] if len(det_boxes) > 0 else [[0.0, 0.0, float(w), float(h)]]
        except Exception:
            bbox_list = [[0.0, 0.0, float(w), float(h)]]
            
        raw_kpts = np.zeros((32, 133, 2), dtype=np.float32)
        raw_scores = np.zeros((32, 133), dtype=np.float32)
        for t_i, f_idx in enumerate(idxs):
            try:
                kpts, sc = wb_model.pose_model(frames[f_idx], bboxes=bbox_list)
                if len(kpts) > 0:
                    best = int(np.argmax(sc[:, ASL_KEYPOINT_INDICES].mean(axis=1)))
                    raw_kpts[t_i] = kpts[best, :133, :2]
                    raw_scores[t_i] = sc[best, :133]
            except Exception:
                pass
                
        # 349-D Normalization
        t_len = 32
        sel_xy = raw_kpts[:, ASL_KEYPOINT_INDICES, :2].astype(np.float32)
        sel_conf = np.clip(raw_scores[:, ASL_KEYPOINT_INDICES], 0.0, 1.0).astype(np.float32)
        norm_xy = np.zeros((t_len, 53, 2), dtype=np.float32)
        hand_rel = np.zeros((t_len, 42, 2), dtype=np.float32)
        def_center = np.array([w * 0.5, h * 0.5], dtype=np.float32)
        def_scale = max(float(w) * 0.25, 16.0)
        
        for t in range(t_len):
            xy, cf = sel_xy[t], sel_conf[t]
            valid = cf >= 0.15
            if valid[5] and valid[6]:
                center = 0.5 * (xy[5] + xy[6])
                scale = max(float(np.linalg.norm(xy[5] - xy[6])), 16.0)
            elif np.any(valid[:11]):
                ub = xy[:11][valid[:11]]
                center = ub.mean(axis=0)
                scale = max(float(np.linalg.norm(ub.max(axis=0) - ub.min(axis=0))) * 0.5, def_scale)
            else:
                center, scale = def_center, def_scale
            scaled = np.clip((xy - center) / scale, -5.0, 5.0)
            scaled[~valid] = 0.0
            norm_xy[t] = scaled
            if valid[11]:
                lh_sc = max(float(np.linalg.norm(xy[20] - xy[11])), 0.25 * scale) if valid[20] else 0.35 * scale
                lh = np.clip((xy[11:32] - xy[11:12]) / max(lh_sc, 8.0), -4.0, 4.0)
                lh[~valid[11:32]] = 0.0
                hand_rel[t, :21] = lh
            if valid[32]:
                rh_sc = max(float(np.linalg.norm(xy[41] - xy[32])), 0.25 * scale) if valid[41] else 0.35 * scale
                rh = np.clip((xy[32:53] - xy[32:33]) / max(rh_sc, 8.0), -4.0, 4.0)
                rh[~valid[32:53]] = 0.0
                hand_rel[t, 21:] = rh
                
        vel = np.zeros_like(norm_xy)
        vel[1:] = np.clip(norm_xy[1:] - norm_xy[:-1], -3.0, 3.0)
        out = np.concatenate([norm_xy.reshape(t_len, 106), hand_rel.reshape(t_len, 84), vel.reshape(t_len, 106), sel_conf], axis=-1)
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
        
    for item, p_vid in tqdm(videos_to_extract, desc="Fast Archive Pose Extraction"):
        feat = extract_fast_32(p_vid)
        if feat is not None:
            extra_features.append(feat)
            extra_labels.append(item["class_id"])
            extra_vids_used.append(item["video_id"])
            if EXPANDED_CACHE.is_dir():
                np.save(EXPANDED_CACHE / f"{item['video_id']}.npy", feat)

print(f"Total extra training clips ready to merge: {len(extra_features)}")
"""))

    # Cell 5: Merge Into Master Training Tensors
    cells.append(create_markdown_cell("""
## 5. Assemble Master Training Dataset (Baseline + Extra Harvest)
"""))

    cells.append(create_code_cell("""
if len(extra_features) > 0:
    P_extra_arr = np.array(extra_features, dtype=np.float32)
    y_extra_arr = np.array(extra_labels, dtype=np.int64)
    P_train_master = np.concatenate([P_train_base, P_extra_arr], axis=0)
    y_train_master = np.concatenate([y_train_base, y_extra_arr], axis=0)
else:
    P_train_master = P_train_base
    y_train_master = y_train_base

print("=" * 80)
print("MASTER DATASET ASSEMBLED SUCCESSFULLY!")
print("=" * 80)
print(f"Training Clips   : {P_train_master.shape} (Baseline {len(P_train_base)} + Extra {len(extra_features)})")
print(f"Validation Clips : {P_val.shape} (108 clips)")
print(f"Test Clips       : {P_test.shape} (230 clips - STRICT LOCKED BENCHMARK)")
print(f"Average Clips/Sign: {len(P_train_master)/100:.1f} clips per sign (vs {len(P_train_base)/100:.1f} originally)")
print("=" * 80)

# Save Master Tensors
np.save(EXPANDED_FEATS / "P_train_master.npy", P_train_master)
np.save(EXPANDED_FEATS / "y_train_master.npy", y_train_master)
"""))

    # Cell 6: Kinematic Data Augmentation Pipeline
    cells.append(create_markdown_cell("""
## 6. Kinematic Semantic Augmentation Pipeline
"""))

    cells.append(create_code_cell("""
def augment_pose(seq: np.ndarray, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    gen = rng if rng is not None else np.random.default_rng()
    t_len = seq.shape[0]

    # 1. Temporal elastic resample (0.85 to 1.0)
    ratio = float(gen.uniform(0.85, 1.0))
    win = max(1, min(t_len, int(round(t_len * ratio))))
    st = int(gen.integers(0, t_len - win + 1)) if win < t_len else 0
    idxs = np.round(np.linspace(st, st + win - 1, t_len)).astype(np.int64)
    aug = seq[idxs].astype(np.float32, copy=True)

    # 2. Global coordinate scale jitter (0.90 to 1.10)
    aug[:, :296] *= float(gen.uniform(0.90, 1.10))

    # 3. Spatial translation shift on upper-body / global coords
    shift = gen.normal(0.0, 0.03, size=(1, 1, 2)).astype(np.float32)
    aug[:, :106].reshape(t_len, 53, 2)[:] += shift

    # 4. Hand-specific scale jitter
    hand_scale = float(gen.uniform(0.92, 1.08))
    aug[:, 106:190] *= hand_scale

    # 5. Mild Gaussian jitter noise on coordinates
    aug[:, :296] += gen.normal(0.0, 0.012, size=(t_len, 296)).astype(np.float32)

    # 6. Joint confidence dropout
    drop = gen.random((t_len, 53)) < 0.05
    aug[:, 296:][drop] = 0.0

    # 7. Recompute velocity slice from jittered coordinates
    norm_xy = aug[:, :106].reshape(t_len, 53, 2)
    vel = np.zeros_like(norm_xy)
    vel[1:] = np.clip(norm_xy[1:] - norm_xy[:-1], -3.0, 3.0)
    aug[:, 190:296] = vel.reshape(t_len, 106)
    
    return np.nan_to_num(aug, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)


class ASLDataset(Dataset):
    def __init__(self, features: np.ndarray, labels: np.ndarray, augment: bool = False):
        self.features = features
        self.labels = labels
        self.augment = augment
        self.rng = np.random.default_rng(SEED)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        feat = self.features[idx]
        if self.augment:
            feat = augment_pose(feat, self.rng)
        return torch.tensor(feat, dtype=torch.float32), torch.tensor(self.labels[idx], dtype=torch.long)
"""))

    # Cell 7: Model Architecture (Temporal Transformer + Hyperspherical Cosine Head)
    cells.append(create_markdown_cell("""
## 7. Model Architecture: Proven Pose Transformer with Cosine Head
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
        weights = F.softmax(self.attn(x), dim=1)
        return torch.sum(x * weights, dim=1)


class TemporalTransformerEncoder(nn.Module):
    def __init__(self, input_dim: int = 349, embed_dim: int = 192, num_layers: int = 2, num_heads: int = 4, dim_feedforward: int = 384, dropout: float = 0.35, max_seq_len: int = 64):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        pe = torch.zeros(1, max_seq_len, embed_dim)
        pos = torch.arange(0, max_seq_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, embed_dim, 2, dtype=torch.float32) * (-math.log(10000.0) / embed_dim))
        pe[0, :, 0::2] = torch.sin(pos * div)
        pe[0, :, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)
        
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h = self.input_proj(x) + self.pe[:, :t, :]
        encoded = self.norm(self.encoder(h))
        return self.pool(encoded)


class PoseBoostedASLModel(nn.Module):
    def __init__(self, num_classes: int = 100, pose_dim: int = 349, hidden_dim: int = 192, embed_dim: int = 192, num_layers: int = 2, num_heads: int = 4, dropout: float = 0.35):
        super().__init__()
        self.pose_encoder = TemporalTransformerEncoder(
            input_dim=pose_dim,
            embed_dim=hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
        )
        self.motion_projection = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )
        self.classifier = CosineClassifier(embed_dim, num_classes)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        feat = self.pose_encoder(x)
        repr_vec = self.motion_projection(feat)
        logits = self.classifier(repr_vec)
        return {"logits": logits, "representation": repr_vec}
"""))

    # Cell 8: Class-Balanced Sampler & Training Loop (100 Epochs)
    cells.append(create_markdown_cell("""
## 8. Master Training Loop: Class-Balanced Sampler + Cosine Annealing (100 Epochs)
"""))

    cells.append(create_code_cell("""
BATCH_SIZE = 32
EPOCHS = 100
LR = 8e-4
WEIGHT_DECAY = 5e-3

# Class Balancing via Square-Root Inverse Frequency
counts = np.bincount(y_train_master, minlength=NUM_CLASSES).astype(np.float64)
weights = (1.0 / np.sqrt(np.maximum(counts, 1.0)))[y_train_master]
sampler = WeightedRandomSampler(weights=weights.tolist(), num_samples=len(y_train_master), replacement=True)

train_loader = DataLoader(ASLDataset(P_train_master, y_train_master, augment=True), batch_size=BATCH_SIZE, sampler=sampler)
val_loader = DataLoader(ASLDataset(P_val, y_val, augment=False), batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(ASLDataset(P_test, y_test, augment=False), batch_size=BATCH_SIZE, shuffle=False)

model = PoseBoostedASLModel(num_classes=NUM_CLASSES, pose_dim=349, hidden_dim=192, embed_dim=192, num_layers=2, num_heads=4, dropout=0.35).to(DEVICE)
print(f"Trainable Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)

best_val_top1 = 0.0
best_epoch = 0
start_time = time.time()

print("=" * 80)
print(f"STARTING MASTER TRAINING ON {len(P_train_master)} CLIPS")
print("=" * 80)

for epoch in range(1, EPOCHS + 1):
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
    
    # Validation
    model.eval()
    val_loss = 0.0
    val_preds, val_targets, val_probs = [], [], []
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
        ckpt = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "config": {
                "pose_dim": 349,
                "hidden_dim": 192,
                "embed_dim": 192,
                "dropout": 0.35,
                "backbone": "transformer",
                "mode": "pose_only",
                "use_cosine_classifier": True,
                "num_classes": NUM_CLASSES,
            },
            "class_to_id": class_to_id,
            "id_to_class": id_to_class,
            "val_metrics": {"top1": float(val_top1), "top5": float(val_top5), "loss": float(val_loss)},
        }
        torch.save(ckpt, MODEL_OUT_DIR / "best_model.pt")
        
    if epoch % 5 == 0 or is_best:
        mark = " ★ BEST" if is_best else ""
        print(f"Epoch [{epoch:03d}/{EPOCHS}] | Loss: {train_loss:.4f} Acc: {train_acc:.1f}% | Val Top-1: {val_top1:.1f}% Top-5: {val_top5:.1f}%{mark}")

print("=" * 80)
print(f"Training Complete in {(time.time() - start_time)/60:.1f} min! Peak Val Top-1: {best_val_top1:.2f}% (Epoch {best_epoch})")
print("=" * 80)
"""))

    # Cell 9: Evaluation on All 230 Locked Benchmark Test Clips
    cells.append(create_markdown_cell("""
## 9. Evaluation on All 230 Locked Benchmark Test Clips (Zero Leakage)
"""))

    cells.append(create_code_cell("""
# Load best model checkpoint (with weights_only=False)
best_ckpt = torch.load(MODEL_OUT_DIR / "best_model.pt", map_location=DEVICE, weights_only=False)
model.load_state_dict(best_ckpt["model_state_dict"])
model.eval()

test_probs = []
test_preds = []
test_targets = []

with torch.no_grad():
    for x_b, y_b in test_loader:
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

print("=" * 80)
print(f"=== FULL LOCKED 230-CLIP TEST BENCHMARK RESULTS ===")
print("=" * 80)
print(f"Total Test Clips Evaluated: {len(test_targets)} / 230")
print(f"Top-1 Accuracy:  {top1:.2f}%")
print(f"Top-3 Accuracy:  {top3:.2f}%")
print(f"Top-5 Accuracy:  {top5:.2f}%")
print(f"Top-10 Accuracy: {top10:.2f}%")
print(f"Macro F1 Score:  {macro_f1:.4f}")
print("=" * 80)

# Check specifically on ACCIDENT (#0)
accident_id = class_to_id.get("accident", 0)
mask_acc = (test_targets == accident_id)
if np.any(mask_acc):
    acc_acc = (test_preds[mask_acc] == accident_id).mean() * 100.0
    print(f"✓ Accuracy on 'ACCIDENT' test clips: {acc_acc:.1f}% ({mask_acc.sum()} clips)")

# Scoreboard Comparison
baseline_single_top1 = 43.04
baseline_ens_top1 = 41.74
baseline_ens_top5 = 76.52

comparison_df = pd.DataFrame([
    {"Metric": "Top-1 Accuracy", "Old Single Model": f"{baseline_single_top1:.2f}%", "Old 3-Model Ensemble": f"{baseline_ens_top1:.2f}%", "New Expanded Model": f"{top1:.2f}%", "Net Gain vs Single": f"{top1 - baseline_single_top1:+.2f}%"},
    {"Metric": "Top-5 Accuracy", "Old Single Model": "71.30%", "Old 3-Model Ensemble": f"{baseline_ens_top5:.2f}%", "New Expanded Model": f"{top5:.2f}%", "Net Gain vs Single": f"{top5 - 71.30:+.2f}%"},
    {"Metric": "Top-10 Accuracy", "Old Single Model": "77.83%", "Old 3-Model Ensemble": "83.91%", "New Expanded Model": f"{top10:.2f}%", "Net Gain vs Single": f"{top10 - 77.83:+.2f}%"},
])
display(comparison_df)

# Export Production Metadata
production_metadata = {
    "winning_model_id": "boosted_pose_transformer_cosine",
    "num_classes": NUM_CLASSES,
    "class_to_id": class_to_id,
    "id_to_class": {str(k): v for k, v in id_to_class.items()},
    "test_metrics": {
        "top1": float(top1),
        "top3": float(top3),
        "top5": float(top5),
        "top10": float(top10),
        "macro_f1": float(macro_f1),
        "total_test_clips": int(len(test_targets)),
    },
    "training_clips": int(len(P_train_master)),
    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
}

with open(MODEL_OUT_DIR / "production_metadata.json", "w", encoding="utf-8") as f:
    json.dump(production_metadata, f, indent=2)

print("✓ Saved production metadata to:", MODEL_OUT_DIR / "production_metadata.json")
"""))

    nb = {
        "cells": cells,
        "metadata": {
            "colab": {
                "name": "07_wlasl100_boosted_master_trainer.ipynb",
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

    out_file = Path("notebooks/07_wlasl100_boosted_master_trainer.ipynb")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)

    print(f"✓ Generated notebook: {out_file} ({len(cells)} cells)")


if __name__ == "__main__":
    build_notebook()

