"""Cohort Pose Transformer model and inference service for high-density ASL cohorts."""

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.multimodal.pose_multimodal_model import CosineClassifier


class CohortPoseTransformer(nn.Module):
    """2-Layer Self-Attention Pose Transformer with CosineClassifier head."""

    def __init__(
        self,
        input_dim: int = 349,
        embed_dim: int = 192,
        num_classes: int = 10,
        num_layers: int = 2,
        num_heads: int = 4,
        dim_feedforward: int = 512,
        dropout: float = 0.25,
        max_seq_len: int = 64,
    ) -> None:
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
        self.classifier = CosineClassifier(embed_dim, num_classes)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        b, t, d = x.shape
        h = self.input_proj(x) + self.pos_embed[:, :t, :]
        encoded = self.norm(self.encoder(h))
        repr_vec = encoded.mean(dim=1)
        logits = self.classifier(repr_vec)
        return {"logits": logits, "representation": repr_vec}


class CohortInferenceService:
    """Dedicated inference service for a trained 10-sign cohort model."""

    def __init__(
        self,
        model: CohortPoseTransformer,
        class_to_id: Dict[str, int],
        id_to_class: Dict[int, str],
        cohort_metadata: Dict[str, Any],
        device: torch.device,
    ) -> None:
        self.model = model.to(device).eval()
        self.class_to_id = class_to_id
        self.id_to_class = {int(k): str(v) for k, v in id_to_class.items()}
        self.metadata = cohort_metadata
        self.device = device
        self.model_type = (
            f"cohort_transformer_{cohort_metadata.get('cohort_name', '10class')}"
        )

    @classmethod
    def from_directory(
        cls,
        cohort_dir: str | Path,
        device: Optional[torch.device] = None,
    ) -> "CohortInferenceService":
        c_path = Path(cohort_dir)
        ckpt_file = c_path / "best_model.pt"
        meta_file = c_path / "production_metadata.json"

        if not ckpt_file.is_file():
            raise FileNotFoundError(f"Missing checkpoint file: {ckpt_file}")

        dev = device or torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available() else "cpu"
        )

        checkpoint = torch.load(ckpt_file, map_location=dev)
        meta = {}
        if meta_file.is_file():
            import json

            with open(meta_file, encoding="utf-8") as f:
                meta = json.load(f)

        num_classes = (
            checkpoint.get("num_classes", len(checkpoint.get("id_to_class", {}))) or 10
        )
        class_to_id = checkpoint.get("class_to_id", meta.get("class_to_id", {}))
        id_to_class = checkpoint.get("id_to_class", meta.get("id_to_class", {}))

        state_dict = checkpoint["model_state_dict"]
        embed_dim = int(state_dict["pos_embed"].shape[-1])
        encoder_layer_indices = [
            int(k.split(".")[2]) + 1
            for k in state_dict.keys()
            if k.startswith("encoder.layers.")
        ]
        num_layers = max(encoder_layer_indices) if encoder_layer_indices else 2
        num_heads = 4 if embed_dim % 4 == 0 else (2 if embed_dim % 2 == 0 else 1)

        model = CohortPoseTransformer(
            num_classes=num_classes,
            embed_dim=embed_dim,
            num_layers=num_layers,
            num_heads=num_heads,
        )
        model.load_state_dict(state_dict)
        return cls(model, class_to_id, id_to_class, meta, dev)

    def predict_pose(
        self,
        pose_data: np.ndarray | List[List[float]],
        top_k: int = 5,
    ) -> Dict[str, Any]:
        """Direct sub-20ms inference on (32, 349) keypoint kinematic sequence."""
        import time

        t0 = time.perf_counter()
        arr = np.asarray(pose_data, dtype=np.float32)
        if arr.ndim == 2:
            arr = np.expand_dims(arr, axis=0)

        # Pad or interpolate to 32 frames if needed
        t_len = arr.shape[1]
        if t_len != 32:
            idxs = np.round(np.linspace(0, t_len - 1, 32)).astype(np.int64)
            arr = arr[:, idxs, :]

        with torch.no_grad():
            x = torch.from_numpy(arr).float().to(self.device)
            out = self.model(x)
            probs = F.softmax(out["logits"], dim=-1)[0]
            scores, indices = torch.topk(probs, k=min(top_k, len(self.id_to_class)))

        latency = round((time.perf_counter() - t0) * 1000.0, 2)
        top_ladder = []
        for p, cid in zip(scores.cpu().tolist(), indices.cpu().tolist()):
            top_ladder.append(
                {
                    "class_id": int(cid),
                    "gloss": self.id_to_class[int(cid)].upper(),
                    "confidence": round(float(p), 4),
                    "score": round(float(p), 4),
                }
            )

        pred_id = top_ladder[0]["class_id"]
        pred_gloss = top_ladder[0]["gloss"]
        pred_conf = top_ladder[0]["confidence"]

        return {
            "predicted_gloss": pred_gloss,
            "predicted_class_id": pred_id,
            "confidence": pred_conf,
            "top_k": top_ladder,
            "model_type": self.model_type,
            "latency_ms": latency,
        }
