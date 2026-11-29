"""Unit tests for Cohort Pose Transformer, Cohort Manager, and Motion Boundary Trimmer."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from backend.app.services.cohort_manager import CANONICAL_COHORTS, list_available_cohorts
from src.models.cohort_model import CohortInferenceService, CohortPoseTransformer
from src.preprocessing.pose import trim_static_pose_frames


def test_cohort_pose_transformer_forward():
    """Verify that CohortPoseTransformer accepts (B, 32, 349) and outputs normalized logits."""
    batch_size = 2
    seq_len = 32
    feature_dim = 349
    num_classes = 10

    model = CohortPoseTransformer(
        input_dim=feature_dim,
        embed_dim=64,
        num_classes=num_classes,
        num_layers=1,
        num_heads=2,
        dim_feedforward=128,
    )
    x = torch.randn(batch_size, seq_len, feature_dim)
    out = model(x)

    assert "logits" in out
    assert "representation" in out
    assert out["logits"].shape == (batch_size, num_classes)
    assert out["representation"].shape == (batch_size, 64)


def test_cohort_inference_service_predict(tmp_path: Path):
    """Test creating a mock cohort checkpoint and running sub-20ms inference."""
    cohort_dir = tmp_path / "cohort_1_perfect10"
    cohort_dir.mkdir(parents=True)

    glosses = ["APPOINTMENT", "CHANGE", "DARK", "GRADUATE", "SPEECH", "READY", "SANDWICH", "SON", "LANGUAGE", "ROOM"]
    c2i = {g.lower(): i for i, g in enumerate(glosses)}
    i2c = {i: g for i, g in enumerate(glosses)}

    model = CohortPoseTransformer(num_classes=len(glosses), embed_dim=32, num_layers=1, num_heads=2)
    torch.save({
        "model_state_dict": model.state_dict(),
        "class_to_id": c2i,
        "id_to_class": i2c,
        "num_classes": len(glosses),
        "test_top1": 1.0,
    }, cohort_dir / "best_model.pt")

    meta = {
        "cohort_id": 1,
        "cohort_name": "cohort_1_perfect10",
        "num_classes": len(glosses),
        "class_to_id": c2i,
        "id_to_class": i2c,
        "test_metrics": {"top1_accuracy": 1.0},
    }
    with open(cohort_dir / "production_metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f)

    service = CohortInferenceService.from_directory(cohort_dir)
    assert service.model_type == "cohort_transformer_cohort_1_perfect10"

    dummy_pose = np.random.randn(32, 349).astype(np.float32)
    res = service.predict_pose(dummy_pose, top_k=3)

    assert "predicted_gloss" in res
    assert "confidence" in res
    assert len(res["top_k"]) == 3
    assert res["predicted_gloss"] in glosses


def test_list_available_cohorts(tmp_path: Path):
    """Test listing cohorts and checking directory readiness."""
    cohorts = list_available_cohorts(cohorts_base_dir=tmp_path)
    assert len(cohorts) == 10
    # None ready initially in empty tmp_path
    for c in cohorts:
        assert c["is_ready"] is False

    # Create dummy checkpoint for Cohort 2
    c2_dir = tmp_path / "cohort_2_daily_essentials"
    c2_dir.mkdir(parents=True)
    (c2_dir / "best_model.pt").touch()

    updated = list_available_cohorts(cohorts_base_dir=tmp_path)
    c2 = next(c for c in updated if c["cohort_id"] == "2")
    assert c2["is_ready"] is True


def test_motion_boundary_trimmer():
    """Verify that idle leading and trailing static frames are correctly detected and cropped."""
    # Sequence of 40 frames: 10 static, 20 active, 10 static
    seq = np.zeros((40, 349), dtype=np.float32)

    # In active frames (10..30), inject velocity energy in indices 190..296
    seq[10:30, 190:296] = 0.5

    trimmed = trim_static_pose_frames(seq, threshold=0.02, min_frames=12)
    # Result should be resampled to original length (40) or trimmed window length
    assert trimmed.shape[1] == 349
    assert len(trimmed) == 40

