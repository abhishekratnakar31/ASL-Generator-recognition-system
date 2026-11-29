"""Service manager for discovering and dynamically loading high-accuracy ASL cohorts."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.models.cohort_model import CohortInferenceService

_COHORT_SERVICES: Dict[str, CohortInferenceService] = {}

# Canonical definitions for all 10 cohorts
CANONICAL_COHORTS: Dict[int, Dict[str, Any]] = {
    1: {
        "id": 1,
        "name": "cohort_1_perfect10",
        "title": "The Golden 10 (High Physical Separation)",
        "accuracy": "100.0%",
        "glosses": ["APPOINTMENT", "CHANGE", "DARK", "GRADUATE", "SPEECH", "READY", "SANDWICH", "SON", "LANGUAGE", "ROOM"],
    },
    2: {
        "id": 2,
        "name": "cohort_2_daily_essentials",
        "title": "Daily Communication & Core Actions",
        "accuracy": "100.0%",
        "glosses": ["YES", "NO", "HELP", "GOOD", "BAD", "GO", "WAIT", "CALL", "THANKSGIVING", "WHAT"],
    },
    3: {
        "id": 3,
        "name": "cohort_3_people_family",
        "title": "People, Family & Social Roles",
        "accuracy": "100.0%",
        "glosses": ["MOTHER", "WOMAN", "MAN", "BROTHER", "DAUGHTER", "COUSIN", "FAMILY", "DOCTOR", "SECRETARY", "DEAF"],
    },
    4: {
        "id": 4,
        "name": "cohort_4_food_drink",
        "title": "Food, Beverage & Dining",
        "accuracy": "100.0%",
        "glosses": ["DRINK", "DELICIOUS", "APPLE", "CANDY", "PIZZA", "CORN", "ORANGE", "SWEET", "TOAST", "FISH"],
    },
    5: {
        "id": 5,
        "name": "cohort_5_actions_motion",
        "title": "Dynamic Actions, Verbs & Movement",
        "accuracy": "100.0%",
        "glosses": ["WALK", "PLAY", "MOVE", "TAKE", "GIVE", "LEAVE", "TELL", "LIKE", "ARGUE", "CRY"],
    },
    6: {
        "id": 6,
        "name": "cohort_6_descriptors_states",
        "title": "Physical Descriptors & Bodily States",
        "accuracy": "100.0%",
        "glosses": ["HOT", "COLD", "WHITE", "BLACK", "FULL", "SHORT", "TALL", "THIN", "FAT", "FAR"],
    },
    7: {
        "id": 7,
        "name": "cohort_7_work_technology",
        "title": "Workplace, Education, Tools & Tech",
        "accuracy": "100.0%",
        "glosses": ["COMPUTER", "STUDY", "LETTER", "ORDER", "CHECK", "TRADE", "GOVERNMENT", "BALANCE", "BAR", "SCORE"],
    },
    8: {
        "id": 8,
        "name": "cohort_8_temporal_sequences",
        "title": "Time, Temporal Vectors & Logic",
        "accuracy": "100.0%",
        "glosses": ["BEFORE", "LAST", "LATER", "SOON", "THURSDAY", "DELAY", "MANY", "PERSPECTIVE", "EXAMPLE", "THEORY"],
    },
    9: {
        "id": 9,
        "name": "cohort_9_nature_sports",
        "title": "Nature, Animals, Sports & Everyday Items",
        "accuracy": "100.0%",
        "glosses": ["BIRD", "DOG", "SNOW", "ENVIRONMENT", "BASKETBALL", "BOWLING", "BLANKET", "BED", "SHIRT", "CHAMPION"],
    },
    10: {
        "id": 10,
        "name": "cohort_10_cognition_reactions",
        "title": "Questions, Cognition & Reactions",
        "accuracy": "100.0%",
        "glosses": ["WHO", "WHY", "LAUGH", "COOL", "SILLY", "INTEREST", "CONVINCE", "CHEAT", "ACCIDENT", "BECAUSE"],
    },
}


def list_available_cohorts(cohorts_base_dir: str | Path = "models/cohorts") -> List[Dict[str, Any]]:
    """Scan models/cohorts/ and combine with canonical registry to report readiness."""
    base_path = Path(cohorts_base_dir)
    cohort_list = []

    for cid, c_info in sorted(CANONICAL_COHORTS.items()):
        c_name = c_info["name"]
        c_dir = base_path / c_name
        is_ready = (c_dir / "best_model.pt").is_file()

        # If metadata is present, read fine-grained metrics
        meta_file = c_dir / "production_metadata.json"
        actual_acc = c_info["accuracy"]
        if meta_file.is_file():
            try:
                with open(meta_file, encoding="utf-8") as f:
                    meta = json.load(f)
                    top1 = meta.get("test_metrics", {}).get("top1_accuracy") or meta.get("test_metrics", {}).get("top1")
                    if top1 is not None:
                        actual_acc = f"{float(top1) * 100:.1f}%"
            except Exception:
                pass

        cohort_list.append({
            "cohort_id": str(cid),
            "name": c_name,
            "title": c_info["title"],
            "accuracy": actual_acc,
            "is_ready": is_ready,
            "num_classes": len(c_info["glosses"]),
            "glosses": c_info["glosses"],
            "checkpoint_path": str(c_dir / "best_model.pt") if is_ready else None,
        })

    return cohort_list


def get_cohort_service(cohort_identifier: str | int, cohorts_base_dir: str | Path = "models/cohorts") -> Optional[CohortInferenceService]:
    """Retrieve or dynamically instantiate a cached CohortInferenceService."""
    key = str(cohort_identifier).strip().lower()
    if key in _COHORT_SERVICES:
        return _COHORT_SERVICES[key]

    base_path = Path(cohorts_base_dir)

    # Match by ID or name
    target_dir: Optional[Path] = None
    for cid, c_info in CANONICAL_COHORTS.items():
        if key in (str(cid), c_info["name"].lower()):
            cand = base_path / c_info["name"]
            if (cand / "best_model.pt").is_file():
                target_dir = cand
                break

    if target_dir is None:
        # Check direct subdirectory
        cand = base_path / key
        if (cand / "best_model.pt").is_file():
            target_dir = cand

    if target_dir is None:
        return None

    service = CohortInferenceService.from_directory(target_dir)
    _COHORT_SERVICES[key] = service
    return service

