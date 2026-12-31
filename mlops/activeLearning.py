"""
Analyst Feedback Loop & Active Learning Dataset Curator.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


VALID_VERDICTS = {"True Positive", "Benign False Positive", "Authorized Scanner"}


@dataclass
class AnalystFeedback:
    incident_id: str
    flow_id: str
    analyst: str
    verdict: str
    features: Dict[str, float] = field(default_factory=dict)
    notes: str = ""
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "incident_id": self.incident_id,
            "flow_id": self.flow_id,
            "analyst": self.analyst,
            "verdict": self.verdict,
            "label": 1 if self.verdict == "True Positive" else 0,
            "features": self.features,
            "notes": self.notes,
            "timestamp": self.timestamp,
        }


class ActiveLearningStore:
    """Captures SOC analyst verdicts for incremental retraining."""

    def __init__(self, storage_path: Optional[Path] = None, retrain_trigger_count: int = 250) -> None:
        self.storage_path = storage_path
        self.retrain_trigger_count = retrain_trigger_count
        self.feedback_buffer: List[AnalystFeedback] = []

    def submit_verdict(
        self,
        incident_id: str,
        flow_id: str,
        analyst: str,
        verdict: str,
        features: Optional[Dict[str, float]] = None,
        notes: str = "",
    ) -> AnalystFeedback:
        if verdict not in VALID_VERDICTS:
            raise ValueError(f"Invalid verdict '{verdict}'. Must be one of {sorted(VALID_VERDICTS)}")
        fb = AnalystFeedback(
            incident_id=incident_id,
            flow_id=flow_id,
            analyst=analyst,
            verdict=verdict,
            features=features or {},
            notes=notes,
        )
        self.feedback_buffer.append(fb)
        if self.storage_path is not None:
            self.storage_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.storage_path, "a") as f:
                f.write(json.dumps(fb.to_dict()) + "\n")
        return fb

    def retrain_ready(self) -> bool:
        return len(self.feedback_buffer) >= self.retrain_trigger_count
