"""
Shadow Deployment & Canary Rollout Manager with Automated FAR Rollback.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np
from sklearn.metrics import f1_score


@dataclass
class ShadowEvaluationResult:
    candidate_version: str
    samples_evaluated: int
    active_f1: float
    shadow_f1: float
    shadow_far: float
    decision: str  # promote | keep_shadow | rollback

    def to_dict(self) -> Dict[str, Any]:
        return {
            "candidate_version": self.candidate_version,
            "samples_evaluated": self.samples_evaluated,
            "active_f1": round(self.active_f1, 4),
            "shadow_f1": round(self.shadow_f1, 4),
            "shadow_far": round(self.shadow_far, 4),
            "decision": self.decision,
        }


class ShadowDeploymentManager:
    """Runs shadow candidate predictions silently alongside active model and rolls back if FAR > 2%."""

    def __init__(self, active_version: str = "v1.0", max_allowed_far: float = 0.02) -> None:
        self.active_version = active_version
        self.max_allowed_far = max_allowed_far
        self.rollout_history: List[ShadowEvaluationResult] = []

    @staticmethod
    def _false_alarm_rate(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        neg_mask = y_true == 0
        if not np.any(neg_mask):
            return 0.0
        fp = np.sum((y_pred == 1) & neg_mask)
        return float(fp / np.sum(neg_mask))

    def evaluate_shadow(
        self,
        candidate_version: str,
        y_true: np.ndarray,
        active_preds: np.ndarray,
        shadow_preds: np.ndarray,
    ) -> ShadowEvaluationResult:
        y_t = np.asarray(y_true)
        a_p = np.asarray(active_preds)
        s_p = np.asarray(shadow_preds)

        active_f1 = float(f1_score(y_t, a_p, zero_division=0))
        shadow_f1 = float(f1_score(y_t, s_p, zero_division=0))
        shadow_far = self._false_alarm_rate(y_t, s_p)

        if shadow_far > self.max_allowed_far:
            decision = "rollback"
        elif shadow_f1 >= active_f1:
            decision = "promote"
            self.active_version = candidate_version
        else:
            decision = "keep_shadow"

        res = ShadowEvaluationResult(
            candidate_version=candidate_version,
            samples_evaluated=len(y_t),
            active_f1=active_f1,
            shadow_f1=shadow_f1,
            shadow_far=shadow_far,
            decision=decision,
        )
        self.rollout_history.append(res)
        return res
