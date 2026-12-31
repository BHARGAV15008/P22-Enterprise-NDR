"""
Concept & Data Drift Monitor (PSI & Kolmogorov-Smirnov Test).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
from scipy import stats


@dataclass
class FeatureDriftReport:
    feature_name: str
    psi: float
    ks_statistic: float
    ks_p_value: float
    status: str  # ok | warning | critical

    def to_dict(self) -> Dict[str, Any]:
        return {
            "feature_name": self.feature_name,
            "psi": round(self.psi, 4),
            "ks_statistic": round(self.ks_statistic, 4),
            "ks_p_value": round(self.ks_p_value, 6),
            "status": self.status,
        }


class DriftDetector:
    """Monitors live feature distributions against reference baselines via PSI + KS-test."""

    def __init__(self, psi_warning: float = 0.15, psi_critical: float = 0.25, ks_alpha: float = 0.01) -> None:
        self.psi_warning = psi_warning
        self.psi_critical = psi_critical
        self.ks_alpha = ks_alpha
        self.reference_baselines: Dict[str, np.ndarray] = {}

    def set_reference(self, feature_name: str, values: np.ndarray) -> None:
        self.reference_baselines[feature_name] = np.asarray(values, dtype=np.float64)

    @staticmethod
    def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
        if len(expected) == 0 or len(actual) == 0:
            return 0.0
        quantiles = np.linspace(0, 100, bins + 1)
        bin_edges = np.unique(np.percentile(expected, quantiles))
        if len(bin_edges) < 2:
            return 0.0
        exp_counts, _ = np.histogram(expected, bins=bin_edges)
        act_counts, _ = np.histogram(actual, bins=bin_edges)
        exp_pct = np.clip(exp_counts / max(1, len(expected)), 1e-6, None)
        act_pct = np.clip(act_counts / max(1, len(actual)), 1e-6, None)
        return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))

    def evaluate_feature(self, feature_name: str, live_values: np.ndarray) -> FeatureDriftReport:
        ref = self.reference_baselines.get(feature_name)
        live = np.asarray(live_values, dtype=np.float64)
        if ref is None or len(ref) < 5 or len(live) < 5:
            return FeatureDriftReport(feature_name, 0.0, 0.0, 1.0, "ok")

        psi = self.compute_psi(ref, live)
        ks_stat, p_val = stats.ks_2samp(ref, live)

        if psi >= self.psi_critical or (psi >= self.psi_warning and p_val < self.ks_alpha):
            status = "critical"
        elif psi >= self.psi_warning or p_val < self.ks_alpha:
            status = "warning"
        else:
            status = "ok"

        return FeatureDriftReport(feature_name, psi, float(ks_stat), float(p_val), status)

    def evaluate_all(self, live_batch: Dict[str, np.ndarray]) -> Dict[str, Any]:
        reports = [self.evaluate_feature(k, v).to_dict() for k, v in live_batch.items() if k in self.reference_baselines]
        overall = "critical" if any(r["status"] == "critical" for r in reports) else "warning" if any(r["status"] == "warning" for r in reports) else "ok"
        return {"overall_status": overall, "features": reports}
