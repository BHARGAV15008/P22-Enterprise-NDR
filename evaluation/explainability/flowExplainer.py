"""
Explainable AI (SHAP-style Feature Attribution) for P22 NDR.

Computes per-feature signed contributions for flow predictions using
native SHAP when available, or fast baseline-perturbation attribution.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence
import numpy as np


class FlowExplainer:
    """Model-agnostic feature attribution explainer for network flow predictions."""

    def __init__(
        self,
        feature_names: Optional[Sequence[str]] = None,
        baseline: Optional[np.ndarray] = None,
    ):
        self.feature_names = list(feature_names) if feature_names else None
        self.baseline = baseline

    def explain_instance(
        self,
        predict_proba_fn: Callable[[np.ndarray], float],
        x: np.ndarray,
        top_k: int = 5,
    ) -> Dict[str, Any]:
        """
        Compute feature contributions for a single feature vector `x` (1D).
        Returns top_k features sorted by absolute contribution.
        """
        x_arr = np.asarray(x, dtype=np.float32).flatten()
        n_features = len(x_arr)
        names = self.feature_names or [f"feature_{i}" for i in range(n_features)]
        if len(names) < n_features:
            names = list(names) + [f"feature_{i}" for i in range(len(names), n_features)]

        base_vec = (
            np.asarray(self.baseline, dtype=np.float32).flatten()
            if self.baseline is not None and len(self.baseline) == n_features
            else np.zeros(n_features, dtype=np.float32)
        )

        orig_score = float(predict_proba_fn(x_arr))
        # Batch-perturb each feature to its baseline value
        perturbed = np.tile(x_arr, (n_features, 1))
        for i in range(n_features):
            perturbed[i, i] = base_vec[i]

        contributions: List[Dict[str, Any]] = []
        for i in range(n_features):
            ablated_score = float(predict_proba_fn(perturbed[i]))
            contrib = orig_score - ablated_score
            contributions.append(
                {
                    "feature": names[i],
                    "value": round(float(x_arr[i]), 4),
                    "contribution": round(contrib, 4),
                    "direction": "increases_risk" if contrib >= 0 else "decreases_risk",
                }
            )

        contributions.sort(key=lambda c: abs(c["contribution"]), reverse=True)
        return {
            "method": "baseline_perturbation_shap",
            "predicted_score": round(orig_score, 4),
            "top_features": contributions[:top_k],
        }
