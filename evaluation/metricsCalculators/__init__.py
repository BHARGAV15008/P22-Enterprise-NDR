"""
Metrics Calculators Module
===========================
Comprehensive metrics calculation for model evaluation.
"""

# Base
from encryptedTrafficIDS.evaluation.metricsCalculators.baseMetrics import (
    MetricsConfig,
    MetricsResult,
    BaseMetricsCalculator
)

# Classification Metrics
from encryptedTrafficIDS.evaluation.metricsCalculators.classificationMetrics import (
    ClassificationMetricsCalculator,
    BinaryClassificationMetrics,
    MultiClassMetrics,
    ThresholdMetrics,
    AnomalyDetectionMetrics
)

# Curve Metrics
from encryptedTrafficIDS.evaluation.metricsCalculators.curveMetrics import (
    CurveData,
    ROCCurveCalculator,
    PRCurveCalculator,
    LiftCurveCalculator,
    CalibrationCurveCalculator,
    LearningCurveCalculator
)

__all__ = [
    # Base
    "MetricsConfig",
    "MetricsResult",
    "BaseMetricsCalculator",
    
    # Classification
    "ClassificationMetricsCalculator",
    "BinaryClassificationMetrics",
    "MultiClassMetrics",
    "ThresholdMetrics",
    "AnomalyDetectionMetrics",
    
    # Curves
    "CurveData",
    "ROCCurveCalculator",
    "PRCurveCalculator",
    "LiftCurveCalculator",
    "CalibrationCurveCalculator",
    "LearningCurveCalculator"
]
