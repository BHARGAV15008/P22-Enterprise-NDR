"""
Visualization Module
=====================
Comprehensive visualization utilities for model evaluation.
"""

# Base
from encryptedTrafficIDS.evaluation.visualization.baseVisualization import (
    VisualizationConfig,
    BaseVisualizer
)

# Confusion Matrix
from encryptedTrafficIDS.evaluation.visualization.confusionMatrixVisualization import (
    ConfusionMatrixVisualizer,
    BinaryConfusionVisualizer
)

# Curves
from encryptedTrafficIDS.evaluation.visualization.curveVisualization import (
    ROCCurveVisualizer,
    PRCurveVisualizer,
    LearningCurveVisualizer,
    CalibrationCurveVisualizer
)

# Metrics
from encryptedTrafficIDS.evaluation.visualization.metricsVisualization import (
    MetricsBarVisualizer,
    MetricsRadarVisualizer,
    MetricsHeatmapVisualizer,
    PerClassMetricsVisualizer
)

# Features
from encryptedTrafficIDS.evaluation.visualization.featureVisualization import (
    FeatureImportanceVisualizer,
    FeatureDistributionVisualizer,
    DimensionalityReductionVisualizer
)

__all__ = [
    # Base
    "VisualizationConfig",
    "BaseVisualizer",
    
    # Confusion Matrix
    "ConfusionMatrixVisualizer",
    "BinaryConfusionVisualizer",
    
    # Curves
    "ROCCurveVisualizer",
    "PRCurveVisualizer",
    "LearningCurveVisualizer",
    "CalibrationCurveVisualizer",
    
    # Metrics
    "MetricsBarVisualizer",
    "MetricsRadarVisualizer",
    "MetricsHeatmapVisualizer",
    "PerClassMetricsVisualizer",
    
    # Features
    "FeatureImportanceVisualizer",
    "FeatureDistributionVisualizer",
    "DimensionalityReductionVisualizer"
]
