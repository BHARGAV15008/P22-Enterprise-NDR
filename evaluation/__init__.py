"""
Evaluation Module
==================
Comprehensive model evaluation with metrics and visualization.
"""

# Metrics Calculators
from encryptedTrafficIDS.evaluation.metricsCalculators.baseMetrics import (
    MetricsConfig,
    MetricsResult,
    BaseMetricsCalculator
)

from encryptedTrafficIDS.evaluation.metricsCalculators.classificationMetrics import (
    ClassificationMetricsCalculator,
    BinaryClassificationMetrics,
    MultiClassMetrics,
    ThresholdMetrics,
    AnomalyDetectionMetrics
)

from encryptedTrafficIDS.evaluation.metricsCalculators.curveMetrics import (
    CurveData,
    ROCCurveCalculator,
    PRCurveCalculator,
    LiftCurveCalculator,
    CalibrationCurveCalculator,
    LearningCurveCalculator
)

# Visualization
from encryptedTrafficIDS.evaluation.visualization.baseVisualization import (
    VisualizationConfig,
    BaseVisualizer
)

from encryptedTrafficIDS.evaluation.visualization.confusionMatrixVisualization import (
    ConfusionMatrixVisualizer,
    BinaryConfusionVisualizer
)

from encryptedTrafficIDS.evaluation.visualization.curveVisualization import (
    ROCCurveVisualizer,
    PRCurveVisualizer,
    LearningCurveVisualizer,
    CalibrationCurveVisualizer
)

from encryptedTrafficIDS.evaluation.visualization.metricsVisualization import (
    MetricsBarVisualizer,
    MetricsRadarVisualizer,
    MetricsHeatmapVisualizer,
    PerClassMetricsVisualizer
)

from encryptedTrafficIDS.evaluation.visualization.featureVisualization import (
    FeatureImportanceVisualizer,
    FeatureDistributionVisualizer,
    DimensionalityReductionVisualizer
)

# Evaluation Service
from encryptedTrafficIDS.evaluation.evaluationService.evaluationService import (
    MetricsFactory,
    VisualizerFactory,
    EvaluationReport,
    EvaluationPipeline,
    EvaluationService,
    InteractiveEvaluationCLI
)

__all__ = [
    # Metrics - Base
    "MetricsConfig",
    "MetricsResult",
    "BaseMetricsCalculator",
    
    # Metrics - Classification
    "ClassificationMetricsCalculator",
    "BinaryClassificationMetrics",
    "MultiClassMetrics",
    "ThresholdMetrics",
    "AnomalyDetectionMetrics",
    
    # Metrics - Curves
    "CurveData",
    "ROCCurveCalculator",
    "PRCurveCalculator",
    "LiftCurveCalculator",
    "CalibrationCurveCalculator",
    "LearningCurveCalculator",
    
    # Visualization - Base
    "VisualizationConfig",
    "BaseVisualizer",
    
    # Visualization - Confusion Matrix
    "ConfusionMatrixVisualizer",
    "BinaryConfusionVisualizer",
    
    # Visualization - Curves
    "ROCCurveVisualizer",
    "PRCurveVisualizer",
    "LearningCurveVisualizer",
    "CalibrationCurveVisualizer",
    
    # Visualization - Metrics
    "MetricsBarVisualizer",
    "MetricsRadarVisualizer",
    "MetricsHeatmapVisualizer",
    "PerClassMetricsVisualizer",
    
    # Visualization - Features
    "FeatureImportanceVisualizer",
    "FeatureDistributionVisualizer",
    "DimensionalityReductionVisualizer",
    
    # Evaluation Service
    "MetricsFactory",
    "VisualizerFactory",
    "EvaluationReport",
    "EvaluationPipeline",
    "EvaluationService",
    "InteractiveEvaluationCLI"
]
