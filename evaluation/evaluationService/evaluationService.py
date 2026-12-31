"""
Evaluation Service Module
==========================
High-level service for model evaluation.
"""

from typing import Any, Dict, List, Optional, Tuple, Type, Union
import numpy as np
import logging
from dataclasses import dataclass, field
from pathlib import Path
import json

from encryptedTrafficIDS.evaluation.metricsCalculators.baseMetrics import (
    MetricsConfig, MetricsResult, BaseMetricsCalculator
)
from encryptedTrafficIDS.evaluation.metricsCalculators.classificationMetrics import (
    ClassificationMetricsCalculator,
    BinaryClassificationMetrics,
    MultiClassMetrics,
    ThresholdMetrics,
    AnomalyDetectionMetrics
)
from encryptedTrafficIDS.evaluation.metricsCalculators.curveMetrics import (
    ROCCurveCalculator,
    PRCurveCalculator,
    LiftCurveCalculator,
    CalibrationCurveCalculator,
    LearningCurveCalculator
)
from encryptedTrafficIDS.evaluation.visualization.baseVisualization import VisualizationConfig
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

logger = logging.getLogger(__name__)


class MetricsFactory:
    """
    Factory for creating metrics calculators.
    """
    
    _calculators: Dict[str, Type[BaseMetricsCalculator]] = {
        "classification": ClassificationMetricsCalculator,
        "binary": BinaryClassificationMetrics,
        "multiclass": MultiClassMetrics,
        "threshold": ThresholdMetrics,
        "anomaly": AnomalyDetectionMetrics,
        "roc": ROCCurveCalculator,
        "pr": PRCurveCalculator,
        "lift": LiftCurveCalculator,
        "calibration": CalibrationCurveCalculator
    }
    
    @classmethod
    def register(cls, name: str, calculatorClass: Type[BaseMetricsCalculator]) -> None:
        """Register a new calculator."""
        cls._calculators[name.lower()] = calculatorClass
        logger.info(f"Registered calculator: {name}")
        
    @classmethod
    def create(
        cls,
        calculatorType: str,
        config: Optional[MetricsConfig] = None,
        **kwargs
    ) -> BaseMetricsCalculator:
        """
        Create a calculator instance.
        
        Args:
            calculatorType: Type of calculator
            config: Metrics configuration
            **kwargs: Additional arguments
            
        Returns:
            Calculator instance
        """
        calcKey = calculatorType.lower()
        
        if calcKey not in cls._calculators:
            raise ValueError(
                f"Unknown calculator type: {calculatorType}. "
                f"Available: {list(cls._calculators.keys())}"
            )
            
        return cls._calculators[calcKey](config=config, **kwargs)
    
    @classmethod
    def listCalculators(cls) -> List[str]:
        """Get list of available calculators."""
        return list(cls._calculators.keys())


class VisualizerFactory:
    """
    Factory for creating visualizers.
    """
    
    _visualizers: Dict[str, Type] = {
        "confusion_matrix": ConfusionMatrixVisualizer,
        "binary_confusion": BinaryConfusionVisualizer,
        "roc": ROCCurveVisualizer,
        "pr": PRCurveVisualizer,
        "learning": LearningCurveVisualizer,
        "calibration": CalibrationCurveVisualizer,
        "bar": MetricsBarVisualizer,
        "radar": MetricsRadarVisualizer,
        "heatmap": MetricsHeatmapVisualizer,
        "per_class": PerClassMetricsVisualizer
    }
    
    @classmethod
    def register(cls, name: str, visualizerClass: Type) -> None:
        """Register a new visualizer."""
        cls._visualizers[name.lower()] = visualizerClass
        logger.info(f"Registered visualizer: {name}")
        
    @classmethod
    def create(
        cls,
        visualizerType: str,
        config: Optional[VisualizationConfig] = None
    ):
        """
        Create a visualizer instance.
        
        Args:
            visualizerType: Type of visualizer
            config: Visualization configuration
            
        Returns:
            Visualizer instance
        """
        vizKey = visualizerType.lower()
        
        if vizKey not in cls._visualizers:
            raise ValueError(
                f"Unknown visualizer type: {visualizerType}. "
                f"Available: {list(cls._visualizers.keys())}"
            )
            
        return cls._visualizers[vizKey](config=config)
    
    @classmethod
    def listVisualizers(cls) -> List[str]:
        """Get list of available visualizers."""
        return list(cls._visualizers.keys())


@dataclass
class EvaluationReport:
    """
    Comprehensive evaluation report.
    """
    
    modelName: str
    metricsResults: Dict[str, MetricsResult]
    visualizations: List[str]  # Paths to saved visualizations
    summary: Dict[str, Any]
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def toDict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "modelName": self.modelName,
            "metricsResults": {
                name: result.toDict() 
                for name, result in self.metricsResults.items()
            },
            "visualizations": self.visualizations,
            "summary": self.summary,
            "metadata": self.metadata
        }
    
    def save(self, path: Union[str, Path]) -> None:
        """Save report to file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        def _jsonDefault(obj: Any) -> Any:
            if isinstance(obj, np.floating):
                return float(obj)
            if isinstance(obj, np.integer):
                return int(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, Path):
                return str(obj)
            raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

        with open(path, "w") as f:
            json.dump(self.toDict(), f, indent=2, default=_jsonDefault)
            
    def printSummary(self) -> None:
        """Print summary to console."""
        print(f"\n{'='*60}")
        print(f"Evaluation Report: {self.modelName}")
        print(f"{'='*60}")
        
        for metricName, result in self.metricsResults.items():
            print(f"\n--- {metricName} ---")
            for metric, value in result.metrics.items():
                print(f"  {metric}: {value}")
                
        if self.summary:
            print(f"\n--- Summary ---")
            for key, value in self.summary.items():
                print(f"  {key}: {value}")


class EvaluationPipeline:
    """
    Pipeline for comprehensive model evaluation.
    """
    
    def __init__(
        self,
        metricsConfig: Optional[MetricsConfig] = None,
        vizConfig: Optional[VisualizationConfig] = None
    ):
        """
        Initialize evaluation pipeline.
        
        Args:
            metricsConfig: Metrics configuration
            vizConfig: Visualization configuration
        """
        self.metricsConfig = metricsConfig or MetricsConfig()
        self.vizConfig = vizConfig or VisualizationConfig()
        
        self._calculators: List[Tuple[str, BaseMetricsCalculator]] = []
        self._visualizers: List[Tuple[str, Any]] = []
        
    def addCalculator(self, name: str, calculatorType: str, **kwargs) -> "EvaluationPipeline":
        """Add a metrics calculator to the pipeline."""
        calculator = MetricsFactory.create(calculatorType, self.metricsConfig, **kwargs)
        self._calculators.append((name, calculator))
        return self
    
    def addVisualizer(self, name: str, visualizerType: str) -> "EvaluationPipeline":
        """Add a visualizer to the pipeline."""
        visualizer = VisualizerFactory.create(visualizerType, self.vizConfig)
        self._visualizers.append((name, visualizer))
        return self
    
    def evaluate(
        self,
        modelName: str,
        yTrue: np.ndarray,
        yPred: np.ndarray,
        yProba: Optional[np.ndarray] = None,
        labels: Optional[List[str]] = None
    ) -> EvaluationReport:
        """
        Run the evaluation pipeline.
        
        Args:
            modelName: Name of the model
            yTrue: True labels
            yPred: Predicted labels
            yProba: Predicted probabilities
            labels: Class labels
            
        Returns:
            Comprehensive evaluation report
        """
        logger.info(f"Evaluating model: {modelName}")
        
        metricsResults = {}
        visualizations = []
        
        # Run all calculators
        for name, calculator in self._calculators:
            logger.info(f"  Running calculator: {name}")
            try:
                result = calculator.calculate(yTrue, yPred, yProba)
                metricsResults[name] = result
            except Exception as e:
                logger.warning(f"  Calculator {name} failed: {e}")
                
        # Generate visualizations
        for name, visualizer in self._visualizers:
            logger.info(f"  Generating visualization: {name}")
            try:
                if name == "confusion_matrix" and "classification" in metricsResults:
                    cm = metricsResults["classification"].confusionMatrix
                    fig = visualizer.plot(cm, labels=labels, filename=f"{modelName}_confusion")
                    
                elif name == "roc" and "roc" in metricsResults:
                    curveData = metricsResults["roc"].metadata.get("curveData", {})
                    fig = visualizer.plot(
                        np.array(curveData.get("xValues", [])),
                        np.array(curveData.get("yValues", [])),
                        curveData.get("auc", 0),
                        filename=f"{modelName}_roc"
                    )
                    
                elif name == "bar" and "classification" in metricsResults:
                    fig = visualizer.plot(
                        metricsResults["classification"].metrics,
                        filename=f"{modelName}_metrics"
                    )
                    
            except Exception as e:
                logger.warning(f"  Visualizer {name} failed: {e}")
                
        # Create summary
        summary = {}
        if "classification" in metricsResults:
            summary = metricsResults["classification"].metrics
            
        return EvaluationReport(
            modelName=modelName,
            metricsResults=metricsResults,
            visualizations=visualizations,
            summary=summary,
            metadata={
                "nSamples": len(yTrue),
                "nClasses": len(np.unique(yTrue)),
                "hasProba": yProba is not None
            }
        )


class EvaluationService:
    """
    High-level service for model evaluation.
    
    Provides simplified interface for common evaluation operations.
    """
    
    def __init__(self):
        """Initialize evaluation service."""
        self._metricsFactory = MetricsFactory()
        self._vizFactory = VisualizerFactory()
        
    def quickEvaluate(
        self,
        yTrue: np.ndarray,
        yPred: np.ndarray,
        yProba: Optional[np.ndarray] = None
    ) -> MetricsResult:
        """
        Quick evaluation with default settings.
        
        Args:
            yTrue: True labels
            yPred: Predicted labels
            yProba: Predicted probabilities
            
        Returns:
            Classification metrics result
        """
        nClasses = len(np.unique(yTrue))
        
        if nClasses == 2:
            calculator = BinaryClassificationMetrics()
        else:
            calculator = MultiClassMetrics()
            
        return calculator.calculate(yTrue, yPred, yProba)
    
    def fullEvaluation(
        self,
        modelName: str,
        yTrue: np.ndarray,
        yPred: np.ndarray,
        yProba: Optional[np.ndarray] = None,
        labels: Optional[List[str]] = None,
        outputDir: str = "outputs/evaluation"
    ) -> EvaluationReport:
        """
        Full comprehensive evaluation.
        
        Args:
            modelName: Model name
            yTrue: True labels
            yPred: Predicted labels
            yProba: Predicted probabilities
            labels: Class labels
            outputDir: Output directory
            
        Returns:
            Full evaluation report
        """
        nClasses = len(np.unique(yTrue))
        
        pipeline = EvaluationPipeline(
            vizConfig=VisualizationConfig(outputDir=outputDir)
        )
        
        # Add appropriate calculators
        if nClasses == 2:
            pipeline.addCalculator("classification", "binary")
        else:
            pipeline.addCalculator("classification", "multiclass")
            
        if yProba is not None:
            pipeline.addCalculator("roc", "roc")
            pipeline.addCalculator("pr", "pr")
            pipeline.addCalculator("calibration", "calibration")
            
        # Add visualizers
        pipeline.addVisualizer("confusion_matrix", "confusion_matrix")
        pipeline.addVisualizer("bar", "bar")
        
        if yProba is not None:
            pipeline.addVisualizer("roc", "roc")
            
        report = pipeline.evaluate(modelName, yTrue, yPred, yProba, labels)
        
        # Save report
        reportPath = Path(outputDir) / f"{modelName}_report.json"
        report.save(reportPath)
        logger.info(f"Report saved to {reportPath}")
        
        return report
    
    def compareModels(
        self,
        modelResults: Dict[str, Dict[str, Any]],
        outputDir: str = "outputs/comparison"
    ) -> Dict[str, Any]:
        """
        Compare multiple models.
        
        Args:
            modelResults: Dictionary of model_name -> {yTrue, yPred, yProba}
            outputDir: Output directory
            
        Returns:
            Comparison results
        """
        modelsMetrics = {}
        
        for modelName, data in modelResults.items():
            result = self.quickEvaluate(
                data["yTrue"],
                data["yPred"],
                data.get("yProba")
            )
            modelsMetrics[modelName] = result.metrics
            
        # Create comparison visualizations
        vizConfig = VisualizationConfig(outputDir=outputDir)
        
        barViz = MetricsBarVisualizer(vizConfig)
        barViz.plotComparison(modelsMetrics, filename="model_comparison_bar")
        
        radarViz = MetricsRadarVisualizer(vizConfig)
        radarViz.plotComparison(modelsMetrics, filename="model_comparison_radar")
        
        heatmapViz = MetricsHeatmapVisualizer(vizConfig)
        heatmapViz.plot(modelsMetrics, filename="model_comparison_heatmap")
        
        # Find best model per metric
        bestModels = {}
        for metric in list(modelsMetrics.values())[0].keys():
            bestModel = max(modelsMetrics.keys(), key=lambda m: modelsMetrics[m].get(metric, 0))
            bestModels[metric] = {
                "model": bestModel,
                "score": modelsMetrics[bestModel][metric]
            }
            
        return {
            "modelsMetrics": modelsMetrics,
            "bestModels": bestModels,
            "ranking": self._rankModels(modelsMetrics)
        }
    
    def _rankModels(
        self,
        modelsMetrics: Dict[str, Dict[str, float]]
    ) -> List[Tuple[str, float]]:
        """Rank models by average performance."""
        avgScores = {}
        
        for model, metrics in modelsMetrics.items():
            # Average of common metrics
            scores = [v for k, v in metrics.items() 
                     if k in ["accuracy", "f1", "precision", "recall"]]
            avgScores[model] = np.mean(scores) if scores else 0
            
        return sorted(avgScores.items(), key=lambda x: x[1], reverse=True)
    
    def generateReport(
        self,
        modelName: str,
        metricsResult: MetricsResult,
        outputDir: str = "outputs/reports"
    ) -> str:
        """
        Generate a detailed text report.
        
        Args:
            modelName: Model name
            metricsResult: Metrics result
            outputDir: Output directory
            
        Returns:
            Path to generated report
        """
        outputPath = Path(outputDir)
        outputPath.mkdir(parents=True, exist_ok=True)
        
        reportPath = outputPath / f"{modelName}_detailed_report.txt"
        
        with open(reportPath, "w") as f:
            f.write("=" * 70 + "\n")
            f.write(f"EVALUATION REPORT: {modelName}\n")
            f.write("=" * 70 + "\n\n")
            
            # Metrics section
            f.write("PERFORMANCE METRICS\n")
            f.write("-" * 40 + "\n")
            for metric, value in metricsResult.metrics.items():
                f.write(f"  {metric:30s}: {value:.4f}\n")
                
            f.write("\n")
            
            # Confusion matrix section
            if metricsResult.confusionMatrix is not None:
                f.write("CONFUSION MATRIX\n")
                f.write("-" * 40 + "\n")
                cm = metricsResult.confusionMatrix
                f.write(str(cm) + "\n\n")
                
            # Per-class metrics
            if metricsResult.perClassMetrics:
                f.write("PER-CLASS METRICS\n")
                f.write("-" * 40 + "\n")
                for cls, metrics in metricsResult.perClassMetrics.items():
                    f.write(f"  Class {cls}:\n")
                    for metric, value in metrics.items():
                        f.write(f"    {metric}: {value}\n")
                        
        logger.info(f"Report generated: {reportPath}")
        return str(reportPath)


class InteractiveEvaluationCLI:
    """
    Interactive CLI for evaluation.
    """
    
    def __init__(self):
        """Initialize CLI."""
        self._service = EvaluationService()
        
    def configure(self) -> Dict[str, Any]:
        """
        Interactive configuration.
        
        Returns:
            Configuration dictionary
        """
        print("\n=== Evaluation Configuration ===\n")
        
        # Calculator selection
        print("Available calculators:")
        for i, calc in enumerate(MetricsFactory.listCalculators(), 1):
            print(f"  {i}. {calc}")
            
        calcIndices = input("\nSelect calculators (comma-separated, e.g., 1,2,3): ")
        calcIndices = [int(x.strip()) - 1 for x in calcIndices.split(",")]
        calculators = [MetricsFactory.listCalculators()[i] for i in calcIndices]
        
        # Visualizer selection
        print("\nAvailable visualizers:")
        for i, viz in enumerate(VisualizerFactory.listVisualizers(), 1):
            print(f"  {i}. {viz}")
            
        vizIndices = input("\nSelect visualizers (comma-separated, e.g., 1,2,3): ")
        vizIndices = [int(x.strip()) - 1 for x in vizIndices.split(",")]
        visualizers = [VisualizerFactory.listVisualizers()[i] for i in vizIndices]
        
        # Output directory
        outputDir = input("\nOutput directory (default: outputs/evaluation): ") or "outputs/evaluation"
        
        config = {
            "calculators": calculators,
            "visualizers": visualizers,
            "outputDir": outputDir
        }
        
        print(f"\n✓ Configuration: {config}")
        return config
