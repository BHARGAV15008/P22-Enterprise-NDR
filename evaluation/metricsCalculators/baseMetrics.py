"""
Base Metrics Module
====================
Base classes for evaluation metrics.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
import json

logger = logging.getLogger(__name__)


@dataclass
class MetricsConfig:
    """Configuration for metrics calculation."""
    
    # Classification metrics
    average: str = "weighted"  # 'micro', 'macro', 'weighted', 'binary'
    multiClass: str = "ovr"  # 'ovr', 'ovo' for ROC AUC
    
    # Thresholds
    thresholds: Optional[List[float]] = None
    
    # Rounding
    roundDigits: int = 4
    
    # Labels
    labels: Optional[List[Any]] = None
    posLabel: Any = 1
    
    # Output
    outputFormat: str = "dict"  # 'dict', 'dataframe', 'json'


@dataclass
class MetricsResult:
    """Result container for metrics."""
    
    metrics: Dict[str, float]
    confusionMatrix: Optional[np.ndarray] = None
    classificationReport: Optional[Dict[str, Dict[str, float]]] = None
    perClassMetrics: Optional[Dict[str, Dict[str, float]]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def summary(self) -> str:
        """Get summary string."""
        lines = ["=== Metrics Summary ==="]
        for metric, value in self.metrics.items():
            lines.append(f"{metric}: {value:.4f}")
        return "\n".join(lines)
    
    def toDict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        result = {
            "metrics": self.metrics,
            "metadata": self.metadata
        }
        
        if self.confusionMatrix is not None:
            result["confusionMatrix"] = self.confusionMatrix.tolist()
            
        if self.classificationReport is not None:
            result["classificationReport"] = self.classificationReport
            
        if self.perClassMetrics is not None:
            result["perClassMetrics"] = self.perClassMetrics
            
        return result
    
    def save(self, path: Union[str, Path]) -> None:
        """Save results to file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, "w") as f:
            json.dump(self.toDict(), f, indent=2)
    
    @classmethod
    def load(cls, path: Union[str, Path]) -> "MetricsResult":
        """Load results from file."""
        with open(path, "r") as f:
            data = json.load(f)
            
        confMatrix = None
        if "confusionMatrix" in data:
            confMatrix = np.array(data["confusionMatrix"])
            
        return cls(
            metrics=data["metrics"],
            confusionMatrix=confMatrix,
            classificationReport=data.get("classificationReport"),
            perClassMetrics=data.get("perClassMetrics"),
            metadata=data.get("metadata", {})
        )


class BaseMetricsCalculator(ABC):
    """
    Abstract base class for metrics calculators.
    """
    
    def __init__(self, config: Optional[MetricsConfig] = None):
        """
        Initialize metrics calculator.
        
        Args:
            config: Metrics configuration
        """
        self.config = config or MetricsConfig()
        
    @abstractmethod
    def calculate(
        self,
        yTrue: np.ndarray,
        yPred: np.ndarray,
        yProba: Optional[np.ndarray] = None
    ) -> MetricsResult:
        """
        Calculate metrics.
        
        Args:
            yTrue: True labels
            yPred: Predicted labels
            yProba: Predicted probabilities
            
        Returns:
            Metrics result
        """
        pass
    
    @abstractmethod
    def getName(self) -> str:
        """Get calculator name."""
        pass
    
    def _round(self, value: float) -> float:
        """Round value to configured digits."""
        return round(value, self.config.roundDigits)
