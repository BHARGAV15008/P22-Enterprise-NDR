"""
Base Ensemble Model Module
===========================
Base classes for ensemble model architectures.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
import pickle
import json

logger = logging.getLogger(__name__)


@dataclass
class EnsembleConfig:
    """Configuration for ensemble models."""
    
    nEstimators: int = 100
    maxDepth: Optional[int] = None
    minSamplesSplit: int = 2
    minSamplesLeaf: int = 1
    maxFeatures: Union[str, int, float] = "sqrt"
    bootstrap: bool = True
    randomState: int = 42
    nJobs: int = -1
    verbose: int = 0
    classWeight: Optional[Union[str, Dict]] = "balanced"
    
    # Model-specific
    learningRate: float = 0.1
    subsample: float = 0.8
    colsampleBytree: float = 0.8
    regAlpha: float = 0.0
    regLambda: float = 1.0
    numLeaves: int = 31


@dataclass
class EnsembleResult:
    """Result from ensemble model operations."""
    
    predictions: np.ndarray
    probabilities: Optional[np.ndarray] = None
    featureImportances: Optional[np.ndarray] = None
    metrics: Optional[Dict[str, float]] = None


class BaseEnsembleModel(ABC):
    """
    Abstract base class for ensemble models.
    
    Provides common interface for all ensemble classifiers.
    """
    
    def __init__(self, config: Optional[EnsembleConfig] = None):
        """
        Initialize base ensemble model.
        
        Args:
            config: Model configuration
        """
        self.config = config or EnsembleConfig()
        self._model = None
        self._isFitted = False
        self._featureNames: Optional[List[str]] = None
        self._classes: Optional[np.ndarray] = None
        
    @abstractmethod
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        validationData: Optional[Tuple[np.ndarray, np.ndarray]] = None
    ) -> "BaseEnsembleModel":
        """
        Fit the model.
        
        Args:
            X: Training features
            y: Training labels
            validationData: Optional validation data
            
        Returns:
            Self
        """
        pass
    
    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class labels.
        
        Args:
            X: Features
            
        Returns:
            Predicted labels
        """
        pass
    
    @abstractmethod
    def predictProba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities.
        
        Args:
            X: Features
            
        Returns:
            Predicted probabilities
        """
        pass
    
    def getFeatureImportances(self) -> Optional[np.ndarray]:
        """Get feature importances."""
        if self._model is None:
            return None
        return getattr(self._model, "feature_importances_", None)
    
    def getFeatureImportanceDict(self) -> Dict[str, float]:
        """Get feature importances as dictionary."""
        importances = self.getFeatureImportances()
        
        if importances is None:
            return {}
            
        if self._featureNames is not None:
            return dict(zip(self._featureNames, importances))
        else:
            return {f"feature_{i}": imp for i, imp in enumerate(importances)}
    
    def getTopFeatures(self, n: int = 20) -> List[Tuple[str, float]]:
        """Get top n important features."""
        importance_dict = self.getFeatureImportanceDict()
        sorted_features = sorted(
            importance_dict.items(),
            key=lambda x: x[1],
            reverse=True
        )
        return sorted_features[:n]
    
    def save(self, path: Union[str, Path]) -> None:
        """
        Save model to file.
        
        Args:
            path: Save path
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, "wb") as f:
            pickle.dump({
                "model": self._model,
                "config": self.config,
                "featureNames": self._featureNames,
                "classes": self._classes,
                "isFitted": self._isFitted
            }, f)
            
        logger.info(f"Saved model to {path}")
    
    def load(self, path: Union[str, Path]) -> "BaseEnsembleModel":
        """
        Load model from file.
        
        Args:
            path: Load path
            
        Returns:
            Self
        """
        path = Path(path)
        
        with open(path, "rb") as f:
            data = pickle.load(f)
            
        self._model = data["model"]
        self.config = data["config"]
        self._featureNames = data["featureNames"]
        self._classes = data["classes"]
        self._isFitted = data["isFitted"]
        
        logger.info(f"Loaded model from {path}")
        return self
    
    def getParams(self) -> Dict[str, Any]:
        """Get model parameters."""
        if self._model is None:
            return {}
        return self._model.get_params()
    
    def setParams(self, **params) -> "BaseEnsembleModel":
        """Set model parameters."""
        if self._model is not None:
            self._model.set_params(**params)
        return self
    
    @abstractmethod
    def getName(self) -> str:
        """Get model name."""
        pass
    
    def __repr__(self) -> str:
        return f"{self.getName()}(fitted={self._isFitted})"
