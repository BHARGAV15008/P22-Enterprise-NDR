"""
CatBoost Model Module
======================
CatBoost classifier implementation.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import logging
from dataclasses import dataclass, field

from ..baseEnsemble import BaseEnsembleModel, EnsembleConfig, EnsembleResult

logger = logging.getLogger(__name__)


@dataclass
class CatBoostConfig(EnsembleConfig):
    """Configuration for CatBoost."""
    
    iterations: int = 1000
    depth: int = 6
    l2LeafReg: float = 3.0
    borderCount: int = 254
    baggingTemperature: float = 1.0
    rsm: float = 1.0  # Random subspace method (feature sampling)
    lossFunction: str = "MultiClass"
    evalMetric: Optional[str] = None
    catFeatures: Optional[List[int]] = None
    autoClassWeights: Optional[str] = "Balanced"  # "Balanced", "SqrtBalanced"
    useBestModel: bool = True
    earlyStoppingRounds: Optional[int] = 50
    taskType: str = "CPU"  # "CPU", "GPU"
    devices: Optional[str] = None  # GPU devices


class CatBoostClassifier(BaseEnsembleModel):
    """
    CatBoost Classifier.
    
    Gradient boosting with native categorical feature support.
    """
    
    def __init__(self, config: Optional[CatBoostConfig] = None):
        """
        Initialize CatBoost.
        
        Args:
            config: Model configuration
        """
        super().__init__(config or CatBoostConfig())
        self._evals_result = {}
        
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        validationData: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        featureNames: Optional[List[str]] = None,
        catFeatures: Optional[List[int]] = None
    ) -> "CatBoostClassifier":
        """
        Fit the CatBoost model.
        
        Args:
            X: Training features
            y: Training labels
            validationData: Optional validation data
            featureNames: Optional feature names
            catFeatures: Indices of categorical features
            
        Returns:
            Self
        """
        try:
            from catboost import CatBoostClassifier as CB
        except ImportError:
            raise ImportError("CatBoost not installed. Install with: pip install catboost")
            
        config = self.config
        
        # Determine number of classes
        n_classes = len(np.unique(y))
        
        # Prepare loss function
        if n_classes == 2:
            loss_function = "Logloss"
        else:
            loss_function = config.lossFunction
            
        params = {
            "iterations": config.iterations,
            "learning_rate": config.learningRate,
            "depth": config.depth,
            "l2_leaf_reg": config.l2LeafReg,
            "border_count": config.borderCount,
            "bagging_temperature": config.baggingTemperature,
            "rsm": config.rsm,
            "loss_function": loss_function,
            "eval_metric": config.evalMetric,
            "auto_class_weights": config.autoClassWeights,
            "use_best_model": config.useBestModel,
            "random_seed": config.randomState,
            "verbose": config.verbose,
            "thread_count": config.nJobs if config.nJobs > 0 else -1,
            "task_type": config.taskType
        }
        
        if config.devices:
            params["devices"] = config.devices
            
        # Create classifier
        self._model = CB(**params)
        
        # Prepare categorical features
        cat_features = catFeatures or config.catFeatures
        
        # Prepare eval set
        eval_set = None
        if validationData is not None:
            eval_set = validationData
            
        # Fit
        self._model.fit(
            X, y,
            eval_set=eval_set,
            cat_features=cat_features,
            early_stopping_rounds=config.earlyStoppingRounds,
            verbose=config.verbose > 0
        )
        
        self._isFitted = True
        self._featureNames = featureNames
        self._classes = self._model.classes_
        self._evals_result = self._model.get_evals_result() if hasattr(self._model, "get_evals_result") else {}
        
        logger.info(f"Fitted CatBoost with {config.iterations} iterations")
        
        if hasattr(self._model, "best_iteration_"):
            logger.info(f"Best iteration: {self._model.best_iteration_}")
            
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels."""
        if not self._isFitted:
            raise RuntimeError("Model not fitted")
        return self._model.predict(X).flatten()
    
    def predictProba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities."""
        if not self._isFitted:
            raise RuntimeError("Model not fitted")
        return self._model.predict_proba(X)
    
    def getEvalResults(self) -> Dict[str, Any]:
        """Get evaluation results during training."""
        return self._evals_result
    
    def getPooledFeatureImportances(self, importanceType: str = "FeatureImportance") -> np.ndarray:
        """
        Get feature importances.
        
        Args:
            importanceType: "FeatureImportance", "ShapValues", "PredictionValuesChange"
        """
        if not self._isFitted:
            return None
        return self._model.get_feature_importance(type=importanceType)
    
    def plotImportance(self, maxNumFeatures: int = 20):
        """Plot feature importance."""
        try:
            import matplotlib.pyplot as plt
            
            importances = self.getPooledFeatureImportances()
            
            if self._featureNames is not None:
                feature_names = self._featureNames
            else:
                feature_names = [f"feature_{i}" for i in range(len(importances))]
                
            # Sort by importance
            indices = np.argsort(importances)[::-1][:maxNumFeatures]
            
            fig, ax = plt.subplots(figsize=(10, 8))
            ax.barh(range(len(indices)), importances[indices])
            ax.set_yticks(range(len(indices)))
            ax.set_yticklabels([feature_names[i] for i in indices])
            ax.invert_yaxis()
            ax.set_xlabel("Importance")
            ax.set_title("Feature Importance")
            plt.tight_layout()
            
            return fig
        except ImportError:
            logger.warning("matplotlib not installed")
            return None
    
    def saveModel(self, path: str, format: str = "cbm") -> None:
        """
        Save model in CatBoost format.
        
        Args:
            path: Save path
            format: "cbm", "json", "onnx", "cpp"
        """
        if self._model is not None:
            self._model.save_model(path, format=format)
            logger.info(f"Saved CatBoost model to {path}")
    
    def loadModel(self, path: str) -> "CatBoostClassifier":
        """
        Load model from CatBoost format.
        
        Args:
            path: Load path
            
        Returns:
            Self
        """
        try:
            from catboost import CatBoostClassifier as CB
        except ImportError:
            raise ImportError("CatBoost not installed")
            
        self._model = CB()
        self._model.load_model(path)
        self._isFitted = True
        self._classes = self._model.classes_
        
        logger.info(f"Loaded CatBoost model from {path}")
        return self
    
    def getName(self) -> str:
        return "CatBoost"
