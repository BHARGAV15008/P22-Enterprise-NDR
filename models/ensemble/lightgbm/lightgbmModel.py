"""
LightGBM Model Module
======================
LightGBM classifier implementation.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import logging
from dataclasses import dataclass, field

from ..baseEnsemble import BaseEnsembleModel, EnsembleConfig, EnsembleResult

logger = logging.getLogger(__name__)


@dataclass
class LightGBMConfig(EnsembleConfig):
    """Configuration for LightGBM."""
    
    boostingType: str = "gbdt"  # "gbdt", "dart", "goss", "rf"
    objective: str = "multiclass"  # "binary", "multiclass", "multiclassova"
    metric: str = "multi_logloss"  # "binary_logloss", "multi_logloss", "auc"
    numLeaves: int = 31
    minDataInLeaf: int = 20
    maxBin: int = 255
    featureFraction: float = 0.8
    baggingFraction: float = 0.8
    baggingFreq: int = 5
    lambdaL1: float = 0.0
    lambdaL2: float = 0.0
    minGainToSplit: float = 0.0
    isUnbalance: bool = False
    earlyStoppingRounds: Optional[int] = 10
    catFeatures: Optional[List[int]] = None


class LightGBMClassifier(BaseEnsembleModel):
    """
    LightGBM Classifier.
    
    Light Gradient Boosting Machine with leaf-wise growth.
    """
    
    def __init__(self, config: Optional[LightGBMConfig] = None):
        """
        Initialize LightGBM.
        
        Args:
            config: Model configuration
        """
        super().__init__(config or LightGBMConfig())
        self._evals_result = {}
        
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        validationData: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        featureNames: Optional[List[str]] = None
    ) -> "LightGBMClassifier":
        """
        Fit the LightGBM model.
        
        Args:
            X: Training features
            y: Training labels
            validationData: Optional validation data
            featureNames: Optional feature names
            
        Returns:
            Self
        """
        try:
            import lightgbm as lgb
        except ImportError:
            raise ImportError("LightGBM not installed. Install with: pip install lightgbm")
            
        config = self.config
        
        # Determine number of classes
        n_classes = len(np.unique(y))
        
        # Prepare objective
        if n_classes == 2:
            objective = "binary"
            metric = "binary_logloss"
        else:
            objective = config.objective
            metric = config.metric
            
        params = {
            "boosting_type": config.boostingType,
            "objective": objective,
            "metric": metric,
            "num_class": n_classes if n_classes > 2 else 1,
            "learning_rate": config.learningRate,
            "n_estimators": config.nEstimators,
            "num_leaves": config.numLeaves,
            "max_depth": config.maxDepth or -1,
            "min_data_in_leaf": config.minDataInLeaf,
            "max_bin": config.maxBin,
            "feature_fraction": config.featureFraction,
            "bagging_fraction": config.baggingFraction,
            "bagging_freq": config.baggingFreq,
            "lambda_l1": config.lambdaL1,
            "lambda_l2": config.lambdaL2,
            "min_gain_to_split": config.minGainToSplit,
            "is_unbalance": config.isUnbalance,
            "random_state": config.randomState,
            "n_jobs": config.nJobs,
            "verbose": -1 if config.verbose == 0 else config.verbose
        }
        
        # Apply class weights if specified
        if config.classWeight == "balanced":
            params["is_unbalance"] = True
            
        # Create classifier
        self._model = lgb.LGBMClassifier(**params)
        
        # Prepare callbacks
        callbacks = []
        if config.earlyStoppingRounds:
            callbacks.append(lgb.early_stopping(config.earlyStoppingRounds))
        if config.verbose:
            callbacks.append(lgb.log_evaluation(period=10))
            
        # Prepare eval set
        eval_set = [(X, y)]
        eval_names = ["training"]
        if validationData is not None:
            eval_set.append(validationData)
            eval_names.append("validation")
            
        # Fit
        self._model.fit(
            X, y,
            eval_set=eval_set,
            eval_names=eval_names,
            callbacks=callbacks if callbacks else None,
            categorical_feature=config.catFeatures
        )
        
        self._isFitted = True
        self._featureNames = featureNames
        self._classes = self._model.classes_
        self._evals_result = self._model.evals_result_
        
        logger.info(f"Fitted LightGBM with {config.nEstimators} estimators")
        
        if hasattr(self._model, "best_iteration_"):
            logger.info(f"Best iteration: {self._model.best_iteration_}")
            
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels."""
        if not self._isFitted:
            raise RuntimeError("Model not fitted")
        return self._model.predict(X)
    
    def predictProba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities."""
        if not self._isFitted:
            raise RuntimeError("Model not fitted")
        return self._model.predict_proba(X)
    
    def getBooster(self):
        """Get the underlying booster."""
        if self._model is None:
            return None
        return self._model.booster_
    
    def getEvalResults(self) -> Dict[str, Any]:
        """Get evaluation results during training."""
        return self._evals_result
    
    def plotImportance(self, maxNumFeatures: int = 20, importanceType: str = "gain"):
        """
        Plot feature importance.
        
        Args:
            maxNumFeatures: Maximum features to show
            importanceType: "gain", "split"
        """
        try:
            import lightgbm as lgb
            import matplotlib.pyplot as plt
            
            fig, ax = plt.subplots(figsize=(10, 8))
            lgb.plot_importance(
                self._model,
                max_num_features=maxNumFeatures,
                importance_type=importanceType,
                ax=ax
            )
            plt.tight_layout()
            return fig
        except ImportError:
            logger.warning("matplotlib not installed")
            return None
    
    def getName(self) -> str:
        return "LightGBM"


class LightGBMRFClassifier(BaseEnsembleModel):
    """
    LightGBM Random Forest Classifier.
    
    Random Forest using LightGBM backend.
    """
    
    def __init__(self, config: Optional[LightGBMConfig] = None):
        """
        Initialize LightGBM Random Forest.
        
        Args:
            config: Model configuration
        """
        config = config or LightGBMConfig()
        config.boostingType = "rf"
        config.baggingFreq = 1
        super().__init__(config)
        
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        validationData: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        featureNames: Optional[List[str]] = None
    ) -> "LightGBMRFClassifier":
        """
        Fit the LightGBM Random Forest model.
        
        Args:
            X: Training features
            y: Training labels
            validationData: Optional validation data
            featureNames: Optional feature names
            
        Returns:
            Self
        """
        try:
            import lightgbm as lgb
        except ImportError:
            raise ImportError("LightGBM not installed. Install with: pip install lightgbm")
            
        config = self.config
        
        n_classes = len(np.unique(y))
        
        params = {
            "boosting_type": "rf",
            "objective": "binary" if n_classes == 2 else "multiclass",
            "num_class": n_classes if n_classes > 2 else 1,
            "learning_rate": 1.0,
            "n_estimators": config.nEstimators,
            "num_leaves": config.numLeaves,
            "max_depth": config.maxDepth or -1,
            "feature_fraction": config.featureFraction,
            "bagging_fraction": config.baggingFraction,
            "bagging_freq": 1,
            "random_state": config.randomState,
            "n_jobs": config.nJobs,
            "verbose": -1
        }
        
        self._model = lgb.LGBMClassifier(**params)
        self._model.fit(X, y)
        
        self._isFitted = True
        self._featureNames = featureNames
        self._classes = self._model.classes_
        
        logger.info(f"Fitted LightGBM RF with {config.nEstimators} trees")
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels."""
        if not self._isFitted:
            raise RuntimeError("Model not fitted")
        return self._model.predict(X)
    
    def predictProba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities."""
        if not self._isFitted:
            raise RuntimeError("Model not fitted")
        return self._model.predict_proba(X)
    
    def getName(self) -> str:
        return "LightGBMRF"
