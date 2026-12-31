"""
XGBoost Model Module
=====================
XGBoost classifier implementation.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import logging
from dataclasses import dataclass, field

from ..baseEnsemble import BaseEnsembleModel, EnsembleConfig, EnsembleResult

logger = logging.getLogger(__name__)


@dataclass
class XGBoostConfig(EnsembleConfig):
    """Configuration for XGBoost."""
    
    booster: str = "gbtree"  # "gbtree", "gblinear", "dart"
    objective: str = "multi:softprob"  # "binary:logistic", "multi:softmax", "multi:softprob"
    evalMetric: str = "mlogloss"  # "logloss", "mlogloss", "auc", "aucpr"
    treeMethod: str = "auto"  # "auto", "exact", "approx", "hist", "gpu_hist"
    growPolicy: str = "depthwise"  # "depthwise", "lossguide"
    gamma: float = 0.0
    minChildWeight: float = 1.0
    maxDeltaStep: float = 0.0
    scalePosWeight: float = 1.0
    useLabelEncoder: bool = False
    earlyStoppingRounds: Optional[int] = 10


class XGBoostClassifier(BaseEnsembleModel):
    """
    XGBoost Classifier.
    
    Extreme Gradient Boosting with regularization.
    """
    
    def __init__(self, config: Optional[XGBoostConfig] = None):
        """
        Initialize XGBoost.
        
        Args:
            config: Model configuration
        """
        super().__init__(config or XGBoostConfig())
        self._evals_result = {}
        
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        validationData: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        featureNames: Optional[List[str]] = None
    ) -> "XGBoostClassifier":
        """
        Fit the XGBoost model.
        
        Args:
            X: Training features
            y: Training labels
            validationData: Optional validation data
            featureNames: Optional feature names
            
        Returns:
            Self
        """
        try:
            import xgboost as xgb
        except ImportError:
            raise ImportError("XGBoost not installed. Install with: pip install xgboost")
            
        config = self.config
        
        # Determine number of classes
        n_classes = len(np.unique(y))
        
        # Prepare objective
        if n_classes == 2:
            objective = "binary:logistic"
            eval_metric = "logloss"
        else:
            objective = config.objective
            eval_metric = config.evalMetric
            
        params = {
            "booster": config.booster,
            "objective": objective,
            "eval_metric": eval_metric,
            "tree_method": config.treeMethod,
            "grow_policy": config.growPolicy,
            "learning_rate": config.learningRate,
            "n_estimators": config.nEstimators,
            "max_depth": config.maxDepth or 6,
            "min_child_weight": config.minChildWeight,
            "gamma": config.gamma,
            "subsample": config.subsample,
            "colsample_bytree": config.colsampleBytree,
            "reg_alpha": config.regAlpha,
            "reg_lambda": config.regLambda,
            "max_delta_step": config.maxDeltaStep,
            "scale_pos_weight": config.scalePosWeight,
            "random_state": config.randomState,
            "n_jobs": config.nJobs,
            "verbosity": config.verbose
        }
        
        # Create classifier
        self._model = xgb.XGBClassifier(**params)
        
        # Prepare eval set
        eval_set = [(X, y)]
        if validationData is not None:
            eval_set.append(validationData)
            
        # Fit with early stopping
        self._model.fit(
            X, y,
            eval_set=eval_set,
            verbose=config.verbose > 0
        )
        
        self._isFitted = True
        self._featureNames = featureNames
        self._classes = self._model.classes_
        self._evals_result = self._model.evals_result()
        
        logger.info(f"Fitted XGBoost with {config.nEstimators} estimators")
        
        if hasattr(self._model, "best_iteration"):
            logger.info(f"Best iteration: {self._model.best_iteration}")
            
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
        return self._model.get_booster()
    
    def getEvalResults(self) -> Dict[str, Any]:
        """Get evaluation results during training."""
        return self._evals_result
    
    def plotImportance(self, maxNumFeatures: int = 20):
        """Plot feature importance."""
        try:
            import xgboost as xgb
            import matplotlib.pyplot as plt
            
            fig, ax = plt.subplots(figsize=(10, 8))
            xgb.plot_importance(
                self._model,
                max_num_features=maxNumFeatures,
                ax=ax,
                importance_type="gain"
            )
            plt.tight_layout()
            return fig
        except ImportError:
            logger.warning("matplotlib not installed")
            return None
    
    def getName(self) -> str:
        return "XGBoost"


class XGBoostRFClassifier(BaseEnsembleModel):
    """
    XGBoost Random Forest Classifier.
    
    Random Forest using XGBoost backend.
    """
    
    def __init__(self, config: Optional[XGBoostConfig] = None):
        """
        Initialize XGBoost Random Forest.
        
        Args:
            config: Model configuration
        """
        super().__init__(config or XGBoostConfig())
        
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        validationData: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        featureNames: Optional[List[str]] = None
    ) -> "XGBoostRFClassifier":
        """
        Fit the XGBoost Random Forest model.
        
        Args:
            X: Training features
            y: Training labels
            validationData: Optional validation data
            featureNames: Optional feature names
            
        Returns:
            Self
        """
        try:
            import xgboost as xgb
        except ImportError:
            raise ImportError("XGBoost not installed. Install with: pip install xgboost")
            
        config = self.config
        
        # Determine number of classes
        n_classes = len(np.unique(y))
        
        self._model = xgb.XGBRFClassifier(
            n_estimators=config.nEstimators,
            max_depth=config.maxDepth or 6,
            learning_rate=1.0,
            subsample=config.subsample,
            colsample_bynode=config.colsampleBytree,
            reg_alpha=config.regAlpha,
            reg_lambda=config.regLambda,
            random_state=config.randomState,
            n_jobs=config.nJobs,
            verbosity=config.verbose
        )
        
        self._model.fit(X, y)
        
        self._isFitted = True
        self._featureNames = featureNames
        self._classes = self._model.classes_
        
        logger.info(f"Fitted XGBoost Random Forest with {config.nEstimators} trees")
        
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
        return "XGBoostRF"
