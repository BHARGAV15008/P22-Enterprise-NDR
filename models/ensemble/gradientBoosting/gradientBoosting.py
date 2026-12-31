"""
Gradient Boosting Model Module
================================
Gradient Boosting classifier implementations.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import logging
from dataclasses import dataclass, field

from ..baseEnsemble import BaseEnsembleModel, EnsembleConfig, EnsembleResult

logger = logging.getLogger(__name__)


@dataclass
class GradientBoostingConfig(EnsembleConfig):
    """Configuration for Gradient Boosting."""
    
    loss: str = "log_loss"  # "log_loss", "exponential"
    criterion: str = "friedman_mse"
    subsampleRatio: float = 0.8
    maxLeafNodes: Optional[int] = None
    minImpurityDecrease: float = 0.0
    validationFraction: float = 0.1
    nIterNoChange: Optional[int] = 10
    tol: float = 1e-4
    ccpAlpha: float = 0.0


class GradientBoostingClassifier(BaseEnsembleModel):
    """
    Gradient Boosting Classifier.
    
    Builds sequential trees that correct previous errors.
    """
    
    def __init__(self, config: Optional[GradientBoostingConfig] = None):
        """
        Initialize Gradient Boosting.
        
        Args:
            config: Model configuration
        """
        super().__init__(config or GradientBoostingConfig())
        
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        validationData: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        featureNames: Optional[List[str]] = None
    ) -> "GradientBoostingClassifier":
        """
        Fit the Gradient Boosting model.
        
        Args:
            X: Training features
            y: Training labels
            validationData: Optional validation data
            featureNames: Optional feature names
            
        Returns:
            Self
        """
        from sklearn.ensemble import GradientBoostingClassifier as SKGB
        
        config = self.config
        
        self._model = SKGB(
            loss=config.loss,
            learning_rate=config.learningRate,
            n_estimators=config.nEstimators,
            subsample=config.subsampleRatio,
            criterion=config.criterion,
            min_samples_split=config.minSamplesSplit,
            min_samples_leaf=config.minSamplesLeaf,
            max_depth=config.maxDepth,
            min_impurity_decrease=config.minImpurityDecrease,
            max_features=config.maxFeatures,
            max_leaf_nodes=config.maxLeafNodes,
            validation_fraction=config.validationFraction,
            n_iter_no_change=config.nIterNoChange,
            tol=config.tol,
            ccp_alpha=config.ccpAlpha,
            random_state=config.randomState,
            verbose=config.verbose
        )
        
        self._model.fit(X, y)
        self._isFitted = True
        self._featureNames = featureNames
        self._classes = self._model.classes_
        
        logger.info(f"Fitted Gradient Boosting with {config.nEstimators} estimators")
        
        if config.nIterNoChange is not None:
            logger.info(f"Best iteration: {self._model.n_estimators_}")
            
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
    
    def stagedPredict(self, X: np.ndarray) -> np.ndarray:
        """Predict class at each stage."""
        if not self._isFitted:
            raise RuntimeError("Model not fitted")
        return list(self._model.staged_predict(X))
    
    def stagedPredictProba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities at each stage."""
        if not self._isFitted:
            raise RuntimeError("Model not fitted")
        return list(self._model.staged_predict_proba(X))
    
    def getName(self) -> str:
        return "GradientBoosting"


class HistGradientBoostingClassifier(BaseEnsembleModel):
    """
    Histogram-based Gradient Boosting Classifier.
    
    Faster gradient boosting using histogram binning.
    """
    
    def __init__(self, config: Optional[GradientBoostingConfig] = None):
        """
        Initialize Histogram Gradient Boosting.
        
        Args:
            config: Model configuration
        """
        super().__init__(config or GradientBoostingConfig())
        
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        validationData: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        featureNames: Optional[List[str]] = None
    ) -> "HistGradientBoostingClassifier":
        """
        Fit the Histogram Gradient Boosting model.
        
        Args:
            X: Training features
            y: Training labels
            validationData: Optional validation data
            featureNames: Optional feature names
            
        Returns:
            Self
        """
        from sklearn.ensemble import HistGradientBoostingClassifier as HistGB
        
        config = self.config
        
        self._model = HistGB(
            loss="log_loss",
            learning_rate=config.learningRate,
            max_iter=config.nEstimators,
            max_depth=config.maxDepth,
            min_samples_leaf=config.minSamplesLeaf,
            max_leaf_nodes=config.maxLeafNodes,
            l2_regularization=config.regLambda,
            validation_fraction=config.validationFraction,
            n_iter_no_change=config.nIterNoChange,
            tol=config.tol,
            random_state=config.randomState,
            verbose=config.verbose,
            class_weight=config.classWeight
        )
        
        self._model.fit(X, y)
        self._isFitted = True
        self._featureNames = featureNames
        self._classes = self._model.classes_
        
        logger.info(f"Fitted HistGradientBoosting with {self._model.n_iter_} iterations")
        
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
        return "HistGradientBoosting"


class AdaBoostClassifier(BaseEnsembleModel):
    """
    AdaBoost Classifier.
    
    Adaptive Boosting with decision tree base estimators.
    """
    
    def __init__(self, config: Optional[GradientBoostingConfig] = None):
        """
        Initialize AdaBoost.
        
        Args:
            config: Model configuration
        """
        super().__init__(config or GradientBoostingConfig())
        
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        validationData: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        featureNames: Optional[List[str]] = None
    ) -> "AdaBoostClassifier":
        """
        Fit the AdaBoost model.
        
        Args:
            X: Training features
            y: Training labels
            validationData: Optional validation data
            featureNames: Optional feature names
            
        Returns:
            Self
        """
        from sklearn.ensemble import AdaBoostClassifier as SKAdaBoost
        from sklearn.tree import DecisionTreeClassifier
        
        config = self.config
        
        # Base estimator
        base_estimator = DecisionTreeClassifier(
            max_depth=config.maxDepth or 3,
            min_samples_split=config.minSamplesSplit,
            min_samples_leaf=config.minSamplesLeaf,
            random_state=config.randomState
        )
        
        self._model = SKAdaBoost(
            estimator=base_estimator,
            n_estimators=config.nEstimators,
            learning_rate=config.learningRate,
            algorithm="SAMME",
            random_state=config.randomState
        )
        
        self._model.fit(X, y)
        self._isFitted = True
        self._featureNames = featureNames
        self._classes = self._model.classes_
        
        logger.info(f"Fitted AdaBoost with {config.nEstimators} estimators")
        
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
    
    def stagedPredict(self, X: np.ndarray) -> List[np.ndarray]:
        """Predict class at each stage."""
        if not self._isFitted:
            raise RuntimeError("Model not fitted")
        return list(self._model.staged_predict(X))
    
    def getName(self) -> str:
        return "AdaBoost"
