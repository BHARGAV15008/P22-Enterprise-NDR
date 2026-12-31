"""
Random Forest Model Module
===========================
Random Forest classifier implementations.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import logging
from dataclasses import dataclass, field

from ..baseEnsemble import BaseEnsembleModel, EnsembleConfig, EnsembleResult

logger = logging.getLogger(__name__)


@dataclass
class RandomForestConfig(EnsembleConfig):
    """Configuration for Random Forest."""
    
    criterion: str = "gini"  # "gini", "entropy", "log_loss"
    maxSamplesPerTree: Optional[float] = None
    oobScore: bool = True
    warmStart: bool = False
    ccpAlpha: float = 0.0


class RandomForestClassifier(BaseEnsembleModel):
    """
    Random Forest Classifier.
    
    Ensemble of decision trees with bagging and random feature selection.
    """
    
    def __init__(self, config: Optional[RandomForestConfig] = None):
        """
        Initialize Random Forest.
        
        Args:
            config: Model configuration
        """
        super().__init__(config or RandomForestConfig())
        
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        validationData: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        featureNames: Optional[List[str]] = None
    ) -> "RandomForestClassifier":
        """
        Fit the Random Forest model.
        
        Args:
            X: Training features
            y: Training labels
            validationData: Optional validation data
            featureNames: Optional feature names
            
        Returns:
            Self
        """
        from sklearn.ensemble import RandomForestClassifier as SKRandomForest
        
        config = self.config
        
        self._model = SKRandomForest(
            n_estimators=config.nEstimators,
            criterion=config.criterion,
            max_depth=config.maxDepth,
            min_samples_split=config.minSamplesSplit,
            min_samples_leaf=config.minSamplesLeaf,
            max_features=config.maxFeatures,
            max_samples=config.maxSamplesPerTree,
            bootstrap=config.bootstrap,
            oob_score=config.oobScore if config.bootstrap else False,
            n_jobs=config.nJobs,
            random_state=config.randomState,
            verbose=config.verbose,
            warm_start=config.warmStart,
            class_weight=config.classWeight,
            ccp_alpha=config.ccpAlpha
        )
        
        self._model.fit(X, y)
        self._isFitted = True
        self._featureNames = featureNames
        self._classes = self._model.classes_
        
        logger.info(f"Fitted Random Forest with {config.nEstimators} trees")
        
        if config.bootstrap and config.oobScore:
            logger.info(f"OOB Score: {self._model.oob_score_:.4f}")
            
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
    
    def getOobScore(self) -> Optional[float]:
        """Get out-of-bag score."""
        if self._model is None:
            return None
        return getattr(self._model, "oob_score_", None)
    
    def getName(self) -> str:
        return "RandomForest"


class ExtraTreesClassifier(BaseEnsembleModel):
    """
    Extra Trees Classifier.
    
    Extremely randomized trees with random splits.
    """
    
    def __init__(self, config: Optional[RandomForestConfig] = None):
        """
        Initialize Extra Trees.
        
        Args:
            config: Model configuration
        """
        super().__init__(config or RandomForestConfig())
        
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        validationData: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        featureNames: Optional[List[str]] = None
    ) -> "ExtraTreesClassifier":
        """
        Fit the Extra Trees model.
        
        Args:
            X: Training features
            y: Training labels
            validationData: Optional validation data
            featureNames: Optional feature names
            
        Returns:
            Self
        """
        from sklearn.ensemble import ExtraTreesClassifier as SKExtraTrees
        
        config = self.config
        
        self._model = SKExtraTrees(
            n_estimators=config.nEstimators,
            criterion=config.criterion,
            max_depth=config.maxDepth,
            min_samples_split=config.minSamplesSplit,
            min_samples_leaf=config.minSamplesLeaf,
            max_features=config.maxFeatures,
            bootstrap=config.bootstrap,
            oob_score=config.oobScore if config.bootstrap else False,
            n_jobs=config.nJobs,
            random_state=config.randomState,
            verbose=config.verbose,
            warm_start=config.warmStart,
            class_weight=config.classWeight,
            ccp_alpha=config.ccpAlpha
        )
        
        self._model.fit(X, y)
        self._isFitted = True
        self._featureNames = featureNames
        self._classes = self._model.classes_
        
        logger.info(f"Fitted Extra Trees with {config.nEstimators} trees")
        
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
        return "ExtraTrees"


class BalancedRandomForest(BaseEnsembleModel):
    """
    Balanced Random Forest.
    
    Random Forest with balanced class sampling per tree.
    """
    
    def __init__(self, config: Optional[RandomForestConfig] = None):
        """
        Initialize Balanced Random Forest.
        
        Args:
            config: Model configuration
        """
        super().__init__(config or RandomForestConfig())
        
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        validationData: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        featureNames: Optional[List[str]] = None
    ) -> "BalancedRandomForest":
        """
        Fit the Balanced Random Forest model.
        
        Args:
            X: Training features
            y: Training labels
            validationData: Optional validation data
            featureNames: Optional feature names
            
        Returns:
            Self
        """
        try:
            from imblearn.ensemble import BalancedRandomForestClassifier as BRF
            
            config = self.config
            
            self._model = BRF(
                n_estimators=config.nEstimators,
                criterion=config.criterion,
                max_depth=config.maxDepth,
                min_samples_split=config.minSamplesSplit,
                min_samples_leaf=config.minSamplesLeaf,
                max_features=config.maxFeatures,
                bootstrap=config.bootstrap,
                oob_score=config.oobScore if config.bootstrap else False,
                n_jobs=config.nJobs,
                random_state=config.randomState,
                verbose=config.verbose,
                warm_start=config.warmStart,
                class_weight=config.classWeight,
                sampling_strategy="auto"
            )
            
            self._model.fit(X, y)
            self._isFitted = True
            self._featureNames = featureNames
            self._classes = self._model.classes_
            
            logger.info(f"Fitted Balanced Random Forest with {config.nEstimators} trees")
            
        except ImportError:
            logger.warning("imbalanced-learn not installed. Using regular Random Forest with class_weight='balanced'")
            rf = RandomForestClassifier(self.config)
            rf.fit(X, y, validationData, featureNames)
            self._model = rf._model
            self._isFitted = rf._isFitted
            self._featureNames = rf._featureNames
            self._classes = rf._classes
            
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
        return "BalancedRandomForest"
