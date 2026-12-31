"""
Cross-Validation Module
========================
Cross-validation strategies for model evaluation.
"""

from typing import Any, Dict, List, Optional, Tuple, Callable, Union, Generator
import numpy as np
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
import json

logger = logging.getLogger(__name__)


@dataclass
class CVConfig:
    """Configuration for cross-validation."""
    
    nFolds: int = 5
    shuffle: bool = True
    randomState: int = 42
    stratified: bool = True
    
    # Repeated CV
    nRepeats: int = 1
    
    # Metrics
    metrics: List[str] = field(default_factory=lambda: ["accuracy", "f1_weighted", "precision_weighted", "recall_weighted"])
    
    # Output
    returnTrainScore: bool = True
    returnEstimator: bool = False


@dataclass 
class CVResult:
    """Result from cross-validation."""
    
    testScores: Dict[str, List[float]]
    trainScores: Optional[Dict[str, List[float]]] = None
    meanTestScores: Dict[str, float] = field(default_factory=dict)
    stdTestScores: Dict[str, float] = field(default_factory=dict)
    foldResults: List[Dict[str, Any]] = field(default_factory=list)
    estimators: Optional[List[Any]] = None
    cvType: str = "stratified_kfold"
    totalTime: float = 0.0
    
    def summary(self) -> Dict[str, str]:
        """Get summary of results."""
        summary = {}
        for metric in self.meanTestScores:
            mean = self.meanTestScores[metric]
            std = self.stdTestScores.get(metric, 0)
            summary[metric] = f"{mean:.4f} ± {std:.4f}"
        return summary
    
    def toDict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "testScores": self.testScores,
            "trainScores": self.trainScores,
            "meanTestScores": self.meanTestScores,
            "stdTestScores": self.stdTestScores,
            "foldResults": self.foldResults,
            "cvType": self.cvType,
            "totalTime": self.totalTime
        }
    
    def save(self, path: Union[str, Path]) -> None:
        """Save results to file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, "w") as f:
            json.dump(self.toDict(), f, indent=2)


class BaseCrossValidator(ABC):
    """
    Abstract base class for cross-validators.
    """
    
    def __init__(self, config: Optional[CVConfig] = None):
        """
        Initialize cross-validator.
        
        Args:
            config: CV configuration
        """
        self.config = config or CVConfig()
        
    @abstractmethod
    def split(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
        groups: Optional[np.ndarray] = None
    ) -> Generator[Tuple[np.ndarray, np.ndarray], None, None]:
        """
        Generate train/test indices.
        
        Args:
            X: Features
            y: Labels
            groups: Group labels
            
        Yields:
            Train and test indices
        """
        pass
    
    @abstractmethod
    def crossValidate(
        self,
        model: Any,
        X: np.ndarray,
        y: np.ndarray,
        **kwargs
    ) -> CVResult:
        """
        Perform cross-validation.
        
        Args:
            model: Model to evaluate
            X: Features
            y: Labels
            **kwargs: Additional arguments
            
        Returns:
            Cross-validation results
        """
        pass
    
    @abstractmethod
    def getName(self) -> str:
        """Get validator name."""
        pass


class StratifiedKFold(BaseCrossValidator):
    """
    Stratified K-Fold cross-validator.
    
    Preserves class distribution in each fold.
    """
    
    def split(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
        groups: Optional[np.ndarray] = None
    ) -> Generator[Tuple[np.ndarray, np.ndarray], None, None]:
        """Generate stratified splits."""
        from sklearn.model_selection import StratifiedKFold as SKFold
        
        skf = SKFold(
            n_splits=self.config.nFolds,
            shuffle=self.config.shuffle,
            random_state=self.config.randomState
        )
        
        for trainIdx, testIdx in skf.split(X, y):
            yield trainIdx, testIdx
            
    def crossValidate(
        self,
        model: Any,
        X: np.ndarray,
        y: np.ndarray,
        **kwargs
    ) -> CVResult:
        """Perform stratified k-fold cross-validation."""
        from sklearn.model_selection import cross_validate
        import time
        
        startTime = time.time()
        
        cv = self._getCVSplitter()
        
        results = cross_validate(
            model, X, y,
            cv=cv,
            scoring=self.config.metrics,
            return_train_score=self.config.returnTrainScore,
            return_estimator=self.config.returnEstimator,
            n_jobs=-1
        )
        
        # Process results
        testScores = {}
        trainScores = {} if self.config.returnTrainScore else None
        meanTestScores = {}
        stdTestScores = {}
        
        for metric in self.config.metrics:
            testKey = f"test_{metric}"
            testScores[metric] = results[testKey].tolist()
            meanTestScores[metric] = results[testKey].mean()
            stdTestScores[metric] = results[testKey].std()
            
            if self.config.returnTrainScore:
                trainKey = f"train_{metric}"
                trainScores[metric] = results[trainKey].tolist()
                
        return CVResult(
            testScores=testScores,
            trainScores=trainScores,
            meanTestScores=meanTestScores,
            stdTestScores=stdTestScores,
            estimators=results.get("estimator"),
            cvType=self.getName(),
            totalTime=time.time() - startTime
        )
    
    def _getCVSplitter(self):
        """Get sklearn CV splitter."""
        from sklearn.model_selection import StratifiedKFold as SKFold
        
        return SKFold(
            n_splits=self.config.nFolds,
            shuffle=self.config.shuffle,
            random_state=self.config.randomState
        )
    
    def getName(self) -> str:
        return "StratifiedKFold"


class RepeatedStratifiedKFold(BaseCrossValidator):
    """
    Repeated Stratified K-Fold cross-validator.
    
    Repeats stratified k-fold multiple times with different splits.
    """
    
    def split(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
        groups: Optional[np.ndarray] = None
    ) -> Generator[Tuple[np.ndarray, np.ndarray], None, None]:
        """Generate repeated stratified splits."""
        from sklearn.model_selection import RepeatedStratifiedKFold as RSKFold
        
        rskf = RSKFold(
            n_splits=self.config.nFolds,
            n_repeats=self.config.nRepeats,
            random_state=self.config.randomState
        )
        
        for trainIdx, testIdx in rskf.split(X, y):
            yield trainIdx, testIdx
            
    def crossValidate(
        self,
        model: Any,
        X: np.ndarray,
        y: np.ndarray,
        **kwargs
    ) -> CVResult:
        """Perform repeated stratified k-fold cross-validation."""
        from sklearn.model_selection import cross_validate, RepeatedStratifiedKFold as RSKFold
        import time
        
        startTime = time.time()
        
        cv = RSKFold(
            n_splits=self.config.nFolds,
            n_repeats=self.config.nRepeats,
            random_state=self.config.randomState
        )
        
        results = cross_validate(
            model, X, y,
            cv=cv,
            scoring=self.config.metrics,
            return_train_score=self.config.returnTrainScore,
            n_jobs=-1
        )
        
        testScores = {}
        trainScores = {} if self.config.returnTrainScore else None
        meanTestScores = {}
        stdTestScores = {}
        
        for metric in self.config.metrics:
            testKey = f"test_{metric}"
            testScores[metric] = results[testKey].tolist()
            meanTestScores[metric] = results[testKey].mean()
            stdTestScores[metric] = results[testKey].std()
            
            if self.config.returnTrainScore:
                trainKey = f"train_{metric}"
                trainScores[metric] = results[trainKey].tolist()
                
        return CVResult(
            testScores=testScores,
            trainScores=trainScores,
            meanTestScores=meanTestScores,
            stdTestScores=stdTestScores,
            cvType=self.getName(),
            totalTime=time.time() - startTime
        )
    
    def getName(self) -> str:
        return "RepeatedStratifiedKFold"


class TimeSeriesSplit(BaseCrossValidator):
    """
    Time Series cross-validator.
    
    Ensures temporal ordering is preserved.
    """
    
    def split(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
        groups: Optional[np.ndarray] = None
    ) -> Generator[Tuple[np.ndarray, np.ndarray], None, None]:
        """Generate time series splits."""
        from sklearn.model_selection import TimeSeriesSplit as TSSplit
        
        tss = TSSplit(n_splits=self.config.nFolds)
        
        for trainIdx, testIdx in tss.split(X):
            yield trainIdx, testIdx
            
    def crossValidate(
        self,
        model: Any,
        X: np.ndarray,
        y: np.ndarray,
        **kwargs
    ) -> CVResult:
        """Perform time series cross-validation."""
        from sklearn.model_selection import cross_validate, TimeSeriesSplit as TSSplit
        import time
        
        startTime = time.time()
        
        cv = TSSplit(n_splits=self.config.nFolds)
        
        results = cross_validate(
            model, X, y,
            cv=cv,
            scoring=self.config.metrics,
            return_train_score=self.config.returnTrainScore,
            n_jobs=-1
        )
        
        testScores = {}
        trainScores = {} if self.config.returnTrainScore else None
        meanTestScores = {}
        stdTestScores = {}
        
        for metric in self.config.metrics:
            testKey = f"test_{metric}"
            testScores[metric] = results[testKey].tolist()
            meanTestScores[metric] = results[testKey].mean()
            stdTestScores[metric] = results[testKey].std()
            
            if self.config.returnTrainScore:
                trainKey = f"train_{metric}"
                trainScores[metric] = results[trainKey].tolist()
                
        return CVResult(
            testScores=testScores,
            trainScores=trainScores,
            meanTestScores=meanTestScores,
            stdTestScores=stdTestScores,
            cvType=self.getName(),
            totalTime=time.time() - startTime
        )
    
    def getName(self) -> str:
        return "TimeSeriesSplit"


class LeaveOneOut(BaseCrossValidator):
    """
    Leave-One-Out cross-validator.
    
    Each sample is used once as test set.
    """
    
    def split(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
        groups: Optional[np.ndarray] = None
    ) -> Generator[Tuple[np.ndarray, np.ndarray], None, None]:
        """Generate leave-one-out splits."""
        from sklearn.model_selection import LeaveOneOut as LOO
        
        loo = LOO()
        
        for trainIdx, testIdx in loo.split(X):
            yield trainIdx, testIdx
            
    def crossValidate(
        self,
        model: Any,
        X: np.ndarray,
        y: np.ndarray,
        **kwargs
    ) -> CVResult:
        """Perform leave-one-out cross-validation."""
        from sklearn.model_selection import cross_validate, LeaveOneOut as LOO
        import time
        
        startTime = time.time()
        
        results = cross_validate(
            model, X, y,
            cv=LOO(),
            scoring=self.config.metrics,
            return_train_score=False,  # Too many folds
            n_jobs=-1
        )
        
        testScores = {}
        meanTestScores = {}
        stdTestScores = {}
        
        for metric in self.config.metrics:
            testKey = f"test_{metric}"
            testScores[metric] = results[testKey].tolist()
            meanTestScores[metric] = results[testKey].mean()
            stdTestScores[metric] = results[testKey].std()
                
        return CVResult(
            testScores=testScores,
            trainScores=None,
            meanTestScores=meanTestScores,
            stdTestScores=stdTestScores,
            cvType=self.getName(),
            totalTime=time.time() - startTime
        )
    
    def getName(self) -> str:
        return "LeaveOneOut"


class GroupKFold(BaseCrossValidator):
    """
    Group K-Fold cross-validator.
    
    Ensures same group is not in both train and test.
    """
    
    def split(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
        groups: Optional[np.ndarray] = None
    ) -> Generator[Tuple[np.ndarray, np.ndarray], None, None]:
        """Generate group k-fold splits."""
        from sklearn.model_selection import GroupKFold as GKFold
        
        if groups is None:
            raise ValueError("Groups must be provided for GroupKFold")
            
        gkf = GKFold(n_splits=self.config.nFolds)
        
        for trainIdx, testIdx in gkf.split(X, y, groups):
            yield trainIdx, testIdx
            
    def crossValidate(
        self,
        model: Any,
        X: np.ndarray,
        y: np.ndarray,
        groups: Optional[np.ndarray] = None,
        **kwargs
    ) -> CVResult:
        """Perform group k-fold cross-validation."""
        from sklearn.model_selection import cross_validate, GroupKFold as GKFold
        import time
        
        if groups is None:
            raise ValueError("Groups must be provided for GroupKFold")
            
        startTime = time.time()
        
        results = cross_validate(
            model, X, y,
            cv=GKFold(n_splits=self.config.nFolds),
            groups=groups,
            scoring=self.config.metrics,
            return_train_score=self.config.returnTrainScore,
            n_jobs=-1
        )
        
        testScores = {}
        trainScores = {} if self.config.returnTrainScore else None
        meanTestScores = {}
        stdTestScores = {}
        
        for metric in self.config.metrics:
            testKey = f"test_{metric}"
            testScores[metric] = results[testKey].tolist()
            meanTestScores[metric] = results[testKey].mean()
            stdTestScores[metric] = results[testKey].std()
            
            if self.config.returnTrainScore:
                trainKey = f"train_{metric}"
                trainScores[metric] = results[trainKey].tolist()
                
        return CVResult(
            testScores=testScores,
            trainScores=trainScores,
            meanTestScores=meanTestScores,
            stdTestScores=stdTestScores,
            cvType=self.getName(),
            totalTime=time.time() - startTime
        )
    
    def getName(self) -> str:
        return "GroupKFold"
