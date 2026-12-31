"""
Nested Cross-Validation Module
================================
Nested cross-validation for model selection and evaluation.
"""

from typing import Any, Dict, List, Optional, Tuple, Callable, Union
import numpy as np
import logging
from dataclasses import dataclass, field
from pathlib import Path
import json
import time

from tuning.crossValidation.crossValidation import CVConfig, CVResult

logger = logging.getLogger(__name__)


@dataclass
class NestedCVConfig:
    """Configuration for nested cross-validation."""
    
    # Outer CV (model evaluation)
    outerFolds: int = 5
    outerShuffle: bool = True
    outerStratified: bool = True
    
    # Inner CV (hyperparameter tuning)
    innerFolds: int = 3
    innerShuffle: bool = True
    innerStratified: bool = True
    
    randomState: int = 42
    
    # Metrics
    metrics: List[str] = field(default_factory=lambda: ["accuracy", "f1_weighted"])
    scoringMetric: str = "accuracy"  # Metric for inner CV optimization
    
    # Output
    returnBestParams: bool = True
    returnInnerResults: bool = False


@dataclass
class NestedCVResult:
    """Result from nested cross-validation."""
    
    outerScores: Dict[str, List[float]]
    meanOuterScores: Dict[str, float]
    stdOuterScores: Dict[str, float]
    bestParamsPerFold: Optional[List[Dict[str, Any]]] = None
    innerResults: Optional[List[Any]] = None
    totalTime: float = 0.0
    
    def summary(self) -> Dict[str, str]:
        """Get summary of results."""
        summary = {}
        for metric in self.meanOuterScores:
            mean = self.meanOuterScores[metric]
            std = self.stdOuterScores.get(metric, 0)
            summary[metric] = f"{mean:.4f} ± {std:.4f}"
        return summary
    
    def toDict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "outerScores": self.outerScores,
            "meanOuterScores": self.meanOuterScores,
            "stdOuterScores": self.stdOuterScores,
            "bestParamsPerFold": self.bestParamsPerFold,
            "totalTime": self.totalTime
        }
    
    def save(self, path: Union[str, Path]) -> None:
        """Save results to file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, "w") as f:
            json.dump(self.toDict(), f, indent=2)


class NestedCrossValidator:
    """
    Nested Cross-Validator.
    
    Performs nested cross-validation for unbiased model evaluation
    when hyperparameter tuning is involved.
    
    Outer loop: Model evaluation (generalization estimate)
    Inner loop: Hyperparameter optimization
    """
    
    def __init__(self, config: Optional[NestedCVConfig] = None):
        """
        Initialize nested cross-validator.
        
        Args:
            config: Nested CV configuration
        """
        self.config = config or NestedCVConfig()
        
    def crossValidate(
        self,
        modelClass: type,
        paramGrid: Dict[str, List[Any]],
        X: np.ndarray,
        y: np.ndarray,
        **kwargs
    ) -> NestedCVResult:
        """
        Perform nested cross-validation.
        
        Args:
            modelClass: Model class to instantiate
            paramGrid: Hyperparameter search space
            X: Features
            y: Labels
            **kwargs: Additional arguments for model initialization
            
        Returns:
            Nested CV results with unbiased performance estimate
        """
        from sklearn.model_selection import (
            StratifiedKFold, KFold, GridSearchCV
        )
        from sklearn.metrics import get_scorer
        
        startTime = time.time()
        
        # Setup outer CV
        if self.config.outerStratified:
            outerCV = StratifiedKFold(
                n_splits=self.config.outerFolds,
                shuffle=self.config.outerShuffle,
                random_state=self.config.randomState
            )
        else:
            outerCV = KFold(
                n_splits=self.config.outerFolds,
                shuffle=self.config.outerShuffle,
                random_state=self.config.randomState
            )
            
        # Setup inner CV
        if self.config.innerStratified:
            innerCV = StratifiedKFold(
                n_splits=self.config.innerFolds,
                shuffle=self.config.innerShuffle,
                random_state=self.config.randomState + 1
            )
        else:
            innerCV = KFold(
                n_splits=self.config.innerFolds,
                shuffle=self.config.innerShuffle,
                random_state=self.config.randomState + 1
            )
            
        outerScores = {metric: [] for metric in self.config.metrics}
        bestParamsPerFold = []
        innerResults = []
        
        for foldIdx, (trainIdx, testIdx) in enumerate(outerCV.split(X, y)):
            logger.info(f"Outer fold {foldIdx + 1}/{self.config.outerFolds}")
            
            XTrain, XTest = X[trainIdx], X[testIdx]
            yTrain, yTest = y[trainIdx], y[testIdx]
            
            # Inner CV for hyperparameter tuning
            model = modelClass(**kwargs)
            
            gridSearch = GridSearchCV(
                model,
                paramGrid,
                cv=innerCV,
                scoring=self.config.scoringMetric,
                n_jobs=-1,
                refit=True
            )
            
            gridSearch.fit(XTrain, yTrain)
            
            # Get best model and params
            bestModel = gridSearch.best_estimator_
            bestParams = gridSearch.best_params_
            
            if self.config.returnBestParams:
                bestParamsPerFold.append(bestParams)
                
            if self.config.returnInnerResults:
                innerResults.append(gridSearch.cv_results_)
                
            # Evaluate on outer test set
            for metric in self.config.metrics:
                scorer = get_scorer(metric)
                score = scorer(bestModel, XTest, yTest)
                outerScores[metric].append(score)
                
            logger.info(f"  Best params: {bestParams}")
            
        # Calculate statistics
        meanOuterScores = {
            metric: np.mean(scores) 
            for metric, scores in outerScores.items()
        }
        stdOuterScores = {
            metric: np.std(scores) 
            for metric, scores in outerScores.items()
        }
        
        return NestedCVResult(
            outerScores=outerScores,
            meanOuterScores=meanOuterScores,
            stdOuterScores=stdOuterScores,
            bestParamsPerFold=bestParamsPerFold if self.config.returnBestParams else None,
            innerResults=innerResults if self.config.returnInnerResults else None,
            totalTime=time.time() - startTime
        )
        
    def crossValidateWithTuner(
        self,
        modelClass: type,
        tuner: Any,
        X: np.ndarray,
        y: np.ndarray,
        **kwargs
    ) -> NestedCVResult:
        """
        Perform nested CV with custom tuner.
        
        Args:
            modelClass: Model class
            tuner: Tuner instance (e.g., BayesianOptimizationTuner)
            X: Features
            y: Labels
            **kwargs: Additional arguments
            
        Returns:
            Nested CV results
        """
        from sklearn.model_selection import StratifiedKFold, KFold
        from sklearn.metrics import get_scorer
        
        startTime = time.time()
        
        # Setup outer CV
        if self.config.outerStratified:
            outerCV = StratifiedKFold(
                n_splits=self.config.outerFolds,
                shuffle=self.config.outerShuffle,
                random_state=self.config.randomState
            )
        else:
            outerCV = KFold(
                n_splits=self.config.outerFolds,
                shuffle=self.config.outerShuffle,
                random_state=self.config.randomState
            )
            
        outerScores = {metric: [] for metric in self.config.metrics}
        bestParamsPerFold = []
        
        for foldIdx, (trainIdx, testIdx) in enumerate(outerCV.split(X, y)):
            logger.info(f"Outer fold {foldIdx + 1}/{self.config.outerFolds}")
            
            XTrain, XTest = X[trainIdx], X[testIdx]
            yTrain, yTest = y[trainIdx], y[testIdx]
            
            # Use custom tuner for inner optimization
            tuningResult = tuner.tune(modelClass, XTrain, yTrain, **kwargs)
            
            # Retrain with best params
            model = modelClass(**tuningResult.bestParams, **kwargs)
            model.fit(XTrain, yTrain)
            
            bestParamsPerFold.append(tuningResult.bestParams)
            
            # Evaluate on outer test set
            for metric in self.config.metrics:
                scorer = get_scorer(metric)
                score = scorer(model, XTest, yTest)
                outerScores[metric].append(score)
                
        meanOuterScores = {
            metric: np.mean(scores) 
            for metric, scores in outerScores.items()
        }
        stdOuterScores = {
            metric: np.std(scores) 
            for metric, scores in outerScores.items()
        }
        
        return NestedCVResult(
            outerScores=outerScores,
            meanOuterScores=meanOuterScores,
            stdOuterScores=stdOuterScores,
            bestParamsPerFold=bestParamsPerFold,
            totalTime=time.time() - startTime
        )


class MonteCarloCV:
    """
    Monte Carlo Cross-Validation (Random Subsampling).
    
    Randomly splits data multiple times without regard to folds.
    """
    
    def __init__(
        self,
        nSplits: int = 100,
        testSize: float = 0.2,
        randomState: int = 42,
        metrics: List[str] = None
    ):
        """
        Initialize Monte Carlo CV.
        
        Args:
            nSplits: Number of random splits
            testSize: Proportion of test set
            randomState: Random seed
            metrics: Metrics to evaluate
        """
        self.nSplits = nSplits
        self.testSize = testSize
        self.randomState = randomState
        self.metrics = metrics or ["accuracy", "f1_weighted"]
        
    def crossValidate(
        self,
        model: Any,
        X: np.ndarray,
        y: np.ndarray,
        **kwargs
    ) -> CVResult:
        """
        Perform Monte Carlo cross-validation.
        
        Args:
            model: Model to evaluate
            X: Features
            y: Labels
            
        Returns:
            CV results
        """
        from sklearn.model_selection import ShuffleSplit, cross_validate
        
        startTime = time.time()
        
        cv = ShuffleSplit(
            n_splits=self.nSplits,
            test_size=self.testSize,
            random_state=self.randomState
        )
        
        results = cross_validate(
            model, X, y,
            cv=cv,
            scoring=self.metrics,
            return_train_score=True,
            n_jobs=-1
        )
        
        testScores = {}
        trainScores = {}
        meanTestScores = {}
        stdTestScores = {}
        
        for metric in self.metrics:
            testKey = f"test_{metric}"
            trainKey = f"train_{metric}"
            
            testScores[metric] = results[testKey].tolist()
            trainScores[metric] = results[trainKey].tolist()
            meanTestScores[metric] = results[testKey].mean()
            stdTestScores[metric] = results[testKey].std()
            
        return CVResult(
            testScores=testScores,
            trainScores=trainScores,
            meanTestScores=meanTestScores,
            stdTestScores=stdTestScores,
            cvType="MonteCarloCV",
            totalTime=time.time() - startTime
        )


class BootstrapCV:
    """
    Bootstrap Cross-Validation.
    
    Uses bootstrap resampling for model evaluation.
    """
    
    def __init__(
        self,
        nBootstrap: int = 100,
        sampleRatio: float = 1.0,
        randomState: int = 42,
        metrics: List[str] = None
    ):
        """
        Initialize Bootstrap CV.
        
        Args:
            nBootstrap: Number of bootstrap samples
            sampleRatio: Ratio of samples per bootstrap
            randomState: Random seed
            metrics: Metrics to evaluate
        """
        self.nBootstrap = nBootstrap
        self.sampleRatio = sampleRatio
        self.randomState = randomState
        self.metrics = metrics or ["accuracy", "f1_weighted"]
        
    def crossValidate(
        self,
        model: Any,
        X: np.ndarray,
        y: np.ndarray,
        **kwargs
    ) -> CVResult:
        """
        Perform bootstrap cross-validation.
        
        Uses out-of-bag samples as test set.
        
        Args:
            model: Model to evaluate
            X: Features
            y: Labels
            
        Returns:
            CV results
        """
        from sklearn.base import clone
        from sklearn.metrics import get_scorer
        
        startTime = time.time()
        
        np.random.seed(self.randomState)
        nSamples = len(X)
        sampleSize = int(nSamples * self.sampleRatio)
        
        testScores = {metric: [] for metric in self.metrics}
        
        for i in range(self.nBootstrap):
            # Bootstrap sample (with replacement)
            bootIdx = np.random.choice(nSamples, size=sampleSize, replace=True)
            oobIdx = np.array([j for j in range(nSamples) if j not in bootIdx])
            
            if len(oobIdx) == 0:
                continue
                
            XTrain, XTest = X[bootIdx], X[oobIdx]
            yTrain, yTest = y[bootIdx], y[oobIdx]
            
            # Clone and fit model
            modelClone = clone(model)
            modelClone.fit(XTrain, yTrain)
            
            # Evaluate
            for metric in self.metrics:
                scorer = get_scorer(metric)
                score = scorer(modelClone, XTest, yTest)
                testScores[metric].append(score)
                
        meanTestScores = {
            metric: np.mean(scores) 
            for metric, scores in testScores.items()
        }
        stdTestScores = {
            metric: np.std(scores) 
            for metric, scores in testScores.items()
        }
        
        return CVResult(
            testScores=testScores,
            trainScores=None,
            meanTestScores=meanTestScores,
            stdTestScores=stdTestScores,
            cvType="BootstrapCV",
            totalTime=time.time() - startTime
        )


class Point632BootstrapCV:
    """
    .632 Bootstrap Cross-Validation.
    
    Corrects for the optimistic bias of standard bootstrap.
    """
    
    def __init__(
        self,
        nBootstrap: int = 100,
        randomState: int = 42,
        metrics: List[str] = None
    ):
        """
        Initialize .632 Bootstrap CV.
        
        Args:
            nBootstrap: Number of bootstrap samples
            randomState: Random seed
            metrics: Metrics to evaluate
        """
        self.nBootstrap = nBootstrap
        self.randomState = randomState
        self.metrics = metrics or ["accuracy"]
        
    def crossValidate(
        self,
        model: Any,
        X: np.ndarray,
        y: np.ndarray,
        **kwargs
    ) -> CVResult:
        """
        Perform .632 bootstrap cross-validation.
        
        Error = 0.368 * apparent_error + 0.632 * bootstrap_error
        
        Args:
            model: Model to evaluate
            X: Features
            y: Labels
            
        Returns:
            CV results
        """
        from sklearn.base import clone
        from sklearn.metrics import get_scorer
        
        startTime = time.time()
        
        np.random.seed(self.randomState)
        nSamples = len(X)
        
        # Calculate apparent error (training error)
        modelFull = clone(model)
        modelFull.fit(X, y)
        
        apparentScores = {}
        for metric in self.metrics:
            scorer = get_scorer(metric)
            apparentScores[metric] = scorer(modelFull, X, y)
            
        # Bootstrap errors
        bootstrapScores = {metric: [] for metric in self.metrics}
        
        for i in range(self.nBootstrap):
            bootIdx = np.random.choice(nSamples, size=nSamples, replace=True)
            oobIdx = np.array([j for j in range(nSamples) if j not in bootIdx])
            
            if len(oobIdx) == 0:
                continue
                
            XTrain, XTest = X[bootIdx], X[oobIdx]
            yTrain, yTest = y[bootIdx], y[oobIdx]
            
            modelClone = clone(model)
            modelClone.fit(XTrain, yTrain)
            
            for metric in self.metrics:
                scorer = get_scorer(metric)
                score = scorer(modelClone, XTest, yTest)
                bootstrapScores[metric].append(score)
                
        # Apply .632 correction
        correctedScores = {}
        for metric in self.metrics:
            bootMean = np.mean(bootstrapScores[metric])
            # For accuracy-like metrics: higher is better
            correctedScores[metric] = [
                0.368 * apparentScores[metric] + 0.632 * bootMean
            ]
            
        meanTestScores = {
            metric: scores[0] 
            for metric, scores in correctedScores.items()
        }
        
        return CVResult(
            testScores=correctedScores,
            trainScores=None,
            meanTestScores=meanTestScores,
            stdTestScores={m: 0.0 for m in self.metrics},
            cvType="Point632BootstrapCV",
            totalTime=time.time() - startTime
        )
