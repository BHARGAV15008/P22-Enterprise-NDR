"""
Tuning Service Module
======================
Service layer for hyperparameter tuning and cross-validation.
"""

from typing import Any, Dict, List, Optional, Tuple, Type, Union, Callable
import numpy as np
import logging
from dataclasses import dataclass, field
from pathlib import Path
from abc import ABC, abstractmethod

from tuning.hyperparameterTuning.hyperparameterTuning import (
    TuningConfig, TuningResult, BaseTuner,
    GridSearchTuner, RandomSearchTuner, 
    BayesianOptimizationTuner, HalvingSearchTuner
)
from tuning.crossValidation.crossValidation import (
    CVConfig, CVResult, BaseCrossValidator,
    StratifiedKFold, RepeatedStratifiedKFold,
    TimeSeriesSplit, LeaveOneOut, GroupKFold
)
from tuning.crossValidation.nestedCV import (
    NestedCVConfig, NestedCVResult, NestedCrossValidator,
    MonteCarloCV, BootstrapCV, Point632BootstrapCV
)

logger = logging.getLogger(__name__)


class TunerFactory:
    """
    Factory for creating hyperparameter tuners.
    
    Provides a centralized way to create tuner instances.
    """
    
    _tuners: Dict[str, Type[BaseTuner]] = {
        "grid": GridSearchTuner,
        "random": RandomSearchTuner,
        "bayesian": BayesianOptimizationTuner,
        "halving": HalvingSearchTuner
    }
    
    @classmethod
    def register(cls, name: str, tunerClass: Type[BaseTuner]) -> None:
        """
        Register a new tuner type.
        
        Args:
            name: Tuner name
            tunerClass: Tuner class
        """
        cls._tuners[name.lower()] = tunerClass
        logger.info(f"Registered tuner: {name}")
        
    @classmethod
    def create(
        cls,
        tunerType: str,
        config: Optional[TuningConfig] = None,
        **kwargs
    ) -> BaseTuner:
        """
        Create a tuner instance.
        
        Args:
            tunerType: Type of tuner
            config: Tuning configuration
            **kwargs: Additional arguments
            
        Returns:
            Tuner instance
        """
        tunerKey = tunerType.lower()
        
        if tunerKey not in cls._tuners:
            raise ValueError(
                f"Unknown tuner type: {tunerType}. "
                f"Available: {list(cls._tuners.keys())}"
            )
            
        tunerClass = cls._tuners[tunerKey]
        return tunerClass(config=config, **kwargs)
    
    @classmethod
    def listTuners(cls) -> List[str]:
        """Get list of available tuners."""
        return list(cls._tuners.keys())


class CVFactory:
    """
    Factory for creating cross-validators.
    """
    
    _validators: Dict[str, Type] = {
        "stratified_kfold": StratifiedKFold,
        "repeated_stratified": RepeatedStratifiedKFold,
        "time_series": TimeSeriesSplit,
        "leave_one_out": LeaveOneOut,
        "group_kfold": GroupKFold,
        "nested": NestedCrossValidator,
        "monte_carlo": MonteCarloCV,
        "bootstrap": BootstrapCV,
        "point632_bootstrap": Point632BootstrapCV
    }
    
    @classmethod
    def register(cls, name: str, validatorClass: Type) -> None:
        """Register a new validator type."""
        cls._validators[name.lower()] = validatorClass
        logger.info(f"Registered validator: {name}")
        
    @classmethod
    def create(
        cls,
        validatorType: str,
        config: Optional[Union[CVConfig, NestedCVConfig]] = None,
        **kwargs
    ) -> Union[BaseCrossValidator, NestedCrossValidator]:
        """
        Create a cross-validator instance.
        
        Args:
            validatorType: Type of validator
            config: CV configuration
            **kwargs: Additional arguments
            
        Returns:
            Cross-validator instance
        """
        validatorKey = validatorType.lower()
        
        if validatorKey not in cls._validators:
            raise ValueError(
                f"Unknown validator type: {validatorType}. "
                f"Available: {list(cls._validators.keys())}"
            )
            
        validatorClass = cls._validators[validatorKey]
        
        if validatorKey in ["monte_carlo", "bootstrap", "point632_bootstrap"]:
            return validatorClass(**kwargs)
        else:
            return validatorClass(config=config)
    
    @classmethod
    def listValidators(cls) -> List[str]:
        """Get list of available validators."""
        return list(cls._validators.keys())


class TuningBuilder:
    """
    Builder for constructing tuning pipelines.
    
    Provides a fluent interface for building tuning configurations.
    """
    
    def __init__(self):
        """Initialize builder."""
        self._config = TuningConfig()
        self._tunerType = "bayesian"
        self._searchSpace: Dict[str, Any] = {}
        
    def withTrials(self, nTrials: int) -> "TuningBuilder":
        """Set number of trials."""
        self._config.nTrials = nTrials
        return self
    
    def withCVFolds(self, nFolds: int) -> "TuningBuilder":
        """Set number of CV folds."""
        self._config.cvFolds = nFolds
        return self
    
    def withMetric(self, metric: str) -> "TuningBuilder":
        """Set optimization metric."""
        self._config.cvMetric = metric
        return self
    
    def withEarlyStopping(self, nTrials: int) -> "TuningBuilder":
        """Set early stopping trials."""
        self._config.earlyStoppingTrials = nTrials
        return self
    
    def withTunerType(self, tunerType: str) -> "TuningBuilder":
        """Set tuner type."""
        self._tunerType = tunerType
        return self
    
    def withSearchSpace(self, searchSpace: Dict[str, Any]) -> "TuningBuilder":
        """Set hyperparameter search space."""
        self._searchSpace = searchSpace
        return self
    
    def withTimeout(self, timeout: Optional[int]) -> "TuningBuilder":
        """Set timeout in seconds."""
        self._config.timeout = timeout
        return self
    
    def withRandomState(self, randomState: int) -> "TuningBuilder":
        """Set random state."""
        self._config.randomState = randomState
        return self
    
    def build(self) -> Tuple[BaseTuner, Dict[str, Any]]:
        """
        Build the tuner and return search space.
        
        Returns:
            Tuple of (tuner, search_space)
        """
        tuner = TunerFactory.create(self._tunerType, self._config)
        return tuner, self._searchSpace


class TuningPipeline:
    """
    Pipeline for hyperparameter tuning with cross-validation.
    
    Combines tuning and validation in a unified pipeline.
    """
    
    def __init__(
        self,
        tuner: BaseTuner,
        validator: Optional[BaseCrossValidator] = None
    ):
        """
        Initialize pipeline.
        
        Args:
            tuner: Hyperparameter tuner
            validator: Cross-validator for final evaluation
        """
        self.tuner = tuner
        self.validator = validator or StratifiedKFold(CVConfig())
        
    def run(
        self,
        model: Any,
        X: np.ndarray,
        y: np.ndarray,
        paramSpace: Dict[str, Any],
        finalEvaluation: bool = True
    ) -> Dict[str, Any]:
        """
        Run the tuning pipeline.
        
        Args:
            model: Model to tune
            X: Features
            y: Labels
            paramSpace: Hyperparameter search space
            finalEvaluation: Whether to run final CV evaluation
            
        Returns:
            Dictionary with tuning results and optionally final CV results
        """
        logger.info("Starting tuning pipeline...")
        
        # Step 1: Hyperparameter tuning
        logger.info("Step 1: Hyperparameter optimization")
        tuningResult = self.tuner.tune(model, X, y, paramSpace)
        
        results = {
            "tuning": tuningResult,
            "bestParams": tuningResult.bestParams,
            "bestScore": tuningResult.bestScore
        }
        
        # Step 2: Final evaluation with best params
        if finalEvaluation:
            logger.info("Step 2: Final cross-validation evaluation")
            
            # Create model with best params
            from sklearn.base import clone
            bestModel = clone(model)
            bestModel.set_params(**tuningResult.bestParams)
            
            cvResult = self.validator.crossValidate(bestModel, X, y)
            results["finalCV"] = cvResult
            results["finalScore"] = cvResult.meanTestScores
            
        logger.info("Tuning pipeline complete")
        return results


class TuningService:
    """
    High-level service for model tuning.
    
    Provides simplified interface for common tuning operations.
    """
    
    def __init__(self):
        """Initialize tuning service."""
        self._tunerFactory = TunerFactory()
        self._cvFactory = CVFactory()
        
    def quickTune(
        self,
        model: Any,
        X: np.ndarray,
        y: np.ndarray,
        paramSpace: Dict[str, Any],
        tunerType: str = "bayesian",
        nTrials: int = 50,
        cvFolds: int = 5,
        metric: str = "accuracy"
    ) -> TuningResult:
        """
        Quickly tune a model with sensible defaults.
        
        Args:
            model: Model to tune
            X: Features
            y: Labels
            paramSpace: Hyperparameter search space
            tunerType: Type of tuner to use
            nTrials: Number of tuning trials
            cvFolds: Number of CV folds
            metric: Optimization metric
            
        Returns:
            Tuning result
        """
        config = TuningConfig(
            nTrials=nTrials,
            cvFolds=cvFolds,
            cvMetric=metric
        )
        
        tuner = self._tunerFactory.create(tunerType, config)
        return tuner.tune(model, X, y, paramSpace)
    
    def nestedCV(
        self,
        modelClass: type,
        paramGrid: Dict[str, List[Any]],
        X: np.ndarray,
        y: np.ndarray,
        outerFolds: int = 5,
        innerFolds: int = 3,
        **modelKwargs
    ) -> NestedCVResult:
        """
        Perform nested cross-validation.
        
        Args:
            modelClass: Model class to instantiate
            paramGrid: Hyperparameter grid
            X: Features
            y: Labels
            outerFolds: Number of outer folds
            innerFolds: Number of inner folds
            **modelKwargs: Additional model arguments
            
        Returns:
            Nested CV result
        """
        config = NestedCVConfig(
            outerFolds=outerFolds,
            innerFolds=innerFolds
        )
        
        validator = NestedCrossValidator(config)
        return validator.crossValidate(modelClass, paramGrid, X, y, **modelKwargs)
    
    def evaluate(
        self,
        model: Any,
        X: np.ndarray,
        y: np.ndarray,
        cvType: str = "stratified_kfold",
        nFolds: int = 5,
        metrics: List[str] = None
    ) -> CVResult:
        """
        Evaluate model with cross-validation.
        
        Args:
            model: Model to evaluate
            X: Features
            y: Labels
            cvType: Type of cross-validation
            nFolds: Number of folds
            metrics: Metrics to compute
            
        Returns:
            CV result
        """
        metrics = metrics or ["accuracy", "f1_weighted", "precision_weighted", "recall_weighted"]
        
        config = CVConfig(
            nFolds=nFolds,
            metrics=metrics
        )
        
        validator = self._cvFactory.create(cvType, config)
        return validator.crossValidate(model, X, y)
    
    def fullPipeline(
        self,
        model: Any,
        X: np.ndarray,
        y: np.ndarray,
        paramSpace: Dict[str, Any],
        tunerType: str = "bayesian",
        nTrials: int = 50,
        cvType: str = "stratified_kfold",
        cvFolds: int = 5
    ) -> Dict[str, Any]:
        """
        Run full tuning and evaluation pipeline.
        
        Args:
            model: Model to tune and evaluate
            X: Features
            y: Labels
            paramSpace: Hyperparameter search space
            tunerType: Type of tuner
            nTrials: Number of tuning trials
            cvType: Type of cross-validation
            cvFolds: Number of CV folds
            
        Returns:
            Complete pipeline results
        """
        config = TuningConfig(
            nTrials=nTrials,
            cvFolds=cvFolds
        )
        
        tuner = self._tunerFactory.create(tunerType, config)
        validator = self._cvFactory.create(cvType, CVConfig(nFolds=cvFolds))
        
        pipeline = TuningPipeline(tuner, validator)
        return pipeline.run(model, X, y, paramSpace, finalEvaluation=True)
    
    def getRecommendedConfig(
        self,
        datasetSize: int,
        nFeatures: int,
        isTimeSeries: bool = False
    ) -> Dict[str, Any]:
        """
        Get recommended tuning configuration based on data characteristics.
        
        Args:
            datasetSize: Number of samples
            nFeatures: Number of features
            isTimeSeries: Whether data is time series
            
        Returns:
            Recommended configuration
        """
        # Determine tuner type
        if datasetSize < 1000:
            tunerType = "grid"
            nTrials = 100
        elif datasetSize < 10000:
            tunerType = "random"
            nTrials = 50
        else:
            tunerType = "bayesian"
            nTrials = 30
            
        # Determine CV type
        if isTimeSeries:
            cvType = "time_series"
        elif datasetSize < 100:
            cvType = "leave_one_out"
        else:
            cvType = "stratified_kfold"
            
        # Determine CV folds
        if datasetSize < 100:
            cvFolds = min(10, datasetSize)
        elif datasetSize < 1000:
            cvFolds = 10
        else:
            cvFolds = 5
            
        return {
            "tunerType": tunerType,
            "nTrials": nTrials,
            "cvType": cvType,
            "cvFolds": cvFolds,
            "recommendation": f"Based on {datasetSize} samples and {nFeatures} features"
        }


class InteractiveTuningCLI:
    """
    Interactive CLI for tuning configuration.
    """
    
    def __init__(self):
        """Initialize CLI."""
        self._service = TuningService()
        
    def configure(self) -> Dict[str, Any]:
        """
        Interactive configuration.
        
        Returns:
            Configuration dictionary
        """
        print("\n=== Hyperparameter Tuning Configuration ===\n")
        
        # Tuner selection
        print("Available tuners:")
        for i, tuner in enumerate(TunerFactory.listTuners(), 1):
            print(f"  {i}. {tuner}")
            
        tunerIdx = int(input("\nSelect tuner (1-4): ")) - 1
        tunerType = TunerFactory.listTuners()[tunerIdx]
        
        # CV selection
        print("\nAvailable cross-validators:")
        for i, cv in enumerate(CVFactory.listValidators(), 1):
            print(f"  {i}. {cv}")
            
        cvIdx = int(input("\nSelect CV type (1-9): ")) - 1
        cvType = CVFactory.listValidators()[cvIdx]
        
        # Parameters
        nTrials = int(input("\nNumber of trials (default 50): ") or 50)
        cvFolds = int(input("Number of CV folds (default 5): ") or 5)
        metric = input("Optimization metric (default accuracy): ") or "accuracy"
        
        config = {
            "tunerType": tunerType,
            "cvType": cvType,
            "nTrials": nTrials,
            "cvFolds": cvFolds,
            "metric": metric
        }
        
        print(f"\n✓ Configuration: {config}")
        return config
