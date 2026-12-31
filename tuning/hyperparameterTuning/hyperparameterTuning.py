"""
Hyperparameter Tuning Module
==============================
Hyperparameter optimization for machine learning models.
"""

from typing import Any, Dict, List, Optional, Tuple, Callable, Union
import numpy as np
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
import json
import time

logger = logging.getLogger(__name__)


@dataclass
class TuningConfig:
    """Configuration for hyperparameter tuning."""
    
    nTrials: int = 50
    nJobs: int = -1
    timeout: Optional[int] = None  # seconds
    randomState: int = 42
    verbose: int = 1
    
    # Cross-validation
    cvFolds: int = 5
    cvMetric: str = "f1_weighted"
    
    # Early stopping
    earlyStoppingTrials: Optional[int] = 10
    
    # Output
    savePath: Optional[str] = None


@dataclass
class TuningResult:
    """Result from hyperparameter tuning."""
    
    bestParams: Dict[str, Any]
    bestScore: float
    allTrials: List[Dict[str, Any]]
    bestModelIndex: int
    totalTime: float
    tunerName: str
    
    def toDict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "bestParams": self.bestParams,
            "bestScore": self.bestScore,
            "allTrials": self.allTrials,
            "bestModelIndex": self.bestModelIndex,
            "totalTime": self.totalTime,
            "tunerName": self.tunerName
        }
    
    def save(self, path: Union[str, Path]) -> None:
        """Save results to file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, "w") as f:
            json.dump(self.toDict(), f, indent=2, default=str)


class BaseTuner(ABC):
    """
    Abstract base class for hyperparameter tuners.
    """
    
    def __init__(self, config: Optional[TuningConfig] = None):
        """
        Initialize tuner.
        
        Args:
            config: Tuning configuration
        """
        self.config = config or TuningConfig()
        self._bestParams = None
        self._bestScore = None
        self._trials = []
        
    @abstractmethod
    def tune(
        self,
        modelClass: Any,
        paramSpace: Dict[str, Any],
        X: np.ndarray,
        y: np.ndarray,
        **kwargs
    ) -> TuningResult:
        """
        Tune hyperparameters.
        
        Args:
            modelClass: Model class or factory function
            paramSpace: Parameter search space
            X: Features
            y: Labels
            **kwargs: Additional arguments
            
        Returns:
            Tuning results
        """
        pass
    
    @abstractmethod
    def getName(self) -> str:
        """Get tuner name."""
        pass


class GridSearchTuner(BaseTuner):
    """
    Grid Search hyperparameter tuner.
    
    Exhaustively searches all parameter combinations.
    """
    
    def tune(
        self,
        modelClass: Any,
        paramSpace: Dict[str, List],
        X: np.ndarray,
        y: np.ndarray,
        **kwargs
    ) -> TuningResult:
        """
        Tune using grid search.
        
        Args:
            modelClass: Model class
            paramSpace: Parameter grid
            X: Features
            y: Labels
            
        Returns:
            Tuning results
        """
        from sklearn.model_selection import GridSearchCV
        
        startTime = time.time()
        
        # Create base model
        model = modelClass()
        
        # Run grid search
        gridSearch = GridSearchCV(
            model,
            paramSpace,
            cv=self.config.cvFolds,
            scoring=self.config.cvMetric,
            n_jobs=self.config.nJobs,
            verbose=self.config.verbose,
            refit=True
        )
        
        gridSearch.fit(X, y)
        
        # Collect results
        trials = []
        for i, params in enumerate(gridSearch.cv_results_["params"]):
            trials.append({
                "params": params,
                "meanScore": gridSearch.cv_results_["mean_test_score"][i],
                "stdScore": gridSearch.cv_results_["std_test_score"][i],
                "rank": gridSearch.cv_results_["rank_test_score"][i]
            })
            
        result = TuningResult(
            bestParams=gridSearch.best_params_,
            bestScore=gridSearch.best_score_,
            allTrials=trials,
            bestModelIndex=gridSearch.best_index_,
            totalTime=time.time() - startTime,
            tunerName=self.getName()
        )
        
        if self.config.savePath:
            result.save(self.config.savePath)
            
        return result
    
    def getName(self) -> str:
        return "GridSearch"


class RandomSearchTuner(BaseTuner):
    """
    Random Search hyperparameter tuner.
    
    Randomly samples parameter combinations.
    """
    
    def tune(
        self,
        modelClass: Any,
        paramSpace: Dict[str, Any],
        X: np.ndarray,
        y: np.ndarray,
        **kwargs
    ) -> TuningResult:
        """
        Tune using random search.
        
        Args:
            modelClass: Model class
            paramSpace: Parameter distributions
            X: Features
            y: Labels
            
        Returns:
            Tuning results
        """
        from sklearn.model_selection import RandomizedSearchCV
        
        startTime = time.time()
        
        model = modelClass()
        
        randomSearch = RandomizedSearchCV(
            model,
            paramSpace,
            n_iter=self.config.nTrials,
            cv=self.config.cvFolds,
            scoring=self.config.cvMetric,
            n_jobs=self.config.nJobs,
            verbose=self.config.verbose,
            random_state=self.config.randomState,
            refit=True
        )
        
        randomSearch.fit(X, y)
        
        trials = []
        for i, params in enumerate(randomSearch.cv_results_["params"]):
            trials.append({
                "params": params,
                "meanScore": randomSearch.cv_results_["mean_test_score"][i],
                "stdScore": randomSearch.cv_results_["std_test_score"][i],
                "rank": randomSearch.cv_results_["rank_test_score"][i]
            })
            
        result = TuningResult(
            bestParams=randomSearch.best_params_,
            bestScore=randomSearch.best_score_,
            allTrials=trials,
            bestModelIndex=randomSearch.best_index_,
            totalTime=time.time() - startTime,
            tunerName=self.getName()
        )
        
        if self.config.savePath:
            result.save(self.config.savePath)
            
        return result
    
    def getName(self) -> str:
        return "RandomSearch"


class BayesianOptimizationTuner(BaseTuner):
    """
    Bayesian Optimization hyperparameter tuner.
    
    Uses probabilistic model to guide search.
    """
    
    def tune(
        self,
        modelClass: Any,
        paramSpace: Dict[str, Any],
        X: np.ndarray,
        y: np.ndarray,
        **kwargs
    ) -> TuningResult:
        """
        Tune using Bayesian optimization.
        
        Args:
            modelClass: Model class
            paramSpace: Parameter space
            X: Features
            y: Labels
            
        Returns:
            Tuning results
        """
        try:
            import optuna
        except ImportError:
            raise ImportError("Optuna not installed. Install with: pip install optuna")
            
        from sklearn.model_selection import cross_val_score
        
        startTime = time.time()
        trials = []
        
        def objective(trial):
            # Sample parameters
            params = {}
            for name, space in paramSpace.items():
                if isinstance(space, dict):
                    if space.get("type") == "int":
                        params[name] = trial.suggest_int(
                            name, space["low"], space["high"]
                        )
                    elif space.get("type") == "float":
                        params[name] = trial.suggest_float(
                            name, space["low"], space["high"],
                            log=space.get("log", False)
                        )
                    elif space.get("type") == "categorical":
                        params[name] = trial.suggest_categorical(name, space["choices"])
                elif isinstance(space, list):
                    params[name] = trial.suggest_categorical(name, space)
                    
            # Create and evaluate model
            model = modelClass(**params)
            scores = cross_val_score(
                model, X, y,
                cv=self.config.cvFolds,
                scoring=self.config.cvMetric,
                n_jobs=self.config.nJobs
            )
            
            meanScore = scores.mean()
            
            trials.append({
                "params": params,
                "meanScore": meanScore,
                "stdScore": scores.std()
            })
            
            return meanScore
        
        # Create and run study
        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=self.config.randomState)
        )
        
        optuna.logging.set_verbosity(
            optuna.logging.WARNING if self.config.verbose < 2 else optuna.logging.INFO
        )
        
        study.optimize(
            objective,
            n_trials=self.config.nTrials,
            timeout=self.config.timeout,
            n_jobs=1,  # Cross-val already parallelized
            show_progress_bar=self.config.verbose > 0
        )
        
        # Find best trial index
        bestIdx = 0
        for i, t in enumerate(trials):
            if t["meanScore"] == study.best_value:
                bestIdx = i
                break
                
        result = TuningResult(
            bestParams=study.best_params,
            bestScore=study.best_value,
            allTrials=trials,
            bestModelIndex=bestIdx,
            totalTime=time.time() - startTime,
            tunerName=self.getName()
        )
        
        if self.config.savePath:
            result.save(self.config.savePath)
            
        return result
    
    def getName(self) -> str:
        return "BayesianOptimization"


class HalvingSearchTuner(BaseTuner):
    """
    Successive Halving hyperparameter tuner.
    
    Efficiently evaluates many configurations with early stopping.
    """
    
    def tune(
        self,
        modelClass: Any,
        paramSpace: Dict[str, Any],
        X: np.ndarray,
        y: np.ndarray,
        **kwargs
    ) -> TuningResult:
        """
        Tune using successive halving.
        
        Args:
            modelClass: Model class
            paramSpace: Parameter distributions
            X: Features
            y: Labels
            
        Returns:
            Tuning results
        """
        from sklearn.experimental import enable_halving_search_cv
        from sklearn.model_selection import HalvingRandomSearchCV
        
        startTime = time.time()
        
        model = modelClass()
        
        halvingSearch = HalvingRandomSearchCV(
            model,
            paramSpace,
            n_candidates=self.config.nTrials,
            cv=self.config.cvFolds,
            scoring=self.config.cvMetric,
            n_jobs=self.config.nJobs,
            verbose=self.config.verbose,
            random_state=self.config.randomState,
            refit=True
        )
        
        halvingSearch.fit(X, y)
        
        trials = []
        for i, params in enumerate(halvingSearch.cv_results_["params"]):
            trials.append({
                "params": params,
                "meanScore": halvingSearch.cv_results_["mean_test_score"][i],
                "stdScore": halvingSearch.cv_results_["std_test_score"][i]
            })
            
        result = TuningResult(
            bestParams=halvingSearch.best_params_,
            bestScore=halvingSearch.best_score_,
            allTrials=trials,
            bestModelIndex=halvingSearch.best_index_,
            totalTime=time.time() - startTime,
            tunerName=self.getName()
        )
        
        if self.config.savePath:
            result.save(self.config.savePath)
            
        return result
    
    def getName(self) -> str:
        return "HalvingSearch"
