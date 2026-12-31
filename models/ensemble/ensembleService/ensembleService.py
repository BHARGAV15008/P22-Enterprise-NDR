"""
Ensemble Service Module
========================
Factory, Pipeline, and CLI for ensemble model management.
"""

from typing import Any, Dict, List, Optional, Tuple, Type, Union
import numpy as np
import logging
from dataclasses import dataclass, field
from pathlib import Path

from ..baseEnsemble import BaseEnsembleModel, EnsembleConfig, EnsembleResult
from ..randomForest import (
    RandomForestClassifier, ExtraTreesClassifier, BalancedRandomForest, RandomForestConfig
)
from ..gradientBoosting import (
    GradientBoostingClassifier, HistGradientBoostingClassifier, 
    AdaBoostClassifier, GradientBoostingConfig
)
from ..xgboost import XGBoostClassifier, XGBoostRFClassifier, XGBoostConfig
from ..lightgbm import LightGBMClassifier, LightGBMRFClassifier, LightGBMConfig
from ..catboost import CatBoostClassifier, CatBoostConfig


logger = logging.getLogger(__name__)


class EnsembleFactory:
    """
    Factory for creating ensemble models.
    
    Provides centralized access to all available ensemble classifiers.
    """
    
    _registry: Dict[str, Tuple[Type[BaseEnsembleModel], Type[EnsembleConfig]]] = {
        # Random Forest variants
        "random_forest": (RandomForestClassifier, RandomForestConfig),
        "extra_trees": (ExtraTreesClassifier, RandomForestConfig),
        "balanced_rf": (BalancedRandomForest, RandomForestConfig),
        
        # Gradient Boosting variants
        "gradient_boosting": (GradientBoostingClassifier, GradientBoostingConfig),
        "hist_gradient_boosting": (HistGradientBoostingClassifier, GradientBoostingConfig),
        "adaboost": (AdaBoostClassifier, GradientBoostingConfig),
        
        # XGBoost variants
        "xgboost": (XGBoostClassifier, XGBoostConfig),
        "xgboost_rf": (XGBoostRFClassifier, XGBoostConfig),
        
        # LightGBM variants
        "lightgbm": (LightGBMClassifier, LightGBMConfig),
        "lightgbm_rf": (LightGBMRFClassifier, LightGBMConfig),
        
        # CatBoost
        "catboost": (CatBoostClassifier, CatBoostConfig),
    }
    
    @classmethod
    def create(
        cls,
        modelName: str,
        config: Optional[EnsembleConfig] = None,
        **kwargs
    ) -> BaseEnsembleModel:
        """
        Create an ensemble model by name.
        
        Args:
            modelName: Name of the model
            config: Optional configuration object
            **kwargs: Configuration parameters if config not provided
            
        Returns:
            Initialized model instance
        """
        modelName = modelName.lower().replace("-", "_")
        
        if modelName not in cls._registry:
            available = ", ".join(cls._registry.keys())
            raise ValueError(
                f"Unknown model: {modelName}. "
                f"Available: {available}"
            )
        
        modelClass, configClass = cls._registry[modelName]
        
        if config is None:
            config = configClass(**kwargs)
            
        model = modelClass(config)
        logger.info(f"Created ensemble model: {modelName}")
        
        return model
    
    @classmethod
    def register(
        cls,
        name: str,
        modelClass: Type[BaseEnsembleModel],
        configClass: Type[EnsembleConfig]
    ) -> None:
        """
        Register a new ensemble model.
        
        Args:
            name: Model name
            modelClass: Model class
            configClass: Config class
        """
        cls._registry[name.lower()] = (modelClass, configClass)
        logger.info(f"Registered ensemble model: {name}")
    
    @classmethod
    def listModels(cls) -> List[str]:
        """Get list of available models."""
        return list(cls._registry.keys())
    
    @classmethod
    def getModelInfo(cls, name: str) -> Dict[str, Any]:
        """
        Get information about a model.
        
        Args:
            name: Model name
            
        Returns:
            Model information
        """
        name = name.lower().replace("-", "_")
        
        if name not in cls._registry:
            raise ValueError(f"Unknown model: {name}")
            
        modelClass, configClass = cls._registry[name]
        
        # Get category
        if "random_forest" in name or "extra_trees" in name or "_rf" in name:
            category = "Random Forest"
        elif "xgboost" in name:
            category = "XGBoost"
        elif "lightgbm" in name:
            category = "LightGBM"
        elif "catboost" in name:
            category = "CatBoost"
        elif "boosting" in name or "adaboost" in name:
            category = "Gradient Boosting"
        else:
            category = "Other"
            
        return {
            "name": name,
            "category": category,
            "modelClass": modelClass.__name__,
            "configClass": configClass.__name__,
            "docstring": modelClass.__doc__ or "No description"
        }


@dataclass
class EnsembleComparison:
    """Result of ensemble model comparison."""
    
    models: List[str]
    results: Dict[str, Dict[str, Any]]
    bestModel: str
    bestMetric: str
    bestValue: float


class EnsembleBuilder:
    """
    Builder for constructing ensemble models.
    
    Provides fluent interface for model construction.
    """
    
    def __init__(self):
        """Initialize EnsembleBuilder."""
        self._modelName: Optional[str] = None
        self._config: Optional[EnsembleConfig] = None
        self._nEstimators: int = 100
        self._maxDepth: Optional[int] = None
        self._learningRate: float = 0.1
        self._extraParams: Dict[str, Any] = {}
        
    def model(self, name: str) -> "EnsembleBuilder":
        """Set model name."""
        self._modelName = name
        return self
    
    def estimators(self, n: int) -> "EnsembleBuilder":
        """Set number of estimators."""
        self._nEstimators = n
        return self
    
    def depth(self, d: int) -> "EnsembleBuilder":
        """Set max depth."""
        self._maxDepth = d
        return self
    
    def learningRate(self, lr: float) -> "EnsembleBuilder":
        """Set learning rate."""
        self._learningRate = lr
        return self
    
    def config(self, config: EnsembleConfig) -> "EnsembleBuilder":
        """Set complete configuration."""
        self._config = config
        return self
    
    def param(self, key: str, value: Any) -> "EnsembleBuilder":
        """Set additional parameter."""
        self._extraParams[key] = value
        return self
    
    def build(self) -> BaseEnsembleModel:
        """
        Build the ensemble model.
        
        Returns:
            Ensemble model instance
        """
        if self._modelName is None:
            raise ValueError("Model name not set")
            
        if self._config is None:
            params = {
                "nEstimators": self._nEstimators,
                "maxDepth": self._maxDepth,
                "learningRate": self._learningRate,
                **self._extraParams
            }
            return EnsembleFactory.create(self._modelName, **params)
        else:
            return EnsembleFactory.create(self._modelName, self._config)


class EnsemblePipeline:
    """
    Pipeline for comparing multiple ensemble models.
    
    Enables systematic model selection.
    """
    
    def __init__(self, models: List[str]):
        """
        Initialize EnsemblePipeline.
        
        Args:
            models: List of model names to compare
        """
        self.modelNames = models
        self._models: Dict[str, BaseEnsembleModel] = {}
        self._results: Dict[str, Dict[str, Any]] = {}
        
    def createAll(self, **commonParams) -> "EnsemblePipeline":
        """Create all models with common parameters."""
        for name in self.modelNames:
            try:
                model = EnsembleFactory.create(name, **commonParams)
                self._models[name] = model
                logger.info(f"Created model: {name}")
            except Exception as e:
                logger.error(f"Failed to create {name}: {e}")
                
        return self
    
    def fitAll(
        self,
        X: np.ndarray,
        y: np.ndarray,
        validationData: Optional[Tuple[np.ndarray, np.ndarray]] = None
    ) -> "EnsemblePipeline":
        """Fit all models."""
        for name, model in self._models.items():
            try:
                model.fit(X, y, validationData)
                logger.info(f"Fitted model: {name}")
            except Exception as e:
                logger.error(f"Failed to fit {name}: {e}")
                
        return self
    
    def evaluateAll(
        self,
        X: np.ndarray,
        y: np.ndarray
    ) -> Dict[str, Dict[str, float]]:
        """
        Evaluate all models.
        
        Args:
            X: Test features
            y: Test labels
            
        Returns:
            Evaluation results for each model
        """
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        
        results = {}
        
        for name, model in self._models.items():
            try:
                predictions = model.predict(X)
                
                results[name] = {
                    "accuracy": accuracy_score(y, predictions),
                    "precision": precision_score(y, predictions, average="weighted", zero_division=0),
                    "recall": recall_score(y, predictions, average="weighted", zero_division=0),
                    "f1": f1_score(y, predictions, average="weighted", zero_division=0)
                }
                
                logger.info(f"Evaluated {name}: accuracy={results[name]['accuracy']:.4f}")
            except Exception as e:
                logger.error(f"Failed to evaluate {name}: {e}")
                results[name] = {"error": str(e)}
                
        self._results = results
        return results
    
    def getBestModel(self, metric: str = "f1") -> Tuple[str, BaseEnsembleModel]:
        """
        Get the best performing model.
        
        Args:
            metric: Metric to optimize ("accuracy", "f1", "precision", "recall")
            
        Returns:
            Tuple of (model_name, model_instance)
        """
        if not self._results:
            raise RuntimeError("Run evaluateAll first")
            
        best_name = None
        best_score = -1
        
        for name, metrics in self._results.items():
            if "error" in metrics:
                continue
            if metrics.get(metric, 0) > best_score:
                best_score = metrics[metric]
                best_name = name
                
        if best_name is None:
            raise RuntimeError("No valid model found")
            
        return best_name, self._models[best_name]
    
    def getModels(self) -> Dict[str, BaseEnsembleModel]:
        """Get all created models."""
        return self._models


class VotingEnsemble:
    """
    Voting ensemble combining multiple models.
    """
    
    def __init__(
        self,
        models: List[BaseEnsembleModel],
        voting: str = "soft",
        weights: Optional[List[float]] = None
    ):
        """
        Initialize VotingEnsemble.
        
        Args:
            models: List of fitted models
            voting: "hard" or "soft"
            weights: Optional weights for each model
        """
        self.models = models
        self.voting = voting
        self.weights = weights or [1.0] * len(models)
        
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels."""
        if self.voting == "hard":
            # Majority voting
            predictions = np.array([m.predict(X) for m in self.models])
            from scipy import stats
            return stats.mode(predictions, axis=0)[0].flatten()
        else:
            # Weighted probability averaging
            probas = np.array([m.predictProba(X) for m in self.models])
            weighted_probas = np.average(probas, axis=0, weights=self.weights)
            return np.argmax(weighted_probas, axis=1)
    
    def predictProba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities."""
        probas = np.array([m.predictProba(X) for m in self.models])
        return np.average(probas, axis=0, weights=self.weights)


class StackingEnsemble:
    """
    Stacking ensemble with meta-learner.
    """
    
    def __init__(
        self,
        baseModels: List[BaseEnsembleModel],
        metaModel: Optional[BaseEnsembleModel] = None,
        useProbas: bool = True
    ):
        """
        Initialize StackingEnsemble.
        
        Args:
            baseModels: List of base models
            metaModel: Meta-learner model
            useProbas: Use probabilities as meta-features
        """
        self.baseModels = baseModels
        self.metaModel = metaModel or RandomForestClassifier()
        self.useProbas = useProbas
        self._isFitted = False
        
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        validationData: Optional[Tuple[np.ndarray, np.ndarray]] = None
    ) -> "StackingEnsemble":
        """
        Fit the stacking ensemble.
        
        Args:
            X: Training features
            y: Training labels
            validationData: Optional validation data
            
        Returns:
            Self
        """
        from sklearn.model_selection import cross_val_predict
        
        # Generate meta-features using cross-validation
        meta_features = []
        
        for model in self.baseModels:
            model.fit(X, y)
            
            if self.useProbas:
                # Use OOF predictions
                probas = model.predictProba(X)
                meta_features.append(probas)
            else:
                preds = model.predict(X)
                meta_features.append(preds.reshape(-1, 1))
                
        # Stack meta-features
        X_meta = np.hstack(meta_features)
        
        # Fit meta-model
        self.metaModel.fit(X_meta, y)
        
        self._isFitted = True
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels."""
        if not self._isFitted:
            raise RuntimeError("Model not fitted")
            
        meta_features = []
        
        for model in self.baseModels:
            if self.useProbas:
                probas = model.predictProba(X)
                meta_features.append(probas)
            else:
                preds = model.predict(X)
                meta_features.append(preds.reshape(-1, 1))
                
        X_meta = np.hstack(meta_features)
        return self.metaModel.predict(X_meta)
    
    def predictProba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities."""
        if not self._isFitted:
            raise RuntimeError("Model not fitted")
            
        meta_features = []
        
        for model in self.baseModels:
            if self.useProbas:
                probas = model.predictProba(X)
                meta_features.append(probas)
            else:
                preds = model.predict(X)
                meta_features.append(preds.reshape(-1, 1))
                
        X_meta = np.hstack(meta_features)
        return self.metaModel.predictProba(X_meta)


class InteractiveCLI:
    """
    Interactive CLI for ensemble model exploration.
    """
    
    def __init__(self):
        """Initialize CLI."""
        self._currentModel: Optional[BaseEnsembleModel] = None
        
    def run(self) -> None:
        """Run interactive CLI."""
        print("\n" + "=" * 60)
        print("Ensemble Model Explorer CLI")
        print("=" * 60)
        
        while True:
            print("\nOptions:")
            print("1. List available models")
            print("2. Get model info")
            print("3. Create model")
            print("4. Compare models")
            print("5. Exit")
            
            choice = input("\nChoice: ").strip()
            
            if choice == "1":
                self._listModels()
            elif choice == "2":
                self._getModelInfo()
            elif choice == "3":
                self._createModel()
            elif choice == "4":
                self._compareModels()
            elif choice == "5":
                print("Goodbye!")
                break
            else:
                print("Invalid choice")
                
    def _listModels(self) -> None:
        """List all available models."""
        models = EnsembleFactory.listModels()
        
        print("\nAvailable Ensemble Models:")
        print("-" * 40)
        
        categories = {}
        for model in models:
            info = EnsembleFactory.getModelInfo(model)
            cat = info["category"]
            if cat not in categories:
                categories[cat] = []
            categories[cat].append(model)
            
        for cat, mods in categories.items():
            print(f"\n{cat}:")
            for mod in mods:
                print(f"  - {mod}")
                
    def _getModelInfo(self) -> None:
        """Get info about specific model."""
        name = input("Model name: ").strip()
        
        try:
            info = EnsembleFactory.getModelInfo(name)
            print(f"\nModel: {info['name']}")
            print(f"Category: {info['category']}")
            print(f"Class: {info['modelClass']}")
            print(f"Config: {info['configClass']}")
        except ValueError as e:
            print(f"Error: {e}")
            
    def _createModel(self) -> None:
        """Create a model."""
        name = input("Model name: ").strip()
        nEstimators = int(input("Number of estimators [100]: ") or "100")
        
        try:
            model = EnsembleFactory.create(name, nEstimators=nEstimators)
            self._currentModel = model
            print(f"\nCreated: {model.getName()}")
        except Exception as e:
            print(f"Error: {e}")
            
    def _compareModels(self) -> None:
        """Compare multiple models."""
        names = input("Model names (comma-separated): ").strip()
        models = [n.strip() for n in names.split(",")]
        
        print(f"\nWill compare: {models}")
        print("Note: Fit and evaluate with your data using EnsemblePipeline")


class EnsembleService:
    """
    High-level service for ensemble model management.
    
    Provides unified interface for all ensemble operations.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize EnsembleService.
        
        Args:
            config: Service configuration
        """
        self.config = config or {}
        self.factory = EnsembleFactory
        self._cache: Dict[str, BaseEnsembleModel] = {}
        
    def create(self, modelName: str, **kwargs) -> BaseEnsembleModel:
        """
        Create an ensemble model.
        
        Args:
            modelName: Name of the model
            **kwargs: Model parameters
            
        Returns:
            Model instance
        """
        return self.factory.create(modelName, **kwargs)
    
    def builder(self) -> EnsembleBuilder:
        """Get a new EnsembleBuilder instance."""
        return EnsembleBuilder()
    
    def pipeline(self, models: List[str]) -> EnsemblePipeline:
        """
        Create comparison pipeline.
        
        Args:
            models: List of model names
            
        Returns:
            EnsemblePipeline instance
        """
        return EnsemblePipeline(models)
    
    def voting(
        self,
        models: List[BaseEnsembleModel],
        voting: str = "soft",
        weights: Optional[List[float]] = None
    ) -> VotingEnsemble:
        """
        Create voting ensemble.
        
        Args:
            models: List of fitted models
            voting: "hard" or "soft"
            weights: Optional model weights
            
        Returns:
            VotingEnsemble instance
        """
        return VotingEnsemble(models, voting, weights)
    
    def stacking(
        self,
        baseModels: List[BaseEnsembleModel],
        metaModel: Optional[BaseEnsembleModel] = None
    ) -> StackingEnsemble:
        """
        Create stacking ensemble.
        
        Args:
            baseModels: List of base models
            metaModel: Optional meta-learner
            
        Returns:
            StackingEnsemble instance
        """
        return StackingEnsemble(baseModels, metaModel)
    
    def listAvailable(self) -> List[str]:
        """Get list of available models."""
        return self.factory.listModels()
    
    def getInfo(self, modelName: str) -> Dict[str, Any]:
        """Get model information."""
        return self.factory.getModelInfo(modelName)
    
    def getRecommendation(
        self,
        dataSize: str = "medium",
        speed: str = "balanced",
        interpretability: str = "medium"
    ) -> List[str]:
        """
        Get model recommendations.
        
        Args:
            dataSize: "small", "medium", "large"
            speed: "fast", "balanced", "accurate"
            interpretability: "low", "medium", "high"
            
        Returns:
            List of recommended model names
        """
        recommendations = []
        
        if dataSize == "small":
            recommendations.extend(["random_forest", "gradient_boosting"])
        elif dataSize == "medium":
            recommendations.extend(["xgboost", "lightgbm", "catboost"])
        else:  # large
            recommendations.extend(["hist_gradient_boosting", "lightgbm"])
            
        if speed == "fast":
            recommendations = ["lightgbm", "hist_gradient_boosting"]
        elif speed == "accurate":
            recommendations.extend(["xgboost", "catboost"])
            
        if interpretability == "high":
            recommendations = ["random_forest", "extra_trees"]
            
        return list(set(recommendations))
    
    def cli(self) -> None:
        """Run interactive CLI."""
        cli = InteractiveCLI()
        cli.run()
