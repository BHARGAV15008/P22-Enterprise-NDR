"""
Ensemble Models Package
========================
Ensemble machine learning models for classification.

This package provides:
- Random Forest variants (RF, Extra Trees, Balanced RF)
- Gradient Boosting variants (GB, HistGB, AdaBoost)
- XGBoost variants (XGBoost, XGBoost RF)
- LightGBM variants (LightGBM, LightGBM RF)
- CatBoost classifier
- Voting and Stacking ensembles
- Factory and service layer for model management

Usage:
    from encryptedTrafficIDS.models.ensemble import (
        EnsembleService,
        RandomForestClassifier,
        XGBoostClassifier
    )
    
    # Using service
    service = EnsembleService()
    model = service.create("xgboost", nEstimators=100)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    
    # Direct instantiation
    from encryptedTrafficIDS.models.ensemble import RandomForestConfig, RandomForestClassifier
    config = RandomForestConfig(nEstimators=200)
    rf = RandomForestClassifier(config)
    rf.fit(X_train, y_train)
"""

# Base ensemble
from .baseEnsemble import (
    EnsembleConfig,
    EnsembleResult,
    BaseEnsembleModel
)

# Random Forest
from .randomForest import (
    RandomForestConfig,
    RandomForestClassifier,
    ExtraTreesClassifier,
    BalancedRandomForest
)

# Gradient Boosting
from .gradientBoosting import (
    GradientBoostingConfig,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    AdaBoostClassifier
)

# XGBoost
from .xgboost import (
    XGBoostConfig,
    XGBoostClassifier,
    XGBoostRFClassifier
)

# LightGBM
from .lightgbm import (
    LightGBMConfig,
    LightGBMClassifier,
    LightGBMRFClassifier
)

# CatBoost
from .catboost import (
    CatBoostConfig,
    CatBoostClassifier
)

# Ensemble Service
from .ensembleService import (
    EnsembleFactory,
    EnsembleComparison,
    EnsembleBuilder,
    EnsemblePipeline,
    VotingEnsemble,
    StackingEnsemble,
    InteractiveCLI,
    EnsembleService
)


__all__ = [
    # Base
    "EnsembleConfig",
    "EnsembleResult",
    "BaseEnsembleModel",
    
    # Random Forest
    "RandomForestConfig",
    "RandomForestClassifier",
    "ExtraTreesClassifier",
    "BalancedRandomForest",
    
    # Gradient Boosting
    "GradientBoostingConfig",
    "GradientBoostingClassifier",
    "HistGradientBoostingClassifier",
    "AdaBoostClassifier",
    
    # XGBoost
    "XGBoostConfig",
    "XGBoostClassifier",
    "XGBoostRFClassifier",
    
    # LightGBM
    "LightGBMConfig",
    "LightGBMClassifier",
    "LightGBMRFClassifier",
    
    # CatBoost
    "CatBoostConfig",
    "CatBoostClassifier",
    
    # Service
    "EnsembleFactory",
    "EnsembleComparison",
    "EnsembleBuilder",
    "EnsemblePipeline",
    "VotingEnsemble",
    "StackingEnsemble",
    "InteractiveCLI",
    "EnsembleService"
]
