"""
Random Forest Feature Selector
Selects features based on Random Forest importance
"""

import pandas as pd
import numpy as np
from typing import List
from sklearn.ensemble import RandomForestClassifier
import logging

logger = logging.getLogger(__name__)


class RandomForestSelector:
    """
    Feature selection using Random Forest feature importance
    """
    
    def __init__(
        self,
        kBest: int = 100,
        nEstimators: int = 100,
        randomState: int = 42
    ):
        """
        Initialize RF selector
        
        Args:
            kBest: Number of top features to select
            nEstimators: Number of trees in random forest
            randomState: Random seed
        """
        self.kBest = kBest
        self.nEstimators = nEstimators
        self.randomState = randomState
        
        self.featureImportances = {}
        self.selectedFeatures = []
        self.model = None
        
        logger.debug("RandomForestSelector initialized")
    
    def fit(self, X: pd.DataFrame, y: pd.Series) -> 'RandomForestSelector':
        """
        Fit selector by training RF and extracting importances
        
        Args:
            X: Feature DataFrame
            y: Target Series
            
        Returns:
            Self for method chaining
        """
        logger.info("Training Random Forest for feature importance...")
        
        # Train Random Forest
        self.model = RandomForestClassifier(
            n_estimators=self.nEstimators,
            random_state=self.randomState,
            n_jobs=-1,
            max_depth=10  # Limit depth for faster training
        )
        
        self.model.fit(X, y)
        
        # Get feature importances
        self.featureImportances = dict(zip(X.columns, self.model.feature_importances_))
        
        # Select top k features
        sortedFeatures = sorted(
            self.featureImportances.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        self.selectedFeatures = [f[0] for f in sortedFeatures[:self.kBest]]
        
        logger.info(f"Selected {len(self.selectedFeatures)} features based on RF importance")
        
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform by selecting features"""
        if not self.selectedFeatures:
            raise ValueError("Selector not fitted. Call fit() first.")
        
        availableFeatures = [f for f in self.selectedFeatures if f in X.columns]
        
        return X[availableFeatures]
    
    def fitTransform(self, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        """Fit and transform in one step"""
        return self.fit(X, y).transform(X)
    
    def getSelectedFeatures(self) -> List[str]:
        """Get list of selected feature names"""
        return self.selectedFeatures.copy()
    
    def getFeatureImportances(self) -> dict:
        """Get dictionary of feature: importance"""
        return self.featureImportances.copy()
