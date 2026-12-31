"""
Mutual Information Feature Selector
Selects features based on mutual information with target variable
"""

import pandas as pd
import numpy as np
from typing import List, Tuple
from sklearn.feature_selection import mutual_info_classif
import logging

logger = logging.getLogger(__name__)


class MutualInformationSelector:
    """
    Feature selection using mutual information
    Measures dependency between features and target
    """
    
    def __init__(self, kBest: int = 100, randomState: int = 42):
        """
        Initialize mutual information selector
        
        Args:
            kBest: Number of top features to select
            randomState: Random seed
        """
        self.kBest = kBest
        self.randomState = randomState
        self.featureScores = {}
        self.selectedFeatures = []
        
        logger.debug("MutualInformationSelector initialized")
    
    def fit(self, X: pd.DataFrame, y: pd.Series) -> 'MutualInformationSelector':
        """
        Fit selector by calculating mutual information scores
        
        Args:
            X: Feature DataFrame
            y: Target Series
            
        Returns:
            Self for method chaining
        """
        logger.info("Calculating mutual information scores...")
        
        # Calculate mutual information
        miScores = mutual_info_classif(
            X, y,
            random_state=self.randomState
        )
        
        # Store scores
        self.featureScores = dict(zip(X.columns, miScores))
        
        # Select top k features
        sortedFeatures = sorted(
            self.featureScores.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        self.selectedFeatures = [f[0] for f in sortedFeatures[:self.kBest]]
        
        logger.info(f"Selected {len(self.selectedFeatures)} features based on mutual information")
        
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform by selecting features
        
        Args:
            X: Feature DataFrame
            
        Returns:
            DataFrame with selected features
        """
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
    
    def getFeatureScores(self) -> dict:
        """Get dictionary of feature: score"""
        return self.featureScores.copy()
