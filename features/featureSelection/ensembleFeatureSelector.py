"""
Ensemble Feature Selector
Combines multiple feature selection methods using voting
"""

import pandas as pd
from typing import List, Dict
import logging

logger = logging.getLogger(__name__)


class EnsembleFeatureSelector:
    """
    Ensemble feature selector using voting mechanism
    Combines results from multiple selection methods
    """
    
    def __init__(
        self,
        selectors: List,
        votingThreshold: float = 0.5,
        maxFeatures: int = 100
    ):
        """
        Initialize ensemble selector
        
        Args:
            selectors: List of fitted feature selectors
            votingThreshold: Minimum proportion of selectors that must select a feature
            maxFeatures: Maximum number of features to select
        """
        self.selectors = selectors
        self.votingThreshold = votingThreshold
        self.maxFeatures = maxFeatures
        
        self.selectedFeatures = []
        self.featureVotes = {}
        
        logger.debug("EnsembleFeatureSelector initialized")
    
    def select(self) -> List[str]:
        """
        Select features using ensemble voting
        
        Returns:
            List of selected feature names
        """
        logger.info("Performing ensemble feature selection...")
        
        # Collect selected features from all selectors
        allSelectedFeatures = {}
        
        for selector in self.selectors:
            selectorFeatures = selector.getSelectedFeatures()
            for feature in selectorFeatures:
                if feature not in allSelectedFeatures:
                    allSelectedFeatures[feature] = 0
                allSelectedFeatures[feature] += 1
        
        # Calculate vote proportion
        numSelectors = len(self.selectors)
        self.featureVotes = {
            feature: votes / numSelectors
            for feature, votes in allSelectedFeatures.items()
        }
        
        # Filter by threshold
        selectedByVoting = [
            feature for feature, voteProp in self.featureVotes.items()
            if voteProp >= self.votingThreshold
        ]
        
        # Sort by vote proportion and limit to maxFeatures
        sortedFeatures = sorted(
            selectedByVoting,
            key=lambda f: self.featureVotes[f],
            reverse=True
        )
        
        self.selectedFeatures = sortedFeatures[:self.maxFeatures]
        
        logger.info(
            f"Ensemble selected {len(self.selectedFeatures)} features "
            f"(threshold: {self.votingThreshold}, max: {self.maxFeatures})"
        )
        
        return self.selectedFeatures
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform by selecting features
        
        Args:
            X: Feature DataFrame
            
        Returns:
            DataFrame with selected features
        """
        if not self.selectedFeatures:
            raise ValueError("No features selected. Call select() first.")
        
        availableFeatures = [f for f in self.selectedFeatures if f in X.columns]
        
        return X[availableFeatures]
    
    def getSelectedFeatures(self) -> List[str]:
        """Get list of selected feature names"""
        return self.selectedFeatures.copy()
    
    def getFeatureVotes(self) -> Dict[str, float]:
        """Get dictionary of feature: vote_proportion"""
        return self.featureVotes.copy()
    
    def getSelectionReport(self) -> Dict:
        """
        Get detailed selection report
        
        Returns:
            Dictionary with selection statistics
        """
        return {
            'numSelectors': len(self.selectors),
            'votingThreshold': self.votingThreshold,
            'maxFeatures': self.maxFeatures,
            'numSelected': len(self.selectedFeatures),
            'selectedFeatures': self.selectedFeatures,
            'featureVotes': self.featureVotes
        }
