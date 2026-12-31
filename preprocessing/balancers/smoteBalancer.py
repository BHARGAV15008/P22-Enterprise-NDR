"""
SMOTE Balancer
Synthetic Minority Over-sampling Technique for handling imbalanced datasets
"""

import pandas as pd
import numpy as np
from typing import Optional, Union, Dict
import logging

logger = logging.getLogger(__name__)


class SmoteBalancer:
    """
    SMOTE implementation for balancing imbalanced datasets
    Enterprise-level with configurable parameters
    """
    
    def __init__(
        self,
        samplingStrategy: Union[str, Dict] = 'auto',
        kNeighbors: int = 5,
        randomState: int = 42
    ):
        """
        Initialize SMOTE balancer
        
        Args:
            samplingStrategy: Sampling strategy
                - 'auto': balance all classes to majority class
                - dict: {class: n_samples}
            kNeighbors: Number of nearest neighbor for synthetic sample generation
            randomState: Random seed for reproducibility
        """
        self.samplingStrategy = samplingStrategy
        self.kNeighbors = kNeighbors
        self.randomState = randomState
        
        self.smote = None
        self.originalClassDistribution = {}
        self.balancedClassDistribution = {}
        
        logger.debug("SmoteBalancer initialized")
    
    def fit(self, X: pd.DataFrame, y: pd.Series) -> 'SmoteBalancer':
        """
        Fit the SMOTE balancer (no-op, included for consistency)
        
        Args:
            X: Feature DataFrame
            y: Target Series
            
        Returns:
            Self for method chaining
        """
        # Store original class distribution
        self.originalClassDistribution = y.value_counts().to_dict()
        
        logger.info("Original class distribution:")
        for cls, count in self.originalClassDistribution.items():
            logger.info(f"  Class {cls}: {count} samples")
        
        return self
    
    def transform(self, X: pd.DataFrame, y: pd.Series) -> tuple:
        """
        Apply SMOTE to balance the dataset
        
        Args:
            X: Feature DataFrame
            y: Target Series
            
        Returns:
            Tuple of (X_resampled, y_resampled)
        """
        try:
            from imblearn.over_sampling import SMOTE
        except ImportError:
            raise ImportError(
                "imbalanced-learn is required for SMOTE. "
                "Install with: pip install imbalanced-learn"
            )
        
        logger.info("Applying SMOTE balancing...")
        
        # Initialize SMOTE
        self.smote = SMOTE(
            sampling_strategy=self.samplingStrategy,
            k_neighbors=self.kNeighbors,
            random_state=self.randomState
        )
        
        # Convert to numpy for SMOTE
        XArray = X.values if isinstance(X, pd.DataFrame) else X
        yArray = y.values if isinstance(y, pd.Series) else y
        
        # Apply SMOTE
        XResampled, yResampled = self.smote.fit_resample(XArray, yArray)
        
        # Convert back to pandas
        if isinstance(X, pd.DataFrame):
            XResampled = pd.DataFrame(XResampled, columns=X.columns)
        
        if isinstance(y, pd.Series):
            yResampled = pd.Series(yResampled, name=y.name)
        
        # Store balanced class distribution
        self.balancedClassDistribution = pd.Series(yResampled).value_counts().to_dict()
        
        logger.info("Balanced class distribution:")
        for cls, count in self.balancedClassDistribution.items():
            logger.info(f"  Class {cls}: {count} samples")
        
        logger.info(
            f"Dataset size: {len(yArray)} -> {len(yResampled)} "
            f"(+{len(yResampled) - len(yArray)} synthetic samples)"
        )
        
        return XResampled, yResampled
    
    def fitTransform(self, X: pd.DataFrame, y: pd.Series) -> tuple:
        """
        Fit and transform in one step
        
        Args:
            X: Feature DataFrame
            y: Target Series
            
        Returns:
            Tuple of (X_resampled, y_resampled)
        """
        self.fit(X, y)
        return self.transform(X, y)
    
    def getClassDistributions(self) -> Dict[str, Dict]:
        """
        Get original and balanced class distributions
        
        Returns:
            Dictionary with 'original' and 'balanced' distributions
        """
        return {
            'original': self.originalClassDistribution,
            'balanced': self.balancedClassDistribution
        }
    
    def getBalancingReport(self) -> Dict:
        """
        Get detailed balancing report
        
        Returns:
            Dictionary with balancing statistics
        """
        if not self.balancedClassDistribution:
            raise ValueError("Balancer not applied yet. Call transform() first.")
        
        originalTotal = sum(self.originalClassDistribution.values())
        balancedTotal = sum(self.balancedClassDistribution.values())
        syntheticSamples = balancedTotal - originalTotal
        
        report = {
            'originalSize': originalTotal,
            'balancedSize': balancedTotal,
            'syntheticSamples': syntheticSamples,
            'syntheticPercentage': (syntheticSamples / balancedTotal) * 100,
            'originalDistribution': self.originalClassDistribution,
            'balancedDistribution': self.balancedClassDistribution
        }
        
        return report
