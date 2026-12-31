"""
Standard Scaler
Standardizes features by removing mean and scaling to unit variance
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional, List
import logging

logger = logging.getLogger(__name__)


class StandardScaler:
    """
    Standard scaler (z-score normalization)
    Enterprise-level with fit/transform pattern
    """
    
    def __init__(
        self,
        columns: Optional[List[str]] = None,
        withMean: bool = True,
        withStd: bool = True
    ):
        """
        Initialize standard scaler
        
        Args:
            columns: List of columns to scale, None for all numerical
            withMean: Whether to center data before scaling
            withStd: Whether to scale data to unit variance
        """
        self.columns = columns
        self.withMean = withMean
        self.withStd = withStd
        
        self.meanValues: Dict[str, float] = {}
        self.stdValues: Dict[str, float] = {}
        self.isFitted = False
        
        logger.debug("StandardScaler initialized")
    
    def fit(self, data: pd.DataFrame) -> 'StandardScaler':
        """
        Fit scaler by calculating mean and std
        
        Args:
            data: Input DataFrame
            
        Returns:
            Self for method chaining
        """
        # Select columns to scale
        if self.columns is None:
            numericalCols = data.select_dtypes(include=[np.number]).columns.tolist()
        else:
            numericalCols = [col for col in self.columns if col in data.columns]
        
        logger.info(f"Fitting standard scaler on {len(numericalCols)} columns")
        
        # Calculate statistics for each column
        for col in numericalCols:
            if self.withMean:
                self.meanValues[col] = data[col].mean()
            else:
                self.meanValues[col] = 0.0
            
            if self.withStd:
                std = data[col].std()
                # Avoid division by zero
                self.stdValues[col] = std if std > 0 else 1.0
            else:
                self.stdValues[col] = 1.0
            
            logger.debug(
                f"Column '{col}': mean = {self.meanValues[col]:.4f}, "
                f"std = {self.stdValues[col]:.4f}"
            )
        
        self.isFitted = True
        logger.info(f"Standard scaler fitted for {len(self.meanValues)} columns")
        
        return self
    
    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Transform data by standardizing
        
        Args:
            data: Input DataFrame
            
        Returns:
            Standardized DataFrame
        """
        if not self.isFitted:
            raise ValueError("Scaler not fitted yet. Call fit() first.")
        
        dataTransformed = data.copy()
        
        logger.info("Transforming data with standard scaler")
        
        for col in self.meanValues.keys():
            if col in dataTransformed.columns:
                # Standardize: (x - mean) / std
                dataTransformed[col] = (
                    (dataTransformed[col] - self.meanValues[col]) / self.stdValues[col]
                )
                logger.debug(f"Scaled column '{col}'")
        
        logger.info(f"Scaled {len(self.meanValues)} columns")
        
        return dataTransformed
    
    def fitTransform(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Fit and transform in one step
        
        Args:
            data: Input DataFrame
            
        Returns:
            Transformed DataFrame
        """
        return self.fit(data).transform(data)
    
    def inverseTransform(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Inverse transform standardized data back to original scale
        
        Args:
            data: Standardized DataFrame
            
        Returns:
            Data in original scale
        """
        if not self.isFitted:
            raise ValueError("Scaler not fitted yet. Call fit() first.")
        
        dataInverse = data.copy()
        
        logger.info("Inverse transforming data")
        
        for col in self.meanValues.keys():
            if col in dataInverse.columns:
                # Inverse: x_original = (x_scaled * std) + mean
                dataInverse[col] = (
                    (dataInverse[col] * self.stdValues[col]) + self.meanValues[col]
                )
                logger.debug(f"Inverse scaled column '{col}'")
        
        return dataInverse
    
    def getParameters(self) -> Dict[str, Dict[str, float]]:
        """
        Get fitted parameters
        
        Returns:
            Dictionary with mean and std values
        """
        if not self.isFitted:
            raise ValueError("Scaler not fitted yet. Call fit() first.")
        
        return {
            'mean': self.meanValues.copy(),
            'std': self.stdValues.copy()
        }
