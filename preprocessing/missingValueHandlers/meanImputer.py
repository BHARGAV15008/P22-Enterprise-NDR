"""
Mean Imputer for Missing Values
Handles missing values by replacing with mean
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional, List
import logging

logger = logging.getLogger(__name__)


class MeanImputer:
    """
    Mean imputation for missing numerical values
    Enterprise-level with fit/transform pattern
    """
    
    def __init__(self, columns: Optional[List[str]] = None):
        """
        Initialize mean imputer
        
        Args:
            columns: List of columns to impute, None for all numerical
        """
        self.columns = columns
        self.meanValues: Dict[str, float] = {}
        self.isFitted = False
        
        logger.debug("MeanImputer initialized")
    
    def fit(self, data: pd.DataFrame) -> 'MeanImputer':
        """
        Fit imputer by calculating mean values
        
        Args:
            data: Input DataFrame
            
        Returns:
            Self for method chaining
        """
        # Select columns to impute
        if self.columns is None:
            numericalCols = data.select_dtypes(include=[np.number]).columns.tolist()
        else:
            numericalCols = [col for col in self.columns if col in data.columns]
        
        logger.info(f"Fitting mean imputer on {len(numericalCols)} columns")
        
        # Calculate mean for each column
        for col in numericalCols:
            if data[col].isnull().any():
                meanValue = data[col].mean()
                self.meanValues[col] = meanValue
                logger.debug(f"Column '{col}': mean = {meanValue:.4f}")
        
        self.isFitted = True
        logger.info(f"Mean imputer fitted for {len(self.meanValues)} columns with missing values")
        
        return self
    
    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Transform data by imputing missing values
        
        Args:
            data: Input DataFrame
            
        Returns:
            DataFrame with imputed values
        """
        if not self.isFitted:
            raise ValueError("Imputer not fitted yet. Call fit() first.")
        
        dataTransformed = data.copy()
        
        logger.info(f"Transforming data with mean imputer")
        
        imputedCount = 0
        for col, meanValue in self.meanValues.items():
            if col in dataTransformed.columns:
                missingCount = dataTransformed[col].isnull().sum()
                if missingCount > 0:
                    dataTransformed[col].fillna(meanValue, inplace=True)
                    imputedCount += missingCount
                    logger.debug(f"Imputed {missingCount} values in column '{col}'")
        
        logger.info(f"Total imputed values: {imputedCount}")
        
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
    
    def getMeanValues(self) -> Dict[str, float]:
        """
        Get fitted mean values
        
        Returns:
            Dictionary of column: mean_value
        """
        if not self.isFitted:
            raise ValueError("Imputer not fitted yet. Call fit() first.")
        
        return self.meanValues.copy()
