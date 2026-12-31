"""
Statistical Feature Extractor
Extracts statistical features from network flow data
"""

import pandas as pd
import numpy as np
from typing import List, Optional
from scipy import stats
import logging

logger = logging.getLogger(__name__)


class StatisticalFeatureExtractor:
    """
    Extracts statistical features (mean, std, min, max, percentiles, skewness, kurtosis)
    """
    
    def __init__(self, columns: Optional[List[str]] = None):
        """
        Initialize statistical feature extractor
        
        Args:
            columns: List of columns to extract features from (None for all numerical)
        """
        self.columns = columns
        self.featureNames = []
        
        logger.debug("StatisticalFeatureExtractor initialized")
    
    def extract(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Extract statistical features
        
        Args:
            data: Input DataFrame
            
        Returns:
            DataFrame with extracted statistical features
        """
        logger.info("Extracting statistical features...")
        
        # Select numerical columns
        if self.columns is None:
            numericalCols = data.select_dtypes(include=[np.number]).columns.tolist()
        else:
            numericalCols = [col for col in self.columns if col in data.columns]
        
        featureCols: Dict[str, Any] = {}
        self.featureNames = []
        
        for col in numericalCols:
            rolling = data[col].rolling(window=5, min_periods=1)
            colFeatures = {
                f'{col}_mean': data[col],
                f'{col}_std': rolling.std(),
                f'{col}_min': rolling.min(),
                f'{col}_max': rolling.max(),
                f'{col}_q25': rolling.quantile(0.25),
                f'{col}_q50': rolling.quantile(0.50),
                f'{col}_q75': rolling.quantile(0.75),
                f'{col}_skewness': rolling.skew(),
                f'{col}_kurtosis': rolling.kurt(),
            }
            featureCols.update(colFeatures)
            self.featureNames.extend(colFeatures.keys())
        
        features = pd.DataFrame(featureCols, index=data.index)
        
        # Fill NaN values from rolling operations
        features = features.bfill().fillna(0)
        
        logger.info(f"Extracted {len(features.columns)} statistical features")
        
        return features
    
    def getFeatureNames(self) -> List[str]:
        """Get names of extracted features"""
        return self.featureNames.copy()
