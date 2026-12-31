"""
Base Feature Engineering Module
================================
Abstract base class for feature engineers.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple, Union
import pandas as pd
import numpy as np
from dataclasses import dataclass, field


@dataclass
class EngineeringConfig:
    """Configuration for feature engineering."""
    
    createInteractions: bool = True
    createPolynomials: bool = False
    polynomialDegree: int = 2
    createRatios: bool = True
    createAggregates: bool = True
    aggregateWindow: int = 5
    handleInfinite: bool = True
    handleNaN: bool = True
    maxNewFeatures: int = 1000
    randomState: int = 42


@dataclass
class EngineeringResult:
    """Result of feature engineering."""
    
    originalFeatures: List[str]
    newFeatures: List[str]
    allFeatures: List[str]
    nOriginalFeatures: int
    nNewFeatures: int
    nTotalFeatures: int
    engineeringTime: float
    engineerName: str
    metadata: Dict[str, Any] = field(default_factory=dict)


class BaseEngineer(ABC):
    """
    Abstract base class for feature engineering.
    
    All feature engineers inherit from this class.
    """
    
    def __init__(self, config: Optional[EngineeringConfig] = None):
        """
        Initialize base engineer.
        
        Args:
            config: Engineering configuration
        """
        self.config = config or EngineeringConfig()
        self._originalFeatures: List[str] = []
        self._newFeatures: List[str] = []
        self._isFitted: bool = False
        
    @abstractmethod
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "BaseEngineer":
        """
        Fit engineer to data.
        
        Args:
            X: Feature DataFrame
            y: Target series (optional)
            
        Returns:
            Fitted engineer
        """
        pass
    
    @abstractmethod
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform data with engineered features.
        
        Args:
            X: Feature DataFrame
            
        Returns:
            DataFrame with engineered features
        """
        pass
    
    def fitTransform(
        self,
        X: pd.DataFrame,
        y: Optional[pd.Series] = None
    ) -> pd.DataFrame:
        """
        Fit and transform in one step.
        
        Args:
            X: Feature DataFrame
            y: Target series (optional)
            
        Returns:
            DataFrame with engineered features
        """
        return self.fit(X, y).transform(X)
    
    def getOriginalFeatures(self) -> List[str]:
        """Get original feature names."""
        return self._originalFeatures
    
    def getNewFeatures(self) -> List[str]:
        """Get newly engineered feature names."""
        return self._newFeatures
    
    def getAllFeatures(self) -> List[str]:
        """Get all feature names."""
        return self._originalFeatures + self._newFeatures
    
    @abstractmethod
    def getName(self) -> str:
        """Get engineer name."""
        pass
    
    def _sanitizeData(self, X: pd.DataFrame) -> pd.DataFrame:
        """Sanitize data by handling infinities and NaNs."""
        X = X.copy()
        
        if self.config.handleInfinite:
            X = X.replace([np.inf, -np.inf], np.nan)
            
        if self.config.handleNaN:
            # Fill NaN with median for numeric columns
            for col in X.select_dtypes(include=[np.number]).columns:
                if X[col].isna().any():
                    X[col] = X[col].fillna(X[col].median())
                    
        return X
    
    def _limitFeatures(self, X: pd.DataFrame) -> pd.DataFrame:
        """Limit number of features if exceeds maximum."""
        if len(X.columns) > self.config.maxNewFeatures:
            # Keep original features plus top new features by variance
            original = [c for c in X.columns if c in self._originalFeatures]
            new = [c for c in X.columns if c not in self._originalFeatures]
            
            # Calculate variance for new features
            variances = X[new].var().sort_values(ascending=False)
            topNew = variances.head(self.config.maxNewFeatures - len(original)).index.tolist()
            
            X = X[original + topNew]
            
        return X
