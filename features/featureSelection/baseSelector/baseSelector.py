"""
Base Feature Selector Module
=============================
Abstract base class for all feature selectors.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple, Union
import pandas as pd
import numpy as np
from dataclasses import dataclass, field


@dataclass
class SelectionConfig:
    """Configuration for feature selection."""
    
    nFeatures: Optional[int] = None
    percentile: Optional[float] = None
    threshold: Optional[float] = None
    targetColumn: str = "label"
    randomState: int = 42


@dataclass
class SelectionResult:
    """Result of feature selection."""
    
    success: bool
    selectedFeatures: List[str]
    rankings: Dict[str, float]
    nOriginalFeatures: int
    nSelectedFeatures: int
    selectionMethod: str
    metadata: Dict[str, Any] = field(default_factory=dict)


class BaseSelector(ABC):
    """
    Abstract base class for feature selectors.
    
    All feature selectors should inherit from this class.
    """
    
    def __init__(self, config: Optional[SelectionConfig] = None):
        """
        Initialize base selector.
        
        Args:
            config: Selection configuration
        """
        self.config = config or SelectionConfig()
        self._isFitted: bool = False
        self._selectedFeatures: List[str] = []
        self._featureRankings: Dict[str, float] = {}
        
    @abstractmethod
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "BaseSelector":
        """
        Fit selector to data.
        
        Args:
            X: Feature DataFrame
            y: Target series
            
        Returns:
            Fitted selector
        """
        pass
    
    @abstractmethod
    def select(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Select features from data.
        
        Args:
            X: Feature DataFrame
            
        Returns:
            DataFrame with selected features
        """
        pass
    
    def fitSelect(self, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        """Fit and select in one step."""
        return self.fit(X, y).select(X)
    
    @abstractmethod
    def getName(self) -> str:
        """Get selector name."""
        pass
    
    def getSelectedFeatures(self) -> List[str]:
        """Get list of selected features."""
        return self._selectedFeatures.copy()
    
    def getFeatureRankings(self) -> Dict[str, float]:
        """Get feature rankings/scores."""
        return self._featureRankings.copy()
    
    def _determineNFeatures(self, totalFeatures: int) -> int:
        """Determine number of features to select."""
        if self.config.nFeatures is not None:
            return min(self.config.nFeatures, totalFeatures)
        elif self.config.percentile is not None:
            return max(1, int(totalFeatures * self.config.percentile / 100))
        else:
            return totalFeatures  # Select all by default
