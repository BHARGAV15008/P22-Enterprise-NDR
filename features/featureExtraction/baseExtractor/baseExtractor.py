"""
Base Feature Extractor Module
==============================
Abstract base class for all feature extractors.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple, Union
import pandas as pd
import numpy as np
from dataclasses import dataclass, field


@dataclass
class ExtractionConfig:
    """Configuration for feature extraction."""
    
    inputColumns: Optional[List[str]] = None
    outputPrefix: str = ""
    keepOriginal: bool = True
    nJobs: int = -1
    verbose: bool = True


@dataclass
class ExtractionResult:
    """Result of feature extraction."""
    
    success: bool
    extractedFeatures: Optional[pd.DataFrame]
    featureNames: List[str]
    nFeaturesExtracted: int
    extractionTime: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)


class BaseExtractor(ABC):
    """
    Abstract base class for feature extractors.
    
    All feature extractors should inherit from this class.
    """
    
    def __init__(self, config: Optional[ExtractionConfig] = None):
        """
        Initialize base extractor.
        
        Args:
            config: Extraction configuration
        """
        self.config = config or ExtractionConfig()
        self._extractedFeatureNames: List[str] = []
        
    @abstractmethod
    def extract(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Extract features from data.
        
        Args:
            data: Input DataFrame
            
        Returns:
            DataFrame with extracted features
        """
        pass
    
    @abstractmethod
    def getName(self) -> str:
        """Get extractor name."""
        pass
    
    @abstractmethod
    def getRequiredColumns(self) -> List[str]:
        """Get list of required input columns."""
        pass
    
    def getExtractedFeatureNames(self) -> List[str]:
        """Get names of extracted features."""
        return self._extractedFeatureNames.copy()
    
    def validateInput(self, data: pd.DataFrame) -> Tuple[bool, str]:
        """
        Validate input data.
        
        Args:
            data: Input DataFrame
            
        Returns:
            Tuple of (is_valid, error_message)
        """
        requiredCols = self.getRequiredColumns()
        missingCols = [c for c in requiredCols if c not in data.columns]
        
        if missingCols:
            return False, f"Missing required columns: {missingCols}"
            
        return True, ""
    
    def _addPrefix(self, featureName: str) -> str:
        """Add prefix to feature name."""
        if self.config.outputPrefix:
            return f"{self.config.outputPrefix}_{featureName}"
        return featureName
    
    def _log(self, message: str) -> None:
        """Log message if verbose."""
        if self.config.verbose:
            print(f"[{self.getName()}] {message}")
