"""
Data Cleaner Module
===================
Handles cleaning of network traffic data including missing values,
duplicates, and outliers.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple, Union
import pandas as pd
import numpy as np
from dataclasses import dataclass, field


@dataclass
class CleaningConfig:
    """Configuration for data cleaning operations."""
    
    handleMissing: str = "drop"  # drop, mean, median, mode, constant, ffill, bfill
    fillValue: Any = 0
    handleInfinite: str = "replace"  # replace, drop
    infiniteReplaceValue: float = 0.0
    removeDuplicates: bool = True
    duplicateSubset: Optional[List[str]] = None
    removeConstantColumns: bool = True
    outlierMethod: Optional[str] = None  # iqr, zscore, isolation_forest
    outlierThreshold: float = 3.0
    columns: Optional[List[str]] = None


@dataclass
class CleaningResult:
    """Result of cleaning operations."""
    
    data: pd.DataFrame
    originalShape: Tuple[int, int]
    cleanedShape: Tuple[int, int]
    droppedRows: int
    droppedColumns: int
    operations: List[Dict[str, Any]]
    warnings: List[str] = field(default_factory=list)


class BaseCleaner(ABC):
    """Abstract base class for data cleaners."""
    
    @abstractmethod
    def clean(self, data: pd.DataFrame, **kwargs) -> pd.DataFrame:
        """Clean the data."""
        pass
    
    @abstractmethod
    def getName(self) -> str:
        """Get the cleaner name."""
        pass


class MissingValueCleaner(BaseCleaner):
    """Handles missing values in data."""
    
    def __init__(self, strategy: str = "drop", fillValue: Any = 0):
        """
        Initialize missing value cleaner.
        
        Args:
            strategy: How to handle missing values
            fillValue: Value to use for constant filling
        """
        self.strategy = strategy
        self.fillValue = fillValue
        
    def clean(
        self,
        data: pd.DataFrame,
        columns: Optional[List[str]] = None,
        **kwargs
    ) -> pd.DataFrame:
        """
        Clean missing values from data.
        
        Args:
            data: Input DataFrame
            columns: Columns to clean (None for all)
            
        Returns:
            Cleaned DataFrame
        """
        df = data.copy()
        targetCols = columns or df.columns.tolist()
        
        if self.strategy == "drop":
            df = df.dropna(subset=targetCols)
            
        elif self.strategy == "mean":
            numericCols = df[targetCols].select_dtypes(include=[np.number]).columns
            df[numericCols] = df[numericCols].fillna(df[numericCols].mean())
            
        elif self.strategy == "median":
            numericCols = df[targetCols].select_dtypes(include=[np.number]).columns
            df[numericCols] = df[numericCols].fillna(df[numericCols].median())
            
        elif self.strategy == "mode":
            for col in targetCols:
                if df[col].isnull().any():
                    mode = df[col].mode()
                    if len(mode) > 0:
                        df[col] = df[col].fillna(mode[0])
                        
        elif self.strategy == "constant":
            df[targetCols] = df[targetCols].fillna(self.fillValue)
            
        elif self.strategy == "ffill":
            df[targetCols] = df[targetCols].ffill()
            
        elif self.strategy == "bfill":
            df[targetCols] = df[targetCols].bfill()
            
        return df
    
    def getName(self) -> str:
        return f"MissingValueCleaner({self.strategy})"


class InfiniteValueCleaner(BaseCleaner):
    """Handles infinite values in data."""
    
    def __init__(self, strategy: str = "replace", replaceValue: float = 0.0):
        """
        Initialize infinite value cleaner.
        
        Args:
            strategy: How to handle infinite values (replace, drop)
            replaceValue: Value to replace infinites with
        """
        self.strategy = strategy
        self.replaceValue = replaceValue
        
    def clean(
        self,
        data: pd.DataFrame,
        columns: Optional[List[str]] = None,
        **kwargs
    ) -> pd.DataFrame:
        """
        Clean infinite values from data.
        
        Args:
            data: Input DataFrame
            columns: Columns to clean
            
        Returns:
            Cleaned DataFrame
        """
        df = data.copy()
        numericCols = columns or df.select_dtypes(include=[np.number]).columns.tolist()
        
        if self.strategy == "replace":
            for col in numericCols:
                df[col] = df[col].replace([np.inf, -np.inf], self.replaceValue)
                
        elif self.strategy == "drop":
            mask = ~df[numericCols].isin([np.inf, -np.inf]).any(axis=1)
            df = df[mask]
            
        return df
    
    def getName(self) -> str:
        return f"InfiniteValueCleaner({self.strategy})"


class DuplicateCleaner(BaseCleaner):
    """Handles duplicate rows in data."""
    
    def __init__(self, subset: Optional[List[str]] = None, keep: str = "first"):
        """
        Initialize duplicate cleaner.
        
        Args:
            subset: Columns to consider for duplicates
            keep: Which duplicates to keep (first, last, False)
        """
        self.subset = subset
        self.keep = keep
        
    def clean(
        self,
        data: pd.DataFrame,
        **kwargs
    ) -> pd.DataFrame:
        """
        Remove duplicate rows.
        
        Args:
            data: Input DataFrame
            
        Returns:
            DataFrame with duplicates removed
        """
        return data.drop_duplicates(subset=self.subset, keep=self.keep)
    
    def getName(self) -> str:
        return "DuplicateCleaner"


class ConstantColumnCleaner(BaseCleaner):
    """Removes columns with constant values."""
    
    def __init__(self, threshold: float = 0.0):
        """
        Initialize constant column cleaner.
        
        Args:
            threshold: Variance threshold (0 for exact constants)
        """
        self.threshold = threshold
        
    def clean(
        self,
        data: pd.DataFrame,
        **kwargs
    ) -> pd.DataFrame:
        """
        Remove constant columns.
        
        Args:
            data: Input DataFrame
            
        Returns:
            DataFrame with constant columns removed
        """
        df = data.copy()
        
        # Find constant columns
        if self.threshold == 0:
            constantCols = [col for col in df.columns if df[col].nunique() <= 1]
        else:
            numericCols = df.select_dtypes(include=[np.number]).columns
            variances = df[numericCols].var()
            constantCols = variances[variances <= self.threshold].index.tolist()
            
        return df.drop(columns=constantCols, errors='ignore')
    
    def getName(self) -> str:
        return "ConstantColumnCleaner"


class OutlierCleaner(BaseCleaner):
    """Handles outliers in data."""
    
    def __init__(
        self,
        method: str = "iqr",
        threshold: float = 1.5,
        action: str = "clip"
    ):
        """
        Initialize outlier cleaner.
        
        Args:
            method: Detection method (iqr, zscore)
            threshold: Threshold for outlier detection
            action: What to do with outliers (clip, drop, replace)
        """
        self.method = method
        self.threshold = threshold
        self.action = action
        
    def clean(
        self,
        data: pd.DataFrame,
        columns: Optional[List[str]] = None,
        **kwargs
    ) -> pd.DataFrame:
        """
        Handle outliers in data.
        
        Args:
            data: Input DataFrame
            columns: Columns to check for outliers
            
        Returns:
            DataFrame with outliers handled
        """
        df = data.copy()
        numericCols = columns or df.select_dtypes(include=[np.number]).columns.tolist()
        
        for col in numericCols:
            if self.method == "iqr":
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lowerBound = Q1 - self.threshold * IQR
                upperBound = Q3 + self.threshold * IQR
                
            elif self.method == "zscore":
                mean = df[col].mean()
                std = df[col].std()
                lowerBound = mean - self.threshold * std
                upperBound = mean + self.threshold * std
            else:
                continue
                
            if self.action == "clip":
                df[col] = df[col].clip(lower=lowerBound, upper=upperBound)
                
            elif self.action == "drop":
                mask = (df[col] >= lowerBound) & (df[col] <= upperBound)
                df = df[mask]
                
            elif self.action == "replace":
                median = df[col].median()
                mask = (df[col] < lowerBound) | (df[col] > upperBound)
                df.loc[mask, col] = median
                
        return df
    
    def getName(self) -> str:
        return f"OutlierCleaner({self.method})"


class DataCleaner:
    """
    Main data cleaning orchestrator.
    
    Combines multiple cleaning operations into a pipeline.
    """
    
    def __init__(self, config: Optional[CleaningConfig] = None):
        """
        Initialize data cleaner.
        
        Args:
            config: Cleaning configuration
        """
        self.config = config or CleaningConfig()
        self._cleaners: List[BaseCleaner] = []
        self._buildPipeline()
        
    def _buildPipeline(self) -> None:
        """Build cleaning pipeline from config."""
        self._cleaners = []
        
        # Add cleaners based on config
        if self.config.handleMissing:
            self._cleaners.append(
                MissingValueCleaner(
                    self.config.handleMissing,
                    self.config.fillValue
                )
            )
            
        if self.config.handleInfinite:
            self._cleaners.append(
                InfiniteValueCleaner(
                    self.config.handleInfinite,
                    self.config.infiniteReplaceValue
                )
            )
            
        if self.config.removeDuplicates:
            self._cleaners.append(
                DuplicateCleaner(subset=self.config.duplicateSubset)
            )
            
        if self.config.removeConstantColumns:
            self._cleaners.append(ConstantColumnCleaner())
            
        if self.config.outlierMethod:
            self._cleaners.append(
                OutlierCleaner(
                    method=self.config.outlierMethod,
                    threshold=self.config.outlierThreshold
                )
            )
    
    def clean(self, data: pd.DataFrame) -> CleaningResult:
        """
        Apply all cleaning operations.
        
        Args:
            data: Input DataFrame
            
        Returns:
            CleaningResult with cleaned data and metadata
        """
        df = data.copy()
        originalShape = df.shape
        operations = []
        warnings = []
        
        for cleaner in self._cleaners:
            preShape = df.shape
            df = cleaner.clean(df, columns=self.config.columns)
            postShape = df.shape
            
            operations.append({
                "cleaner": cleaner.getName(),
                "rowsBefore": preShape[0],
                "rowsAfter": postShape[0],
                "colsBefore": preShape[1],
                "colsAfter": postShape[1]
            })
            
        return CleaningResult(
            data=df,
            originalShape=originalShape,
            cleanedShape=df.shape,
            droppedRows=originalShape[0] - df.shape[0],
            droppedColumns=originalShape[1] - df.shape[1],
            operations=operations,
            warnings=warnings
        )
    
    def addCleaner(self, cleaner: BaseCleaner) -> None:
        """Add a custom cleaner to the pipeline."""
        self._cleaners.append(cleaner)
        
    def getCleaners(self) -> List[str]:
        """Get list of active cleaners."""
        return [c.getName() for c in self._cleaners]
