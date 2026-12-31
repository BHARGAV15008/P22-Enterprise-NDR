"""
Data Encoder Module
===================
Handles encoding of categorical variables and labels.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Union
import pandas as pd
import numpy as np
from dataclasses import dataclass


@dataclass
class EncoderConfig:
    """Configuration for encoding operations."""
    
    targetColumn: str = "Label"
    categoricalColumns: Optional[List[str]] = None
    dropFirst: bool = False
    handleUnknown: str = "error"  # error, ignore, infrequent_if_exist
    minFrequency: Optional[float] = None
    maxCategories: Optional[int] = None


class BaseEncoder(ABC):
    """Abstract base class for encoders."""
    
    @abstractmethod
    def fit(self, data: pd.Series) -> "BaseEncoder":
        """Fit the encoder to data."""
        pass
    
    @abstractmethod
    def transform(self, data: pd.Series) -> Union[pd.Series, pd.DataFrame]:
        """Transform data using fitted encoder."""
        pass
    
    @abstractmethod
    def fitTransform(self, data: pd.Series) -> Union[pd.Series, pd.DataFrame]:
        """Fit and transform in one step."""
        pass
    
    @abstractmethod
    def inverseTransform(self, data: Union[pd.Series, np.ndarray]) -> pd.Series:
        """Inverse transform encoded data."""
        pass
    
    @abstractmethod
    def getName(self) -> str:
        """Get encoder name."""
        pass


class LabelEncoder(BaseEncoder):
    """
    Encode target labels with integer values.
    
    Maps each unique category to an integer starting from 0.
    """
    
    def __init__(self):
        self._classes: Optional[np.ndarray] = None
        self._classToInt: Dict[Any, int] = {}
        self._intToClass: Dict[int, Any] = {}
        
    def fit(self, data: pd.Series) -> "LabelEncoder":
        """
        Fit label encoder to data.
        
        Args:
            data: Series with labels
            
        Returns:
            Fitted encoder
        """
        self._classes = np.sort(data.dropna().unique())
        self._classToInt = {cls: idx for idx, cls in enumerate(self._classes)}
        self._intToClass = {idx: cls for cls, idx in self._classToInt.items()}
        return self
    
    def transform(self, data: pd.Series) -> pd.Series:
        """
        Transform labels to integers.
        
        Args:
            data: Series with labels
            
        Returns:
            Series with integer labels
        """
        if self._classes is None:
            raise ValueError("Encoder not fitted. Call fit() first.")
            
        return data.map(self._classToInt)
    
    def fitTransform(self, data: pd.Series) -> pd.Series:
        """Fit and transform in one step."""
        return self.fit(data).transform(data)
    
    def inverseTransform(self, data: Union[pd.Series, np.ndarray]) -> pd.Series:
        """
        Convert integers back to original labels.
        
        Args:
            data: Integer-encoded labels
            
        Returns:
            Original labels
        """
        if isinstance(data, np.ndarray):
            data = pd.Series(data)
        return data.map(self._intToClass)
    
    def getClasses(self) -> Optional[np.ndarray]:
        """Get the classes."""
        return self._classes
    
    def getMapping(self) -> Dict[Any, int]:
        """Get class to integer mapping."""
        return self._classToInt.copy()
    
    def getName(self) -> str:
        return "LabelEncoder"


class OneHotEncoder(BaseEncoder):
    """
    One-hot encode categorical variables.
    
    Creates binary columns for each category.
    """
    
    def __init__(
        self,
        dropFirst: bool = False,
        handleUnknown: str = "error",
        sparseOutput: bool = False
    ):
        """
        Initialize one-hot encoder.
        
        Args:
            dropFirst: Whether to drop first category (avoid multicollinearity)
            handleUnknown: How to handle unknown categories
            sparseOutput: Whether to return sparse matrix
        """
        self.dropFirst = dropFirst
        self.handleUnknown = handleUnknown
        self.sparseOutput = sparseOutput
        self._categories: Optional[List[Any]] = None
        self._columnName: Optional[str] = None
        
    def fit(self, data: pd.Series) -> "OneHotEncoder":
        """
        Fit one-hot encoder to data.
        
        Args:
            data: Categorical series
            
        Returns:
            Fitted encoder
        """
        self._columnName = data.name
        self._categories = sorted(data.dropna().unique().tolist())
        
        if self.dropFirst:
            self._categories = self._categories[1:]
            
        return self
    
    def transform(self, data: pd.Series) -> pd.DataFrame:
        """
        One-hot encode the data.
        
        Args:
            data: Categorical series
            
        Returns:
            DataFrame with binary columns
        """
        if self._categories is None:
            raise ValueError("Encoder not fitted. Call fit() first.")
            
        encodedCols = {
            f"{self._columnName}_{cat}": (data == cat).astype(int)
            for cat in self._categories
        }
        return pd.DataFrame(encodedCols, index=data.index)
    
    def fitTransform(self, data: pd.Series) -> pd.DataFrame:
        """Fit and transform in one step."""
        return self.fit(data).transform(data)
    
    def inverseTransform(self, data: Union[pd.DataFrame, np.ndarray]) -> pd.Series:
        """
        Convert one-hot encoded back to original.
        
        Args:
            data: One-hot encoded data
            
        Returns:
            Original categories
        """
        if isinstance(data, np.ndarray):
            data = pd.DataFrame(data)
            
        return data.idxmax(axis=1).str.replace(f"{self._columnName}_", "")
    
    def getCategories(self) -> Optional[List[Any]]:
        """Get the categories."""
        return self._categories
    
    def getName(self) -> str:
        return "OneHotEncoder"


class OrdinalEncoder(BaseEncoder):
    """
    Encode ordinal categories as integers.
    
    Similar to LabelEncoder but maintains order.
    """
    
    def __init__(self, categories: Optional[List[Any]] = None):
        """
        Initialize ordinal encoder.
        
        Args:
            categories: Ordered list of categories (auto-detected if None)
        """
        self._categories = categories
        self._mapping: Dict[Any, int] = {}
        
    def fit(self, data: pd.Series) -> "OrdinalEncoder":
        """
        Fit ordinal encoder to data.
        
        Args:
            data: Series with ordinal values
            
        Returns:
            Fitted encoder
        """
        if self._categories is None:
            self._categories = sorted(data.dropna().unique().tolist())
            
        self._mapping = {cat: idx for idx, cat in enumerate(self._categories)}
        return self
    
    def transform(self, data: pd.Series) -> pd.Series:
        """Transform ordinal data to integers."""
        if not self._mapping:
            raise ValueError("Encoder not fitted. Call fit() first.")
        return data.map(self._mapping)
    
    def fitTransform(self, data: pd.Series) -> pd.Series:
        """Fit and transform in one step."""
        return self.fit(data).transform(data)
    
    def inverseTransform(self, data: Union[pd.Series, np.ndarray]) -> pd.Series:
        """Convert integers back to ordinal values."""
        inverseMapping = {v: k for k, v in self._mapping.items()}
        if isinstance(data, np.ndarray):
            data = pd.Series(data)
        return data.map(inverseMapping)
    
    def getName(self) -> str:
        return "OrdinalEncoder"


class BinaryEncoder(BaseEncoder):
    """
    Encode categories as binary strings.
    
    More memory efficient than one-hot for high cardinality.
    """
    
    def __init__(self):
        self._categories: Optional[List[Any]] = None
        self._numBits: int = 0
        self._columnName: Optional[str] = None
        
    def fit(self, data: pd.Series) -> "BinaryEncoder":
        """Fit binary encoder to data."""
        self._columnName = data.name
        self._categories = sorted(data.dropna().unique().tolist())
        self._numBits = int(np.ceil(np.log2(len(self._categories) + 1)))
        return self
    
    def transform(self, data: pd.Series) -> pd.DataFrame:
        """Transform categories to binary representation."""
        if self._categories is None:
            raise ValueError("Encoder not fitted. Call fit() first.")
            
        # Map to integers
        catToInt = {cat: idx + 1 for idx, cat in enumerate(self._categories)}
        encoded = data.map(catToInt).fillna(0).astype(int)
        
        # Convert to binary columns
        result = pd.DataFrame(index=data.index)
        
        for bit in range(self._numBits):
            colName = f"{self._columnName}_bin_{bit}"
            result[colName] = (encoded >> bit) & 1
            
        return result
    
    def fitTransform(self, data: pd.Series) -> pd.DataFrame:
        """Fit and transform in one step."""
        return self.fit(data).transform(data)
    
    def inverseTransform(self, data: Union[pd.DataFrame, np.ndarray]) -> pd.Series:
        """Convert binary back to original categories."""
        if isinstance(data, np.ndarray):
            data = pd.DataFrame(data)
            
        # Convert binary columns to integer
        result = pd.Series(0, index=data.index)
        for bit, col in enumerate(data.columns):
            result += data[col].astype(int) << bit
            
        # Map back to categories
        intToCat = {idx + 1: cat for idx, cat in enumerate(self._categories)}
        intToCat[0] = None
        
        return result.map(intToCat)
    
    def getName(self) -> str:
        return "BinaryEncoder"


class TargetEncoder(BaseEncoder):
    """
    Encode categories with target mean.
    
    Useful for high cardinality categorical features.
    """
    
    def __init__(self, smoothing: float = 1.0):
        """
        Initialize target encoder.
        
        Args:
            smoothing: Smoothing factor for target mean
        """
        self.smoothing = smoothing
        self._mapping: Dict[Any, float] = {}
        self._globalMean: float = 0.0
        
    def fit(
        self,
        data: pd.Series,
        target: Optional[pd.Series] = None
    ) -> "TargetEncoder":
        """
        Fit target encoder to data.
        
        Args:
            data: Categorical series
            target: Target series (required for fitting)
            
        Returns:
            Fitted encoder
        """
        if target is None:
            raise ValueError("Target is required for TargetEncoder.fit()")
            
        self._globalMean = target.mean()
        
        # Calculate smoothed target mean per category
        grouped = pd.DataFrame({"feature": data, "target": target}).groupby("feature")["target"]
        counts = grouped.count()
        means = grouped.mean()
        
        smoothed = (counts * means + self.smoothing * self._globalMean) / (counts + self.smoothing)
        self._mapping = smoothed.to_dict()
        
        return self
    
    def transform(self, data: pd.Series) -> pd.Series:
        """Transform categories to target-encoded values."""
        if not self._mapping:
            raise ValueError("Encoder not fitted. Call fit() first.")
        return data.map(self._mapping).fillna(self._globalMean)
    
    def fitTransform(
        self,
        data: pd.Series,
        target: Optional[pd.Series] = None
    ) -> pd.Series:
        """Fit and transform in one step."""
        return self.fit(data, target).transform(data)
    
    def inverseTransform(self, data: Union[pd.Series, np.ndarray]) -> pd.Series:
        """Cannot inverse target encoding."""
        raise NotImplementedError("Target encoding is not invertible")
    
    def getName(self) -> str:
        return "TargetEncoder"


class DataEncoder:
    """
    Main encoder orchestrator.
    
    Manages encoding of multiple columns with different strategies.
    """
    
    def __init__(self, config: Optional[EncoderConfig] = None):
        """
        Initialize data encoder.
        
        Args:
            config: Encoding configuration
        """
        self.config = config or EncoderConfig()
        self._labelEncoder = LabelEncoder()
        self._columnEncoders: Dict[str, BaseEncoder] = {}
        
    def encodeTarget(
        self,
        data: pd.DataFrame,
        targetColumn: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Encode target column.
        
        Args:
            data: Input DataFrame
            targetColumn: Name of target column
            
        Returns:
            DataFrame with encoded target
        """
        df = data.copy()
        target = targetColumn or self.config.targetColumn
        
        if target in df.columns:
            df[target] = self._labelEncoder.fitTransform(df[target])
            
        return df
    
    def encodeCategorical(
        self,
        data: pd.DataFrame,
        columns: Optional[List[str]] = None,
        method: str = "onehot"
    ) -> pd.DataFrame:
        """
        Encode categorical columns.
        
        Args:
            data: Input DataFrame
            columns: Columns to encode
            method: Encoding method (onehot, label, ordinal, binary)
            
        Returns:
            DataFrame with encoded columns
        """
        df = data.copy()
        targetCols = columns or self.config.categoricalColumns
        
        if targetCols is None:
            targetCols = df.select_dtypes(include=["object", "category"]).columns.tolist()
            
        for col in targetCols:
            if col not in df.columns:
                continue
                
            encoder = self._getEncoder(method)
            encoded = encoder.fitTransform(df[col])
            
            self._columnEncoders[col] = encoder
            
            if isinstance(encoded, pd.DataFrame):
                df = df.drop(columns=[col], errors='ignore')
                df = pd.concat([df, encoded], axis=1)
            else:
                df[col] = encoded
                
        return df
    
    def _getEncoder(self, method: str) -> BaseEncoder:
        """Get encoder instance by method name."""
        encoders = {
            "label": LabelEncoder(),
            "onehot": OneHotEncoder(dropFirst=self.config.dropFirst),
            "ordinal": OrdinalEncoder(),
            "binary": BinaryEncoder()
        }
        
        if method not in encoders:
            raise ValueError(f"Unknown encoding method: {method}")
            
        return encoders[method]
    
    def getLabelMapping(self) -> Dict[Any, int]:
        """Get target label mapping."""
        return self._labelEncoder.getMapping()
    
    def getClasses(self) -> Optional[np.ndarray]:
        """Get target classes."""
        return self._labelEncoder.getClasses()
