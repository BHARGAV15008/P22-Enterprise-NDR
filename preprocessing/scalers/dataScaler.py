"""
Data Scaler Module
==================
Handles scaling and normalization of numeric features.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Union
import pandas as pd
import numpy as np
from dataclasses import dataclass


@dataclass
class ScalerConfig:
    """Configuration for scaling operations."""
    
    columns: Optional[List[str]] = None
    method: str = "standard"  # standard, minmax, robust, maxabs, power, quantile
    withMean: bool = True
    withStd: bool = True
    featureRange: tuple = (0, 1)
    quantileRange: tuple = (25.0, 75.0)


class BaseScaler(ABC):
    """Abstract base class for scalers."""
    
    def __init__(self):
        self._isFitted: bool = False
        self._params: Dict[str, Any] = {}
        
    @abstractmethod
    def fit(self, data: Union[pd.DataFrame, np.ndarray]) -> "BaseScaler":
        """Fit the scaler to data."""
        pass
    
    @abstractmethod
    def transform(self, data: Union[pd.DataFrame, np.ndarray]) -> Union[pd.DataFrame, np.ndarray]:
        """Transform data using fitted scaler."""
        pass
    
    @abstractmethod
    def inverseTransform(self, data: Union[pd.DataFrame, np.ndarray]) -> Union[pd.DataFrame, np.ndarray]:
        """Inverse transform scaled data."""
        pass
    
    def fitTransform(self, data: Union[pd.DataFrame, np.ndarray]) -> Union[pd.DataFrame, np.ndarray]:
        """Fit and transform in one step."""
        return self.fit(data).transform(data)
    
    @abstractmethod
    def getName(self) -> str:
        """Get scaler name."""
        pass
    
    def getParams(self) -> Dict[str, Any]:
        """Get fitted parameters."""
        return self._params.copy()


class StandardScaler(BaseScaler):
    """
    Standardize features by removing mean and scaling to unit variance.
    
    z = (x - mean) / std
    """
    
    def __init__(self, withMean: bool = True, withStd: bool = True):
        """
        Initialize standard scaler.
        
        Args:
            withMean: Whether to center data
            withStd: Whether to scale to unit variance
        """
        super().__init__()
        self.withMean = withMean
        self.withStd = withStd
        
    def fit(self, data: Union[pd.DataFrame, np.ndarray]) -> "StandardScaler":
        """
        Fit scaler to data.
        
        Args:
            data: Input data
            
        Returns:
            Fitted scaler
        """
        if isinstance(data, pd.DataFrame):
            data = data.values
            
        self._params["mean"] = np.nanmean(data, axis=0) if self.withMean else 0
        self._params["std"] = np.nanstd(data, axis=0) if self.withStd else 1
        
        # Avoid division by zero
        self._params["std"] = np.where(
            self._params["std"] == 0, 1, self._params["std"]
        )
        
        self._isFitted = True
        return self
    
    def transform(self, data: Union[pd.DataFrame, np.ndarray]) -> Union[pd.DataFrame, np.ndarray]:
        """
        Transform data.
        
        Args:
            data: Input data
            
        Returns:
            Scaled data
        """
        if not self._isFitted:
            raise ValueError("Scaler not fitted. Call fit() first.")
            
        isDataFrame = isinstance(data, pd.DataFrame)
        columns = data.columns if isDataFrame else None
        index = data.index if isDataFrame else None
        
        if isDataFrame:
            data = data.values
            
        scaled = (data - self._params["mean"]) / self._params["std"]
        
        if isDataFrame:
            return pd.DataFrame(scaled, columns=columns, index=index)
        return scaled
    
    def inverseTransform(self, data: Union[pd.DataFrame, np.ndarray]) -> Union[pd.DataFrame, np.ndarray]:
        """
        Inverse transform scaled data.
        
        Args:
            data: Scaled data
            
        Returns:
            Original scale data
        """
        if not self._isFitted:
            raise ValueError("Scaler not fitted. Call fit() first.")
            
        isDataFrame = isinstance(data, pd.DataFrame)
        columns = data.columns if isDataFrame else None
        index = data.index if isDataFrame else None
        
        if isDataFrame:
            data = data.values
            
        original = data * self._params["std"] + self._params["mean"]
        
        if isDataFrame:
            return pd.DataFrame(original, columns=columns, index=index)
        return original
    
    def getName(self) -> str:
        return "StandardScaler"


class MinMaxScaler(BaseScaler):
    """
    Scale features to a given range.
    
    x_scaled = (x - min) / (max - min) * (max_range - min_range) + min_range
    """
    
    def __init__(self, featureRange: tuple = (0, 1)):
        """
        Initialize min-max scaler.
        
        Args:
            featureRange: Desired range of transformed data
        """
        super().__init__()
        self.featureRange = featureRange
        
    def fit(self, data: Union[pd.DataFrame, np.ndarray]) -> "MinMaxScaler":
        """Fit scaler to data."""
        if isinstance(data, pd.DataFrame):
            data = data.values
            
        self._params["dataMin"] = np.nanmin(data, axis=0)
        self._params["dataMax"] = np.nanmax(data, axis=0)
        self._params["dataRange"] = self._params["dataMax"] - self._params["dataMin"]
        
        # Avoid division by zero
        self._params["dataRange"] = np.where(
            self._params["dataRange"] == 0, 1, self._params["dataRange"]
        )
        
        self._isFitted = True
        return self
    
    def transform(self, data: Union[pd.DataFrame, np.ndarray]) -> Union[pd.DataFrame, np.ndarray]:
        """Transform data to feature range."""
        if not self._isFitted:
            raise ValueError("Scaler not fitted. Call fit() first.")
            
        isDataFrame = isinstance(data, pd.DataFrame)
        columns = data.columns if isDataFrame else None
        index = data.index if isDataFrame else None
        
        if isDataFrame:
            data = data.values
            
        # Scale to [0, 1]
        scaled = (data - self._params["dataMin"]) / self._params["dataRange"]
        
        # Scale to feature range
        minR, maxR = self.featureRange
        scaled = scaled * (maxR - minR) + minR
        
        if isDataFrame:
            return pd.DataFrame(scaled, columns=columns, index=index)
        return scaled
    
    def inverseTransform(self, data: Union[pd.DataFrame, np.ndarray]) -> Union[pd.DataFrame, np.ndarray]:
        """Inverse transform scaled data."""
        if not self._isFitted:
            raise ValueError("Scaler not fitted. Call fit() first.")
            
        isDataFrame = isinstance(data, pd.DataFrame)
        columns = data.columns if isDataFrame else None
        index = data.index if isDataFrame else None
        
        if isDataFrame:
            data = data.values
            
        minR, maxR = self.featureRange
        
        # Reverse feature range scaling
        original = (data - minR) / (maxR - minR)
        
        # Reverse min-max scaling
        original = original * self._params["dataRange"] + self._params["dataMin"]
        
        if isDataFrame:
            return pd.DataFrame(original, columns=columns, index=index)
        return original
    
    def getName(self) -> str:
        return "MinMaxScaler"


class RobustScaler(BaseScaler):
    """
    Scale features using statistics that are robust to outliers.
    
    Uses median and IQR instead of mean and std.
    """
    
    def __init__(self, quantileRange: tuple = (25.0, 75.0), withCentering: bool = True):
        """
        Initialize robust scaler.
        
        Args:
            quantileRange: Quantile range used to calculate IQR
            withCentering: Whether to center data
        """
        super().__init__()
        self.quantileRange = quantileRange
        self.withCentering = withCentering
        
    def fit(self, data: Union[pd.DataFrame, np.ndarray]) -> "RobustScaler":
        """Fit scaler to data."""
        if isinstance(data, pd.DataFrame):
            data = data.values
            
        self._params["median"] = np.nanmedian(data, axis=0) if self.withCentering else 0
        
        q1 = np.nanpercentile(data, self.quantileRange[0], axis=0)
        q3 = np.nanpercentile(data, self.quantileRange[1], axis=0)
        self._params["iqr"] = q3 - q1
        
        # Avoid division by zero
        self._params["iqr"] = np.where(
            self._params["iqr"] == 0, 1, self._params["iqr"]
        )
        
        self._isFitted = True
        return self
    
    def transform(self, data: Union[pd.DataFrame, np.ndarray]) -> Union[pd.DataFrame, np.ndarray]:
        """Transform data using robust scaling."""
        if not self._isFitted:
            raise ValueError("Scaler not fitted. Call fit() first.")
            
        isDataFrame = isinstance(data, pd.DataFrame)
        columns = data.columns if isDataFrame else None
        index = data.index if isDataFrame else None
        
        if isDataFrame:
            data = data.values
            
        scaled = (data - self._params["median"]) / self._params["iqr"]
        
        if isDataFrame:
            return pd.DataFrame(scaled, columns=columns, index=index)
        return scaled
    
    def inverseTransform(self, data: Union[pd.DataFrame, np.ndarray]) -> Union[pd.DataFrame, np.ndarray]:
        """Inverse transform scaled data."""
        if not self._isFitted:
            raise ValueError("Scaler not fitted. Call fit() first.")
            
        isDataFrame = isinstance(data, pd.DataFrame)
        columns = data.columns if isDataFrame else None
        index = data.index if isDataFrame else None
        
        if isDataFrame:
            data = data.values
            
        original = data * self._params["iqr"] + self._params["median"]
        
        if isDataFrame:
            return pd.DataFrame(original, columns=columns, index=index)
        return original
    
    def getName(self) -> str:
        return "RobustScaler"


class MaxAbsScaler(BaseScaler):
    """
    Scale each feature by its maximum absolute value.
    
    Does not shift/center the data, preserving sparsity.
    """
    
    def __init__(self):
        super().__init__()
        
    def fit(self, data: Union[pd.DataFrame, np.ndarray]) -> "MaxAbsScaler":
        """Fit scaler to data."""
        if isinstance(data, pd.DataFrame):
            data = data.values
            
        self._params["maxAbs"] = np.nanmax(np.abs(data), axis=0)
        
        # Avoid division by zero
        self._params["maxAbs"] = np.where(
            self._params["maxAbs"] == 0, 1, self._params["maxAbs"]
        )
        
        self._isFitted = True
        return self
    
    def transform(self, data: Union[pd.DataFrame, np.ndarray]) -> Union[pd.DataFrame, np.ndarray]:
        """Transform data by scaling by max absolute value."""
        if not self._isFitted:
            raise ValueError("Scaler not fitted. Call fit() first.")
            
        isDataFrame = isinstance(data, pd.DataFrame)
        columns = data.columns if isDataFrame else None
        index = data.index if isDataFrame else None
        
        if isDataFrame:
            data = data.values
            
        scaled = data / self._params["maxAbs"]
        
        if isDataFrame:
            return pd.DataFrame(scaled, columns=columns, index=index)
        return scaled
    
    def inverseTransform(self, data: Union[pd.DataFrame, np.ndarray]) -> Union[pd.DataFrame, np.ndarray]:
        """Inverse transform scaled data."""
        if not self._isFitted:
            raise ValueError("Scaler not fitted. Call fit() first.")
            
        isDataFrame = isinstance(data, pd.DataFrame)
        columns = data.columns if isDataFrame else None
        index = data.index if isDataFrame else None
        
        if isDataFrame:
            data = data.values
            
        original = data * self._params["maxAbs"]
        
        if isDataFrame:
            return pd.DataFrame(original, columns=columns, index=index)
        return original
    
    def getName(self) -> str:
        return "MaxAbsScaler"


class DataScaler:
    """
    Main scaler orchestrator.
    
    Provides unified interface for different scaling methods.
    """
    
    _scalerRegistry: Dict[str, type] = {
        "standard": StandardScaler,
        "minmax": MinMaxScaler,
        "robust": RobustScaler,
        "maxabs": MaxAbsScaler
    }
    
    def __init__(self, config: Optional[ScalerConfig] = None):
        """
        Initialize data scaler.
        
        Args:
            config: Scaling configuration
        """
        self.config = config or ScalerConfig()
        self._scaler: Optional[BaseScaler] = None
        self._columns: Optional[List[str]] = None
        
    def fit(
        self,
        data: pd.DataFrame,
        columns: Optional[List[str]] = None
    ) -> "DataScaler":
        """
        Fit scaler to data.
        
        Args:
            data: Input DataFrame
            columns: Columns to scale
            
        Returns:
            Fitted scaler
        """
        self._columns = columns or self.config.columns
        
        if self._columns is None:
            self._columns = data.select_dtypes(include=[np.number]).columns.tolist()
            
        # Get scaler instance
        method = self.config.method.lower()
        if method not in self._scalerRegistry:
            raise ValueError(f"Unknown scaling method: {method}")
            
        self._scaler = self._getScaler(method)
        self._scaler.fit(data[self._columns])
        
        return self
    
    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Transform data.
        
        Args:
            data: Input DataFrame
            
        Returns:
            Scaled DataFrame
        """
        if self._scaler is None:
            raise ValueError("Scaler not fitted. Call fit() first.")
            
        df = data.copy()
        df[self._columns] = self._scaler.transform(data[self._columns])
        return df
    
    def fitTransform(
        self,
        data: pd.DataFrame,
        columns: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """Fit and transform in one step."""
        return self.fit(data, columns).transform(data)
    
    def inverseTransform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Inverse transform scaled data."""
        if self._scaler is None:
            raise ValueError("Scaler not fitted. Call fit() first.")
            
        df = data.copy()
        df[self._columns] = self._scaler.inverseTransform(data[self._columns])
        return df
    
    def _getScaler(self, method: str) -> BaseScaler:
        """Get scaler instance based on method."""
        if method == "standard":
            return StandardScaler(
                withMean=self.config.withMean,
                withStd=self.config.withStd
            )
        elif method == "minmax":
            return MinMaxScaler(featureRange=self.config.featureRange)
        elif method == "robust":
            return RobustScaler(quantileRange=self.config.quantileRange)
        elif method == "maxabs":
            return MaxAbsScaler()
        else:
            return self._scalerRegistry[method]()
    
    def getParams(self) -> Dict[str, Any]:
        """Get scaler parameters."""
        if self._scaler is None:
            return {}
        return self._scaler.getParams()
    
    @classmethod
    def getAvailableMethods(cls) -> List[str]:
        """Get available scaling methods."""
        return list(cls._scalerRegistry.keys())
