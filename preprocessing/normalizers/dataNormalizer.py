"""
Data Normalizer Module
======================
Handles normalization of features to unit norm.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Union
import pandas as pd
import numpy as np
from dataclasses import dataclass


@dataclass
class NormalizerConfig:
    """Configuration for normalization operations."""
    
    columns: Optional[List[str]] = None
    norm: str = "l2"  # l1, l2, max
    axis: int = 1  # 0 = normalize features, 1 = normalize samples


class BaseNormalizer(ABC):
    """Abstract base class for normalizers."""
    
    def __init__(self):
        self._isFitted: bool = False
        self._params: Dict[str, Any] = {}
        
    @abstractmethod
    def transform(self, data: Union[pd.DataFrame, np.ndarray]) -> Union[pd.DataFrame, np.ndarray]:
        """Transform data by normalizing."""
        pass
    
    @abstractmethod
    def getName(self) -> str:
        """Get normalizer name."""
        pass


class L1Normalizer(BaseNormalizer):
    """
    Normalize samples/features to unit L1 norm.
    
    L1 norm = sum of absolute values
    """
    
    def __init__(self, axis: int = 1):
        """
        Initialize L1 normalizer.
        
        Args:
            axis: Axis along which to normalize (0=features, 1=samples)
        """
        super().__init__()
        self.axis = axis
        
    def transform(self, data: Union[pd.DataFrame, np.ndarray]) -> Union[pd.DataFrame, np.ndarray]:
        """
        Normalize data to unit L1 norm.
        
        Args:
            data: Input data
            
        Returns:
            Normalized data
        """
        isDataFrame = isinstance(data, pd.DataFrame)
        columns = data.columns if isDataFrame else None
        index = data.index if isDataFrame else None
        
        if isDataFrame:
            data = data.values.astype(np.float64)
        else:
            data = np.asarray(data, dtype=np.float64)
            
        # Compute L1 norm
        norms = np.sum(np.abs(data), axis=self.axis, keepdims=True)
        norms = np.where(norms == 0, 1, norms)  # Avoid division by zero
        
        normalized = data / norms
        
        if isDataFrame:
            return pd.DataFrame(normalized, columns=columns, index=index)
        return normalized
    
    def getName(self) -> str:
        return "L1Normalizer"


class L2Normalizer(BaseNormalizer):
    """
    Normalize samples/features to unit L2 norm (Euclidean norm).
    
    L2 norm = sqrt(sum of squares)
    """
    
    def __init__(self, axis: int = 1):
        """
        Initialize L2 normalizer.
        
        Args:
            axis: Axis along which to normalize (0=features, 1=samples)
        """
        super().__init__()
        self.axis = axis
        
    def transform(self, data: Union[pd.DataFrame, np.ndarray]) -> Union[pd.DataFrame, np.ndarray]:
        """
        Normalize data to unit L2 norm.
        
        Args:
            data: Input data
            
        Returns:
            Normalized data
        """
        isDataFrame = isinstance(data, pd.DataFrame)
        columns = data.columns if isDataFrame else None
        index = data.index if isDataFrame else None
        
        if isDataFrame:
            data = data.values.astype(np.float64)
        else:
            data = np.asarray(data, dtype=np.float64)
            
        # Compute L2 norm
        norms = np.sqrt(np.sum(data ** 2, axis=self.axis, keepdims=True))
        norms = np.where(norms == 0, 1, norms)  # Avoid division by zero
        
        normalized = data / norms
        
        if isDataFrame:
            return pd.DataFrame(normalized, columns=columns, index=index)
        return normalized
    
    def getName(self) -> str:
        return "L2Normalizer"


class MaxNormalizer(BaseNormalizer):
    """
    Normalize samples/features by maximum absolute value.
    
    Scales values to [-1, 1] range.
    """
    
    def __init__(self, axis: int = 1):
        """
        Initialize Max normalizer.
        
        Args:
            axis: Axis along which to normalize (0=features, 1=samples)
        """
        super().__init__()
        self.axis = axis
        
    def transform(self, data: Union[pd.DataFrame, np.ndarray]) -> Union[pd.DataFrame, np.ndarray]:
        """
        Normalize data by max absolute value.
        
        Args:
            data: Input data
            
        Returns:
            Normalized data
        """
        isDataFrame = isinstance(data, pd.DataFrame)
        columns = data.columns if isDataFrame else None
        index = data.index if isDataFrame else None
        
        if isDataFrame:
            data = data.values.astype(np.float64)
        else:
            data = np.asarray(data, dtype=np.float64)
            
        # Compute max absolute value
        maxAbs = np.max(np.abs(data), axis=self.axis, keepdims=True)
        maxAbs = np.where(maxAbs == 0, 1, maxAbs)  # Avoid division by zero
        
        normalized = data / maxAbs
        
        if isDataFrame:
            return pd.DataFrame(normalized, columns=columns, index=index)
        return normalized
    
    def getName(self) -> str:
        return "MaxNormalizer"


class PowerTransformNormalizer(BaseNormalizer):
    """
    Apply power transform (Box-Cox or Yeo-Johnson) for normalization.
    
    Makes data more Gaussian-like.
    """
    
    def __init__(self, method: str = "yeo-johnson", standardize: bool = True):
        """
        Initialize power transform normalizer.
        
        Args:
            method: 'box-cox' (positive data only) or 'yeo-johnson' (any data)
            standardize: Whether to standardize output
        """
        super().__init__()
        self.method = method
        self.standardize = standardize
        self._lambdas: Optional[np.ndarray] = None
        self._means: Optional[np.ndarray] = None
        self._stds: Optional[np.ndarray] = None
        
    def fit(self, data: Union[pd.DataFrame, np.ndarray]) -> "PowerTransformNormalizer":
        """
        Fit power transform parameters.
        
        Args:
            data: Input data
            
        Returns:
            Fitted normalizer
        """
        if isinstance(data, pd.DataFrame):
            data = data.values.astype(np.float64)
        else:
            data = np.asarray(data, dtype=np.float64)
            
        nFeatures = data.shape[1]
        self._lambdas = np.zeros(nFeatures)
        
        for i in range(nFeatures):
            col = data[:, i]
            self._lambdas[i] = self._estimateLambda(col)
            
        self._isFitted = True
        return self
    
    def transform(self, data: Union[pd.DataFrame, np.ndarray]) -> Union[pd.DataFrame, np.ndarray]:
        """
        Apply power transform.
        
        Args:
            data: Input data
            
        Returns:
            Transformed data
        """
        isDataFrame = isinstance(data, pd.DataFrame)
        columns = data.columns if isDataFrame else None
        index = data.index if isDataFrame else None
        
        if isDataFrame:
            data = data.values.astype(np.float64)
        else:
            data = np.asarray(data, dtype=np.float64)
            
        if not self._isFitted:
            self.fit(data)
            
        nFeatures = data.shape[1]
        transformed = np.zeros_like(data)
        
        for i in range(nFeatures):
            transformed[:, i] = self._applyTransform(data[:, i], self._lambdas[i])
            
        if self.standardize:
            mean = np.nanmean(transformed, axis=0)
            std = np.nanstd(transformed, axis=0)
            std = np.where(std == 0, 1, std)
            transformed = (transformed - mean) / std
            
        if isDataFrame:
            return pd.DataFrame(transformed, columns=columns, index=index)
        return transformed
    
    def _estimateLambda(self, data: np.ndarray) -> float:
        """Estimate optimal lambda for power transform."""
        # Simplified lambda estimation using MLE
        # In production, use scipy.stats.boxcox or yeojohnson
        data = data[~np.isnan(data)]
        
        if self.method == "box-cox":
            if np.any(data <= 0):
                raise ValueError("Box-Cox requires positive data")
            # Simple estimation
            return 0.0  # Log transform
        else:
            # Yeo-Johnson
            return 0.0  # Simplified
            
    def _applyTransform(self, x: np.ndarray, lmbda: float) -> np.ndarray:
        """Apply power transform with given lambda."""
        if self.method == "yeo-johnson":
            return self._yeoJohnsonTransform(x, lmbda)
        else:
            return self._boxCoxTransform(x, lmbda)
            
    def _yeoJohnsonTransform(self, x: np.ndarray, lmbda: float) -> np.ndarray:
        """Apply Yeo-Johnson transform."""
        transformed = np.zeros_like(x)
        pos = x >= 0
        
        if np.abs(lmbda) < 1e-10:
            transformed[pos] = np.log1p(x[pos])
        else:
            transformed[pos] = ((x[pos] + 1) ** lmbda - 1) / lmbda
            
        if np.abs(lmbda - 2) < 1e-10:
            transformed[~pos] = -np.log1p(-x[~pos])
        else:
            transformed[~pos] = -((-x[~pos] + 1) ** (2 - lmbda) - 1) / (2 - lmbda)
            
        return transformed
    
    def _boxCoxTransform(self, x: np.ndarray, lmbda: float) -> np.ndarray:
        """Apply Box-Cox transform."""
        if np.abs(lmbda) < 1e-10:
            return np.log(x)
        else:
            return (x ** lmbda - 1) / lmbda
            
    def getName(self) -> str:
        return "PowerTransformNormalizer"


class QuantileNormalizer(BaseNormalizer):
    """
    Transform features to follow a uniform or normal distribution.
    
    Maps values to their quantile ranks.
    """
    
    def __init__(self, outputDistribution: str = "uniform", nQuantiles: int = 1000):
        """
        Initialize quantile normalizer.
        
        Args:
            outputDistribution: 'uniform' or 'normal'
            nQuantiles: Number of quantiles to use
        """
        super().__init__()
        self.outputDistribution = outputDistribution
        self.nQuantiles = nQuantiles
        self._quantiles: Optional[np.ndarray] = None
        self._references: Optional[np.ndarray] = None
        
    def fit(self, data: Union[pd.DataFrame, np.ndarray]) -> "QuantileNormalizer":
        """
        Fit quantile transform.
        
        Args:
            data: Input data
            
        Returns:
            Fitted normalizer
        """
        if isinstance(data, pd.DataFrame):
            data = data.values.astype(np.float64)
        else:
            data = np.asarray(data, dtype=np.float64)
            
        nSamples, nFeatures = data.shape
        self._quantiles = np.zeros((min(self.nQuantiles, nSamples), nFeatures))
        
        for i in range(nFeatures):
            col = data[:, i]
            col = col[~np.isnan(col)]
            self._quantiles[:, i] = np.percentile(
                col,
                np.linspace(0, 100, self._quantiles.shape[0])
            )
            
        # Generate reference distribution
        if self.outputDistribution == "uniform":
            self._references = np.linspace(0, 1, self._quantiles.shape[0])
        else:
            from scipy import stats
            self._references = stats.norm.ppf(
                np.linspace(0.001, 0.999, self._quantiles.shape[0])
            )
            
        self._isFitted = True
        return self
    
    def transform(self, data: Union[pd.DataFrame, np.ndarray]) -> Union[pd.DataFrame, np.ndarray]:
        """
        Apply quantile transform.
        
        Args:
            data: Input data
            
        Returns:
            Transformed data
        """
        isDataFrame = isinstance(data, pd.DataFrame)
        columns = data.columns if isDataFrame else None
        index = data.index if isDataFrame else None
        
        if isDataFrame:
            data = data.values.astype(np.float64)
        else:
            data = np.asarray(data, dtype=np.float64)
            
        if not self._isFitted:
            self.fit(data)
            
        nFeatures = data.shape[1]
        transformed = np.zeros_like(data)
        
        for i in range(nFeatures):
            transformed[:, i] = np.interp(
                data[:, i],
                self._quantiles[:, i],
                self._references
            )
            
        if isDataFrame:
            return pd.DataFrame(transformed, columns=columns, index=index)
        return transformed
    
    def getName(self) -> str:
        return "QuantileNormalizer"


class DataNormalizer:
    """
    Main normalizer orchestrator.
    
    Provides unified interface for different normalization methods.
    """
    
    _normalizerRegistry: Dict[str, type] = {
        "l1": L1Normalizer,
        "l2": L2Normalizer,
        "max": MaxNormalizer,
        "power": PowerTransformNormalizer,
        "quantile": QuantileNormalizer
    }
    
    def __init__(self, config: Optional[NormalizerConfig] = None):
        """
        Initialize data normalizer.
        
        Args:
            config: Normalization configuration
        """
        self.config = config or NormalizerConfig()
        self._normalizer: Optional[BaseNormalizer] = None
        self._columns: Optional[List[str]] = None
        
    def fit(
        self,
        data: pd.DataFrame,
        columns: Optional[List[str]] = None
    ) -> "DataNormalizer":
        """
        Fit normalizer to data.
        
        Args:
            data: Input DataFrame
            columns: Columns to normalize
            
        Returns:
            Fitted normalizer
        """
        self._columns = columns or self.config.columns
        
        if self._columns is None:
            self._columns = data.select_dtypes(include=[np.number]).columns.tolist()
            
        method = self.config.norm.lower()
        if method not in self._normalizerRegistry:
            raise ValueError(f"Unknown normalization method: {method}")
            
        self._normalizer = self._getNormalizer(method)
        
        # Some normalizers need fitting
        if hasattr(self._normalizer, "fit"):
            self._normalizer.fit(data[self._columns])
            
        return self
    
    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Transform data.
        
        Args:
            data: Input DataFrame
            
        Returns:
            Normalized DataFrame
        """
        if self._normalizer is None:
            # For stateless normalizers, create instance
            method = self.config.norm.lower()
            self._normalizer = self._getNormalizer(method)
            self._columns = data.select_dtypes(include=[np.number]).columns.tolist()
            
        df = data.copy()
        df[self._columns] = self._normalizer.transform(data[self._columns])
        return df
    
    def fitTransform(
        self,
        data: pd.DataFrame,
        columns: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """Fit and transform in one step."""
        return self.fit(data, columns).transform(data)
    
    def _getNormalizer(self, method: str) -> BaseNormalizer:
        """Get normalizer instance based on method."""
        if method in ("l1", "l2", "max"):
            return self._normalizerRegistry[method](axis=self.config.axis)
        return self._normalizerRegistry[method]()
    
    @classmethod
    def getAvailableMethods(cls) -> List[str]:
        """Get available normalization methods."""
        return list(cls._normalizerRegistry.keys())
