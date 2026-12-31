"""
Data Transformer Module
=======================
Handles feature transformations including log, polynomial, PCA, etc.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple, Union
import pandas as pd
import numpy as np
from dataclasses import dataclass


@dataclass
class TransformerConfig:
    """Configuration for transformation operations."""
    
    columns: Optional[List[str]] = None
    method: str = "log"  # log, log1p, sqrt, box-cox, yeo-johnson, polynomial, pca
    degree: int = 2  # For polynomial
    nComponents: Optional[int] = None  # For PCA
    whiten: bool = False  # For PCA


class BaseTransformer(ABC):
    """Abstract base class for transformers."""
    
    def __init__(self):
        self._isFitted: bool = False
        self._params: Dict[str, Any] = {}
        
    @abstractmethod
    def fit(self, data: Union[pd.DataFrame, np.ndarray]) -> "BaseTransformer":
        """Fit transformer to data."""
        pass
    
    @abstractmethod
    def transform(self, data: Union[pd.DataFrame, np.ndarray]) -> Union[pd.DataFrame, np.ndarray]:
        """Transform data."""
        pass
    
    def fitTransform(self, data: Union[pd.DataFrame, np.ndarray]) -> Union[pd.DataFrame, np.ndarray]:
        """Fit and transform in one step."""
        return self.fit(data).transform(data)
    
    @abstractmethod
    def inverseTransform(self, data: Union[pd.DataFrame, np.ndarray]) -> Union[pd.DataFrame, np.ndarray]:
        """Inverse transform data."""
        pass
    
    @abstractmethod
    def getName(self) -> str:
        """Get transformer name."""
        pass
    
    def getParams(self) -> Dict[str, Any]:
        """Get fitted parameters."""
        return self._params.copy()


class LogTransformer(BaseTransformer):
    """
    Log transformation.
    
    Applies natural logarithm to positive data.
    """
    
    def __init__(self, offset: float = 0.0):
        """
        Initialize log transformer.
        
        Args:
            offset: Value to add before log (for handling zeros)
        """
        super().__init__()
        self.offset = offset
        
    def fit(self, data: Union[pd.DataFrame, np.ndarray]) -> "LogTransformer":
        """Fit transformer (stateless, just validates data)."""
        if isinstance(data, pd.DataFrame):
            data = data.values
            
        minVal = np.nanmin(data)
        if minVal + self.offset <= 0:
            self._params["autoOffset"] = abs(minVal) + 1e-10
        else:
            self._params["autoOffset"] = 0.0
            
        self._isFitted = True
        return self
    
    def transform(self, data: Union[pd.DataFrame, np.ndarray]) -> Union[pd.DataFrame, np.ndarray]:
        """Apply log transformation."""
        isDataFrame = isinstance(data, pd.DataFrame)
        columns = data.columns if isDataFrame else None
        index = data.index if isDataFrame else None
        
        if isDataFrame:
            data = data.values
            
        totalOffset = self.offset + self._params.get("autoOffset", 0.0)
        transformed = np.log(data + totalOffset)
        
        if isDataFrame:
            return pd.DataFrame(transformed, columns=columns, index=index)
        return transformed
    
    def inverseTransform(self, data: Union[pd.DataFrame, np.ndarray]) -> Union[pd.DataFrame, np.ndarray]:
        """Inverse log transformation."""
        isDataFrame = isinstance(data, pd.DataFrame)
        columns = data.columns if isDataFrame else None
        index = data.index if isDataFrame else None
        
        if isDataFrame:
            data = data.values
            
        totalOffset = self.offset + self._params.get("autoOffset", 0.0)
        original = np.exp(data) - totalOffset
        
        if isDataFrame:
            return pd.DataFrame(original, columns=columns, index=index)
        return original
    
    def getName(self) -> str:
        return "LogTransformer"


class Log1pTransformer(BaseTransformer):
    """
    Log1p transformation.
    
    Applies log(1 + x), suitable for non-negative data with zeros.
    """
    
    def __init__(self):
        super().__init__()
        
    def fit(self, data: Union[pd.DataFrame, np.ndarray]) -> "Log1pTransformer":
        """Fit transformer (stateless)."""
        self._isFitted = True
        return self
    
    def transform(self, data: Union[pd.DataFrame, np.ndarray]) -> Union[pd.DataFrame, np.ndarray]:
        """Apply log1p transformation."""
        isDataFrame = isinstance(data, pd.DataFrame)
        columns = data.columns if isDataFrame else None
        index = data.index if isDataFrame else None
        
        if isDataFrame:
            data = data.values
            
        transformed = np.log1p(data)
        
        if isDataFrame:
            return pd.DataFrame(transformed, columns=columns, index=index)
        return transformed
    
    def inverseTransform(self, data: Union[pd.DataFrame, np.ndarray]) -> Union[pd.DataFrame, np.ndarray]:
        """Inverse log1p transformation."""
        isDataFrame = isinstance(data, pd.DataFrame)
        columns = data.columns if isDataFrame else None
        index = data.index if isDataFrame else None
        
        if isDataFrame:
            data = data.values
            
        original = np.expm1(data)
        
        if isDataFrame:
            return pd.DataFrame(original, columns=columns, index=index)
        return original
    
    def getName(self) -> str:
        return "Log1pTransformer"


class SqrtTransformer(BaseTransformer):
    """
    Square root transformation.
    
    Applies sqrt to non-negative data.
    """
    
    def __init__(self):
        super().__init__()
        
    def fit(self, data: Union[pd.DataFrame, np.ndarray]) -> "SqrtTransformer":
        """Fit transformer (stateless)."""
        self._isFitted = True
        return self
    
    def transform(self, data: Union[pd.DataFrame, np.ndarray]) -> Union[pd.DataFrame, np.ndarray]:
        """Apply sqrt transformation."""
        isDataFrame = isinstance(data, pd.DataFrame)
        columns = data.columns if isDataFrame else None
        index = data.index if isDataFrame else None
        
        if isDataFrame:
            data = data.values
            
        transformed = np.sqrt(np.abs(data)) * np.sign(data)
        
        if isDataFrame:
            return pd.DataFrame(transformed, columns=columns, index=index)
        return transformed
    
    def inverseTransform(self, data: Union[pd.DataFrame, np.ndarray]) -> Union[pd.DataFrame, np.ndarray]:
        """Inverse sqrt transformation."""
        isDataFrame = isinstance(data, pd.DataFrame)
        columns = data.columns if isDataFrame else None
        index = data.index if isDataFrame else None
        
        if isDataFrame:
            data = data.values
            
        original = data ** 2 * np.sign(data)
        
        if isDataFrame:
            return pd.DataFrame(original, columns=columns, index=index)
        return original
    
    def getName(self) -> str:
        return "SqrtTransformer"


class PolynomialTransformer(BaseTransformer):
    """
    Polynomial feature transformation.
    
    Generates polynomial features up to specified degree.
    """
    
    def __init__(self, degree: int = 2, includeInteraction: bool = True, includeBias: bool = False):
        """
        Initialize polynomial transformer.
        
        Args:
            degree: Maximum degree of polynomial features
            includeInteraction: Whether to include interaction terms
            includeBias: Whether to include bias (constant) term
        """
        super().__init__()
        self.degree = degree
        self.includeInteraction = includeInteraction
        self.includeBias = includeBias
        self._featureNames: Optional[List[str]] = None
        
    def fit(self, data: Union[pd.DataFrame, np.ndarray]) -> "PolynomialTransformer":
        """Fit transformer and generate feature names."""
        if isinstance(data, pd.DataFrame):
            inputNames = data.columns.tolist()
        else:
            inputNames = [f"x{i}" for i in range(data.shape[1])]
            
        self._featureNames = self._generateFeatureNames(inputNames)
        self._params["nInputFeatures"] = len(inputNames)
        self._params["nOutputFeatures"] = len(self._featureNames)
        
        self._isFitted = True
        return self
    
    def transform(self, data: Union[pd.DataFrame, np.ndarray]) -> Union[pd.DataFrame, np.ndarray]:
        """Generate polynomial features."""
        if not self._isFitted:
            self.fit(data)
            
        isDataFrame = isinstance(data, pd.DataFrame)
        index = data.index if isDataFrame else None
        
        if isDataFrame:
            data = data.values
            
        nSamples, nFeatures = data.shape
        
        # Generate polynomial features
        features = []
        
        if self.includeBias:
            features.append(np.ones((nSamples, 1)))
            
        # Degree 1
        features.append(data)
        
        # Higher degrees
        for d in range(2, self.degree + 1):
            if self.includeInteraction:
                # All combinations including interactions
                polyFeatures = self._generatePolynomialFeatures(data, d)
                features.append(polyFeatures)
            else:
                # Only powers, no interactions
                features.append(data ** d)
                
        transformed = np.hstack(features)
        
        if isDataFrame:
            return pd.DataFrame(transformed, columns=self._featureNames, index=index)
        return transformed
    
    def inverseTransform(self, data: Union[pd.DataFrame, np.ndarray]) -> Union[pd.DataFrame, np.ndarray]:
        """Inverse transform not supported for polynomial features."""
        raise NotImplementedError("Polynomial transformation is not invertible")
    
    def _generateFeatureNames(self, inputNames: List[str]) -> List[str]:
        """Generate feature names for polynomial features."""
        names = []
        
        if self.includeBias:
            names.append("1")
            
        # Degree 1
        names.extend(inputNames)
        
        # Higher degrees
        for d in range(2, self.degree + 1):
            if self.includeInteraction:
                names.extend([f"poly_{d}_{i}" for i in range(len(inputNames) ** d)])
            else:
                names.extend([f"{name}^{d}" for name in inputNames])
                
        return names
    
    def _generatePolynomialFeatures(self, data: np.ndarray, degree: int) -> np.ndarray:
        """Generate polynomial features of specific degree."""
        nSamples, nFeatures = data.shape
        
        # Simplified: just compute powers and products
        if degree == 2:
            features = []
            for i in range(nFeatures):
                features.append(data[:, i:i+1] ** 2)
                for j in range(i + 1, nFeatures):
                    features.append((data[:, i:i+1] * data[:, j:j+1]))
            return np.hstack(features) if features else data ** 2
        else:
            # For higher degrees, use simplified power
            return data ** degree
    
    def getName(self) -> str:
        return "PolynomialTransformer"


class PCATransformer(BaseTransformer):
    """
    PCA (Principal Component Analysis) transformation.
    
    Reduces dimensionality while preserving variance.
    """
    
    def __init__(
        self,
        nComponents: Optional[int] = None,
        whiten: bool = False,
        varianceThreshold: Optional[float] = None
    ):
        """
        Initialize PCA transformer.
        
        Args:
            nComponents: Number of components (None = all)
            whiten: Whether to whiten the output
            varianceThreshold: Select components explaining this fraction of variance
        """
        super().__init__()
        self.nComponents = nComponents
        self.whiten = whiten
        self.varianceThreshold = varianceThreshold
        
    def fit(self, data: Union[pd.DataFrame, np.ndarray]) -> "PCATransformer":
        """
        Fit PCA to data.
        
        Args:
            data: Input data
            
        Returns:
            Fitted transformer
        """
        if isinstance(data, pd.DataFrame):
            data = data.values
            
        # Center data
        self._params["mean"] = np.nanmean(data, axis=0)
        dataCentered = data - self._params["mean"]
        
        # Replace NaN with 0 for SVD
        dataCentered = np.nan_to_num(dataCentered, 0)
        
        # Compute covariance matrix
        nSamples = data.shape[0]
        covMatrix = np.dot(dataCentered.T, dataCentered) / (nSamples - 1)
        
        # Eigendecomposition
        eigenvalues, eigenvectors = np.linalg.eigh(covMatrix)
        
        # Sort by eigenvalue (descending)
        sortedIndices = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[sortedIndices]
        eigenvectors = eigenvectors[:, sortedIndices]
        
        # Determine number of components
        if self.varianceThreshold is not None:
            varianceRatio = eigenvalues / np.sum(eigenvalues)
            cumulativeVariance = np.cumsum(varianceRatio)
            nComponents = np.argmax(cumulativeVariance >= self.varianceThreshold) + 1
        elif self.nComponents is not None:
            nComponents = min(self.nComponents, len(eigenvalues))
        else:
            nComponents = len(eigenvalues)
            
        self._params["components"] = eigenvectors[:, :nComponents]
        self._params["eigenvalues"] = eigenvalues[:nComponents]
        self._params["varianceRatio"] = eigenvalues[:nComponents] / np.sum(eigenvalues)
        self._params["nComponents"] = nComponents
        
        self._isFitted = True
        return self
    
    def transform(self, data: Union[pd.DataFrame, np.ndarray]) -> Union[pd.DataFrame, np.ndarray]:
        """
        Apply PCA transformation.
        
        Args:
            data: Input data
            
        Returns:
            Transformed data
        """
        if not self._isFitted:
            raise ValueError("Transformer not fitted. Call fit() first.")
            
        isDataFrame = isinstance(data, pd.DataFrame)
        index = data.index if isDataFrame else None
        
        if isDataFrame:
            data = data.values
            
        # Center and project
        dataCentered = data - self._params["mean"]
        dataCentered = np.nan_to_num(dataCentered, 0)
        transformed = np.dot(dataCentered, self._params["components"])
        
        if self.whiten:
            transformed = transformed / np.sqrt(self._params["eigenvalues"])
            
        columns = [f"PC{i+1}" for i in range(transformed.shape[1])]
        
        if isDataFrame:
            return pd.DataFrame(transformed, columns=columns, index=index)
        return transformed
    
    def inverseTransform(self, data: Union[pd.DataFrame, np.ndarray]) -> Union[pd.DataFrame, np.ndarray]:
        """
        Inverse PCA transformation.
        
        Args:
            data: Transformed data
            
        Returns:
            Reconstructed data
        """
        if not self._isFitted:
            raise ValueError("Transformer not fitted. Call fit() first.")
            
        isDataFrame = isinstance(data, pd.DataFrame)
        index = data.index if isDataFrame else None
        
        if isDataFrame:
            data = data.values
            
        if self.whiten:
            data = data * np.sqrt(self._params["eigenvalues"])
            
        # Project back and add mean
        original = np.dot(data, self._params["components"].T) + self._params["mean"]
        
        if isDataFrame:
            return pd.DataFrame(original, index=index)
        return original
    
    def getExplainedVariance(self) -> np.ndarray:
        """Get explained variance ratio."""
        return self._params.get("varianceRatio", np.array([]))
    
    def getName(self) -> str:
        return "PCATransformer"


class DataTransformer:
    """
    Main transformer orchestrator.
    
    Provides unified interface for different transformation methods.
    """
    
    _transformerRegistry: Dict[str, type] = {
        "log": LogTransformer,
        "log1p": Log1pTransformer,
        "sqrt": SqrtTransformer,
        "polynomial": PolynomialTransformer,
        "pca": PCATransformer
    }
    
    def __init__(self, config: Optional[TransformerConfig] = None):
        """
        Initialize data transformer.
        
        Args:
            config: Transformation configuration
        """
        self.config = config or TransformerConfig()
        self._transformer: Optional[BaseTransformer] = None
        self._columns: Optional[List[str]] = None
        
    def fit(
        self,
        data: pd.DataFrame,
        columns: Optional[List[str]] = None
    ) -> "DataTransformer":
        """
        Fit transformer to data.
        
        Args:
            data: Input DataFrame
            columns: Columns to transform
            
        Returns:
            Fitted transformer
        """
        self._columns = columns or self.config.columns
        
        if self._columns is None:
            self._columns = data.select_dtypes(include=[np.number]).columns.tolist()
            
        method = self.config.method.lower()
        if method not in self._transformerRegistry:
            raise ValueError(f"Unknown transformation method: {method}")
            
        self._transformer = self._getTransformer(method)
        self._transformer.fit(data[self._columns])
        
        return self
    
    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Transform data.
        
        Args:
            data: Input DataFrame
            
        Returns:
            Transformed DataFrame
        """
        if self._transformer is None:
            raise ValueError("Transformer not fitted. Call fit() first.")
            
        df = data.copy()
        transformed = self._transformer.transform(data[self._columns])
        
        # Handle different output shapes (e.g., polynomial creates new columns)
        if isinstance(transformed, pd.DataFrame) and len(transformed.columns) != len(self._columns):
            # Replace all numeric columns with transformed
            df = df.drop(columns=self._columns, errors='ignore')
            df = pd.concat([df, transformed], axis=1)
        else:
            df[self._columns] = transformed
            
        return df
    
    def fitTransform(
        self,
        data: pd.DataFrame,
        columns: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """Fit and transform in one step."""
        return self.fit(data, columns).transform(data)
    
    def inverseTransform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Inverse transform data."""
        if self._transformer is None:
            raise ValueError("Transformer not fitted. Call fit() first.")
            
        df = data.copy()
        df[self._columns] = self._transformer.inverseTransform(data[self._columns])
        return df
    
    def _getTransformer(self, method: str) -> BaseTransformer:
        """Get transformer instance based on method."""
        if method == "polynomial":
            return PolynomialTransformer(degree=self.config.degree)
        elif method == "pca":
            return PCATransformer(
                nComponents=self.config.nComponents,
                whiten=self.config.whiten
            )
        else:
            return self._transformerRegistry[method]()
    
    def getParams(self) -> Dict[str, Any]:
        """Get transformer parameters."""
        if self._transformer is None:
            return {}
        return self._transformer.getParams()
    
    @classmethod
    def getAvailableMethods(cls) -> List[str]:
        """Get available transformation methods."""
        return list(cls._transformerRegistry.keys())
