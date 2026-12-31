"""
Statistical Feature Engineering Module
=======================================
Statistical feature transformations.
"""

from typing import Any, Dict, List, Optional, Tuple
import pandas as pd
import numpy as np
from scipy import stats

from ..baseEngineer import BaseEngineer, EngineeringConfig, EngineeringResult


class StatisticalEngineer(BaseEngineer):
    """
    Statistical feature engineer.
    
    Creates various statistical features.
    """
    
    def __init__(
        self,
        config: Optional[EngineeringConfig] = None,
        statistics: List[str] = None
    ):
        """
        Initialize statistical engineer.
        
        Args:
            config: Engineering configuration
            statistics: Statistics to compute
        """
        super().__init__(config)
        self.statistics = statistics or [
            "zscore", "rank", "percentile",
            "skewness", "kurtosis"
        ]
        
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "StatisticalEngineer":
        """
        Fit statistical engineer.
        
        Args:
            X: Feature DataFrame
            y: Target series (unused)
            
        Returns:
            Fitted engineer
        """
        self._originalFeatures = X.columns.tolist()
        numericCols = X.select_dtypes(include=[np.number]).columns.tolist()
        
        # Store statistics for transformations
        self._columnStats = {}
        for col in numericCols:
            self._columnStats[col] = {
                "mean": X[col].mean(),
                "std": X[col].std(),
                "min": X[col].min(),
                "max": X[col].max(),
                "median": X[col].median()
            }
            
        self._newFeatures = []
        for col in numericCols:
            for stat in self.statistics:
                if stat in ["zscore", "rank", "percentile"]:
                    self._newFeatures.append(f"{col}_{stat}")
                    
        self._isFitted = True
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform with statistical features.
        
        Args:
            X: Feature DataFrame
            
        Returns:
            DataFrame with statistical features
        """
        if not self._isFitted:
            raise ValueError("Engineer not fitted. Call fit() first.")
            
        X = self._sanitizeData(X)
        result = X.copy()
        
        numericCols = X.select_dtypes(include=[np.number]).columns.tolist()
        
        for col in numericCols:
            stats_dict = self._columnStats.get(col, {})
            
            for stat in self.statistics:
                name = f"{col}_{stat}"
                
                if stat == "zscore":
                    mean = stats_dict.get("mean", X[col].mean())
                    std = stats_dict.get("std", X[col].std())
                    if std > 0:
                        result[name] = (X[col] - mean) / std
                    else:
                        result[name] = 0
                        
                elif stat == "rank":
                    result[name] = X[col].rank(pct=True)
                    
                elif stat == "percentile":
                    result[name] = X[col].rank(pct=True) * 100
                    
        return self._limitFeatures(result)
    
    def getName(self) -> str:
        return f"StatisticalEngineer(stats={self.statistics})"


class BinningEngineer(BaseEngineer):
    """
    Feature binning engineer.
    
    Creates binned/discretized features.
    """
    
    def __init__(
        self,
        config: Optional[EngineeringConfig] = None,
        nBins: int = 10,
        binningStrategy: str = "quantile",
        encodeLabels: bool = True
    ):
        """
        Initialize binning engineer.
        
        Args:
            config: Engineering configuration
            nBins: Number of bins
            binningStrategy: "uniform", "quantile", "kmeans"
            encodeLabels: Encode bin labels as integers
        """
        super().__init__(config)
        self.nBins = nBins
        self.binningStrategy = binningStrategy
        self.encodeLabels = encodeLabels
        self._binEdges: Dict[str, np.ndarray] = {}
        
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "BinningEngineer":
        """
        Fit binning engineer.
        
        Args:
            X: Feature DataFrame
            y: Target series (unused)
            
        Returns:
            Fitted engineer
        """
        self._originalFeatures = X.columns.tolist()
        numericCols = X.select_dtypes(include=[np.number]).columns.tolist()
        
        self._binEdges = {}
        self._newFeatures = []
        
        for col in numericCols:
            try:
                if self.binningStrategy == "uniform":
                    _, edges = pd.cut(X[col], bins=self.nBins, retbins=True)
                elif self.binningStrategy == "quantile":
                    _, edges = pd.qcut(X[col], q=self.nBins, retbins=True, duplicates="drop")
                else:
                    # Default to uniform
                    _, edges = pd.cut(X[col], bins=self.nBins, retbins=True)
                    
                self._binEdges[col] = edges
                self._newFeatures.append(f"{col}_binned")
            except Exception:
                # If binning fails, skip this column
                pass
                
        self._isFitted = True
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform with binned features.
        
        Args:
            X: Feature DataFrame
            
        Returns:
            DataFrame with binned features
        """
        if not self._isFitted:
            raise ValueError("Engineer not fitted. Call fit() first.")
            
        X = self._sanitizeData(X)
        result = X.copy()
        
        for col, edges in self._binEdges.items():
            name = f"{col}_binned"
            try:
                binned = pd.cut(X[col], bins=edges, labels=False, include_lowest=True)
                result[name] = binned.fillna(0).astype(int)
            except Exception:
                result[name] = 0
                
        return result
    
    def getName(self) -> str:
        return f"BinningEngineer({self.binningStrategy}, bins={self.nBins})"


class OutlierEngineer(BaseEngineer):
    """
    Outlier-based feature engineer.
    
    Creates features indicating outlier status.
    """
    
    def __init__(
        self,
        config: Optional[EngineeringConfig] = None,
        method: str = "iqr",
        threshold: float = 1.5
    ):
        """
        Initialize outlier engineer.
        
        Args:
            config: Engineering configuration
            method: "iqr", "zscore", "mad"
            threshold: Outlier threshold
        """
        super().__init__(config)
        self.method = method
        self.threshold = threshold
        self._outlierBounds: Dict[str, Tuple[float, float]] = {}
        
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "OutlierEngineer":
        """
        Fit outlier engineer.
        
        Args:
            X: Feature DataFrame
            y: Target series (unused)
            
        Returns:
            Fitted engineer
        """
        self._originalFeatures = X.columns.tolist()
        numericCols = X.select_dtypes(include=[np.number]).columns.tolist()
        
        self._outlierBounds = {}
        self._newFeatures = []
        
        for col in numericCols:
            if self.method == "iqr":
                Q1 = X[col].quantile(0.25)
                Q3 = X[col].quantile(0.75)
                IQR = Q3 - Q1
                lower = Q1 - self.threshold * IQR
                upper = Q3 + self.threshold * IQR
            elif self.method == "zscore":
                mean = X[col].mean()
                std = X[col].std()
                lower = mean - self.threshold * std
                upper = mean + self.threshold * std
            elif self.method == "mad":
                median = X[col].median()
                mad = np.median(np.abs(X[col] - median))
                lower = median - self.threshold * mad
                upper = median + self.threshold * mad
            else:
                lower = X[col].min()
                upper = X[col].max()
                
            self._outlierBounds[col] = (lower, upper)
            self._newFeatures.extend([
                f"{col}_is_outlier",
                f"{col}_outlier_distance"
            ])
            
        self._isFitted = True
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform with outlier features.
        
        Args:
            X: Feature DataFrame
            
        Returns:
            DataFrame with outlier features
        """
        if not self._isFitted:
            raise ValueError("Engineer not fitted. Call fit() first.")
            
        X = self._sanitizeData(X)
        result = X.copy()
        
        for col, (lower, upper) in self._outlierBounds.items():
            isOutlierName = f"{col}_is_outlier"
            distanceName = f"{col}_outlier_distance"
            
            # Is outlier
            isOutlier = (X[col] < lower) | (X[col] > upper)
            result[isOutlierName] = isOutlier.astype(int)
            
            # Distance from boundary
            distance = np.zeros(len(X))
            distance[X[col] < lower] = lower - X[col][X[col] < lower]
            distance[X[col] > upper] = X[col][X[col] > upper] - upper
            result[distanceName] = distance
            
        return self._limitFeatures(result)
    
    def getName(self) -> str:
        return f"OutlierEngineer({self.method}, thresh={self.threshold})"


class DistributionEngineer(BaseEngineer):
    """
    Distribution-based feature engineer.
    
    Creates features based on distribution properties.
    """
    
    def __init__(
        self,
        config: Optional[EngineeringConfig] = None,
        includeHigherMoments: bool = True
    ):
        """
        Initialize distribution engineer.
        
        Args:
            config: Engineering configuration
            includeHigherMoments: Include skewness, kurtosis
        """
        super().__init__(config)
        self.includeHigherMoments = includeHigherMoments
        self._columnDistributions: Dict[str, Dict] = {}
        
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "DistributionEngineer":
        """
        Fit distribution engineer.
        
        Args:
            X: Feature DataFrame
            y: Target series (unused)
            
        Returns:
            Fitted engineer
        """
        self._originalFeatures = X.columns.tolist()
        numericCols = X.select_dtypes(include=[np.number]).columns.tolist()
        
        self._columnDistributions = {}
        self._newFeatures = []
        
        for col in numericCols:
            distribution = {
                "mean": X[col].mean(),
                "std": X[col].std(),
                "median": X[col].median(),
                "q25": X[col].quantile(0.25),
                "q75": X[col].quantile(0.75)
            }
            
            if self.includeHigherMoments:
                distribution["skewness"] = X[col].skew()
                distribution["kurtosis"] = X[col].kurtosis()
                
            self._columnDistributions[col] = distribution
            
            # Add new feature names
            self._newFeatures.extend([
                f"{col}_dev_from_median",
                f"{col}_quartile_position"
            ])
            
        self._isFitted = True
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform with distribution features.
        
        Args:
            X: Feature DataFrame
            
        Returns:
            DataFrame with distribution features
        """
        if not self._isFitted:
            raise ValueError("Engineer not fitted. Call fit() first.")
            
        X = self._sanitizeData(X)
        result = X.copy()
        
        for col, dist in self._columnDistributions.items():
            devName = f"{col}_dev_from_median"
            qposName = f"{col}_quartile_position"
            
            # Deviation from median
            result[devName] = X[col] - dist["median"]
            
            # Quartile position
            q25 = dist["q25"]
            q75 = dist["q75"]
            iqr = q75 - q25
            
            if iqr > 0:
                result[qposName] = (X[col] - q25) / iqr
            else:
                result[qposName] = 0
                
        return self._limitFeatures(result)
    
    def getName(self) -> str:
        return f"DistributionEngineer(moments={self.includeHigherMoments})"


class TransformEngineer(BaseEngineer):
    """
    Mathematical transformation engineer.
    
    Creates transformed versions of features.
    """
    
    def __init__(
        self,
        config: Optional[EngineeringConfig] = None,
        transforms: List[str] = None
    ):
        """
        Initialize transform engineer.
        
        Args:
            config: Engineering configuration
            transforms: Transformations to apply
        """
        super().__init__(config)
        self.transforms = transforms or ["log1p", "sqrt", "square", "reciprocal"]
        
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "TransformEngineer":
        """
        Fit transform engineer.
        
        Args:
            X: Feature DataFrame
            y: Target series (unused)
            
        Returns:
            Fitted engineer
        """
        self._originalFeatures = X.columns.tolist()
        numericCols = X.select_dtypes(include=[np.number]).columns.tolist()
        
        self._newFeatures = []
        for col in numericCols:
            for transform in self.transforms:
                self._newFeatures.append(f"{col}_{transform}")
                
        self._isFitted = True
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform with mathematical features.
        
        Args:
            X: Feature DataFrame
            
        Returns:
            DataFrame with transformed features
        """
        if not self._isFitted:
            raise ValueError("Engineer not fitted. Call fit() first.")
            
        X = self._sanitizeData(X)
        result = X.copy()
        
        numericCols = X.select_dtypes(include=[np.number]).columns.tolist()
        
        for col in numericCols:
            for transform in self.transforms:
                name = f"{col}_{transform}"
                
                try:
                    if transform == "log1p":
                        # log(1+x), handles negative values by shifting
                        minVal = X[col].min()
                        shifted = X[col] - minVal + 1 if minVal <= 0 else X[col]
                        result[name] = np.log1p(shifted)
                    elif transform == "sqrt":
                        # Square root, handles negative values
                        result[name] = np.sqrt(np.abs(X[col]))
                    elif transform == "square":
                        result[name] = X[col] ** 2
                    elif transform == "reciprocal":
                        # Avoid division by zero
                        result[name] = 1 / (X[col].replace(0, np.nan))
                        result[name] = result[name].fillna(0)
                    elif transform == "cube":
                        result[name] = X[col] ** 3
                    elif transform == "cbrt":
                        result[name] = np.cbrt(X[col])
                    elif transform == "exp":
                        # Clipped to avoid overflow
                        result[name] = np.exp(np.clip(X[col], -20, 20))
                    elif transform == "tanh":
                        result[name] = np.tanh(X[col])
                    elif transform == "sigmoid":
                        result[name] = 1 / (1 + np.exp(-np.clip(X[col], -20, 20)))
                    else:
                        result[name] = X[col]
                except Exception:
                    result[name] = X[col]
                    
        return self._limitFeatures(result)
    
    def getName(self) -> str:
        return f"TransformEngineer(transforms={self.transforms})"
