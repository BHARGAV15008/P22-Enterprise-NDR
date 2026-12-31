"""
Temporal Feature Engineering Module
====================================
Time-based feature engineering for network traffic.
"""

from typing import Any, Dict, List, Optional, Tuple
import pandas as pd
import numpy as np
from datetime import datetime

from ..baseEngineer import BaseEngineer, EngineeringConfig, EngineeringResult


class WindowEngineer(BaseEngineer):
    """
    Sliding window feature engineer.
    
    Creates rolling/expanding window features.
    """
    
    def __init__(
        self,
        config: Optional[EngineeringConfig] = None,
        windowSizes: List[int] = None,
        aggregations: List[str] = None
    ):
        """
        Initialize window engineer.
        
        Args:
            config: Engineering configuration
            windowSizes: List of window sizes
            aggregations: Aggregation functions to apply
        """
        super().__init__(config)
        self.windowSizes = windowSizes or [3, 5, 10, 20]
        self.aggregations = aggregations or ["mean", "std", "min", "max", "sum"]
        self._windowFeatures: List[Tuple[str, int, str]] = []
        
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "WindowEngineer":
        """
        Fit window engineer.
        
        Args:
            X: Feature DataFrame
            y: Target series (unused)
            
        Returns:
            Fitted engineer
        """
        self._originalFeatures = X.columns.tolist()
        numericCols = X.select_dtypes(include=[np.number]).columns.tolist()
        
        self._windowFeatures = []
        self._newFeatures = []
        
        maxNew = self.config.maxNewFeatures - len(self._originalFeatures)
        count = 0
        
        for col in numericCols:
            for window in self.windowSizes:
                for agg in self.aggregations:
                    if count >= maxNew:
                        break
                    self._windowFeatures.append((col, window, agg))
                    self._newFeatures.append(f"{col}_w{window}_{agg}")
                    count += 1
                if count >= maxNew:
                    break
            if count >= maxNew:
                break
                
        self._isFitted = True
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform with window features.
        
        Args:
            X: Feature DataFrame
            
        Returns:
            DataFrame with window features
        """
        if not self._isFitted:
            raise ValueError("Engineer not fitted. Call fit() first.")
            
        X = self._sanitizeData(X)
        result = X.copy()
        
        for (col, window, agg), name in zip(self._windowFeatures, self._newFeatures):
            try:
                roller = X[col].rolling(window=window, min_periods=1)
                
                if agg == "mean":
                    result[name] = roller.mean()
                elif agg == "std":
                    result[name] = roller.std().fillna(0)
                elif agg == "min":
                    result[name] = roller.min()
                elif agg == "max":
                    result[name] = roller.max()
                elif agg == "sum":
                    result[name] = roller.sum()
                elif agg == "var":
                    result[name] = roller.var().fillna(0)
                elif agg == "median":
                    result[name] = roller.median()
                else:
                    result[name] = roller.apply(lambda x: getattr(x, agg)() if hasattr(x, agg) else x.mean())
            except Exception:
                result[name] = X[col]
                
        return self._limitFeatures(result)
    
    def getName(self) -> str:
        return f"WindowEngineer(windows={self.windowSizes})"


class LagEngineer(BaseEngineer):
    """
    Lag feature engineer.
    
    Creates lagged versions of features.
    """
    
    def __init__(
        self,
        config: Optional[EngineeringConfig] = None,
        lags: List[int] = None,
        includeDiff: bool = True
    ):
        """
        Initialize lag engineer.
        
        Args:
            config: Engineering configuration
            lags: List of lag values
            includeDiff: Include difference features
        """
        super().__init__(config)
        self.lags = lags or [1, 2, 3, 5, 10]
        self.includeDiff = includeDiff
        self._lagFeatures: List[Tuple[str, int, str]] = []
        
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "LagEngineer":
        """
        Fit lag engineer.
        
        Args:
            X: Feature DataFrame
            y: Target series (unused)
            
        Returns:
            Fitted engineer
        """
        self._originalFeatures = X.columns.tolist()
        numericCols = X.select_dtypes(include=[np.number]).columns.tolist()
        
        self._lagFeatures = []
        self._newFeatures = []
        
        maxNew = self.config.maxNewFeatures - len(self._originalFeatures)
        count = 0
        
        for col in numericCols:
            for lag in self.lags:
                if count >= maxNew:
                    break
                    
                # Lag feature
                self._lagFeatures.append((col, lag, "lag"))
                self._newFeatures.append(f"{col}_lag{lag}")
                count += 1
                
                # Difference feature
                if self.includeDiff and count < maxNew:
                    self._lagFeatures.append((col, lag, "diff"))
                    self._newFeatures.append(f"{col}_diff{lag}")
                    count += 1
                    
            if count >= maxNew:
                break
                
        self._isFitted = True
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform with lag features.
        
        Args:
            X: Feature DataFrame
            
        Returns:
            DataFrame with lag features
        """
        if not self._isFitted:
            raise ValueError("Engineer not fitted. Call fit() first.")
            
        X = self._sanitizeData(X)
        result = X.copy()
        
        for (col, lag, featType), name in zip(self._lagFeatures, self._newFeatures):
            try:
                if featType == "lag":
                    result[name] = X[col].shift(lag).fillna(X[col].iloc[0])
                elif featType == "diff":
                    result[name] = X[col].diff(lag).fillna(0)
            except Exception:
                result[name] = 0
                
        return self._limitFeatures(result)
    
    def getName(self) -> str:
        return f"LagEngineer(lags={self.lags})"


class EWMEngineer(BaseEngineer):
    """
    Exponentially weighted moving average engineer.
    
    Creates EWMA-based features.
    """
    
    def __init__(
        self,
        config: Optional[EngineeringConfig] = None,
        spans: List[int] = None,
        aggregations: List[str] = None
    ):
        """
        Initialize EWM engineer.
        
        Args:
            config: Engineering configuration
            spans: List of EWM spans
            aggregations: Aggregation functions
        """
        super().__init__(config)
        self.spans = spans or [3, 5, 10, 20]
        self.aggregations = aggregations or ["mean", "std", "var"]
        self._ewmFeatures: List[Tuple[str, int, str]] = []
        
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "EWMEngineer":
        """
        Fit EWM engineer.
        
        Args:
            X: Feature DataFrame
            y: Target series (unused)
            
        Returns:
            Fitted engineer
        """
        self._originalFeatures = X.columns.tolist()
        numericCols = X.select_dtypes(include=[np.number]).columns.tolist()
        
        self._ewmFeatures = []
        self._newFeatures = []
        
        maxNew = self.config.maxNewFeatures - len(self._originalFeatures)
        count = 0
        
        for col in numericCols:
            for span in self.spans:
                for agg in self.aggregations:
                    if count >= maxNew:
                        break
                    self._ewmFeatures.append((col, span, agg))
                    self._newFeatures.append(f"{col}_ewm{span}_{agg}")
                    count += 1
                if count >= maxNew:
                    break
            if count >= maxNew:
                break
                
        self._isFitted = True
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform with EWM features.
        
        Args:
            X: Feature DataFrame
            
        Returns:
            DataFrame with EWM features
        """
        if not self._isFitted:
            raise ValueError("Engineer not fitted. Call fit() first.")
            
        X = self._sanitizeData(X)
        result = X.copy()
        
        for (col, span, agg), name in zip(self._ewmFeatures, self._newFeatures):
            try:
                ewm = X[col].ewm(span=span, min_periods=1)
                
                if agg == "mean":
                    result[name] = ewm.mean()
                elif agg == "std":
                    result[name] = ewm.std().fillna(0)
                elif agg == "var":
                    result[name] = ewm.var().fillna(0)
            except Exception:
                result[name] = X[col]
                
        return self._limitFeatures(result)
    
    def getName(self) -> str:
        return f"EWMEngineer(spans={self.spans})"


class ChangeRateEngineer(BaseEngineer):
    """
    Change rate and velocity engineer.
    
    Creates rate of change features.
    """
    
    def __init__(
        self,
        config: Optional[EngineeringConfig] = None,
        periods: List[int] = None,
        includeAcceleration: bool = True
    ):
        """
        Initialize change rate engineer.
        
        Args:
            config: Engineering configuration
            periods: List of periods for change calculation
            includeAcceleration: Include second derivative
        """
        super().__init__(config)
        self.periods = periods or [1, 3, 5]
        self.includeAcceleration = includeAcceleration
        self._changeFeatures: List[Tuple[str, int, str]] = []
        
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "ChangeRateEngineer":
        """
        Fit change rate engineer.
        
        Args:
            X: Feature DataFrame
            y: Target series (unused)
            
        Returns:
            Fitted engineer
        """
        self._originalFeatures = X.columns.tolist()
        numericCols = X.select_dtypes(include=[np.number]).columns.tolist()
        
        self._changeFeatures = []
        self._newFeatures = []
        
        maxNew = self.config.maxNewFeatures - len(self._originalFeatures)
        count = 0
        
        for col in numericCols:
            for period in self.periods:
                if count >= maxNew:
                    break
                    
                # Percent change
                self._changeFeatures.append((col, period, "pct"))
                self._newFeatures.append(f"{col}_pct_change{period}")
                count += 1
                
                # Velocity (first derivative)
                if count < maxNew:
                    self._changeFeatures.append((col, period, "velocity"))
                    self._newFeatures.append(f"{col}_velocity{period}")
                    count += 1
                    
                # Acceleration (second derivative)
                if self.includeAcceleration and count < maxNew:
                    self._changeFeatures.append((col, period, "acceleration"))
                    self._newFeatures.append(f"{col}_acceleration{period}")
                    count += 1
                    
            if count >= maxNew:
                break
                
        self._isFitted = True
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform with change rate features.
        
        Args:
            X: Feature DataFrame
            
        Returns:
            DataFrame with change features
        """
        if not self._isFitted:
            raise ValueError("Engineer not fitted. Call fit() first.")
            
        X = self._sanitizeData(X)
        result = X.copy()
        
        for (col, period, featType), name in zip(self._changeFeatures, self._newFeatures):
            try:
                if featType == "pct":
                    result[name] = X[col].pct_change(periods=period).fillna(0)
                    # Cap extreme values
                    result[name] = result[name].clip(-10, 10)
                elif featType == "velocity":
                    result[name] = X[col].diff(periods=period).fillna(0)
                elif featType == "acceleration":
                    velocity = X[col].diff(periods=period)
                    result[name] = velocity.diff(periods=period).fillna(0)
            except Exception:
                result[name] = 0
                
        return self._limitFeatures(result)
    
    def getName(self) -> str:
        return f"ChangeRateEngineer(periods={self.periods})"


class TemporalCycleEngineer(BaseEngineer):
    """
    Temporal cycle feature engineer.
    
    Creates cyclical time-based features.
    """
    
    def __init__(
        self,
        config: Optional[EngineeringConfig] = None,
        timestampColumn: Optional[str] = None,
        cycles: List[str] = None
    ):
        """
        Initialize temporal cycle engineer.
        
        Args:
            config: Engineering configuration
            timestampColumn: Column containing timestamps
            cycles: Cycles to extract ("hour", "day", "week", "month")
        """
        super().__init__(config)
        self.timestampColumn = timestampColumn
        self.cycles = cycles or ["hour", "day", "week"]
        
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "TemporalCycleEngineer":
        """
        Fit temporal cycle engineer.
        
        Args:
            X: Feature DataFrame
            y: Target series (unused)
            
        Returns:
            Fitted engineer
        """
        self._originalFeatures = X.columns.tolist()
        
        # Identify timestamp column
        if self.timestampColumn is None:
            # Try to find a timestamp column
            for col in X.columns:
                if X[col].dtype in ['datetime64[ns]', 'object']:
                    try:
                        pd.to_datetime(X[col].head(10))
                        self.timestampColumn = col
                        break
                    except Exception:
                        pass
                        
        self._newFeatures = []
        for cycle in self.cycles:
            self._newFeatures.extend([
                f"{cycle}_sin",
                f"{cycle}_cos"
            ])
            
        self._isFitted = True
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform with cyclical features.
        
        Args:
            X: Feature DataFrame
            
        Returns:
            DataFrame with cycle features
        """
        if not self._isFitted:
            raise ValueError("Engineer not fitted. Call fit() first.")
            
        result = X.copy()
        
        if self.timestampColumn is None or self.timestampColumn not in X.columns:
            # No timestamp, create synthetic time index
            timeIndex = np.arange(len(X))
        else:
            try:
                timestamps = pd.to_datetime(X[self.timestampColumn])
                timeIndex = timestamps
            except Exception:
                timeIndex = np.arange(len(X))
                
        for cycle in self.cycles:
            sinName = f"{cycle}_sin"
            cosName = f"{cycle}_cos"
            
            if isinstance(timeIndex, pd.DatetimeIndex) or hasattr(timeIndex, 'dt'):
                if cycle == "hour":
                    values = timeIndex.hour if hasattr(timeIndex, 'hour') else timeIndex.dt.hour
                    period = 24
                elif cycle == "day":
                    values = timeIndex.dayofweek if hasattr(timeIndex, 'dayofweek') else timeIndex.dt.dayofweek
                    period = 7
                elif cycle == "week":
                    values = timeIndex.isocalendar().week if hasattr(timeIndex, 'isocalendar') else timeIndex.dt.isocalendar().week
                    period = 52
                elif cycle == "month":
                    values = timeIndex.month if hasattr(timeIndex, 'month') else timeIndex.dt.month
                    period = 12
                else:
                    continue
            else:
                # Synthetic cycles based on index
                if cycle == "hour":
                    period = 24
                elif cycle == "day":
                    period = 7
                elif cycle == "week":
                    period = 52
                elif cycle == "month":
                    period = 12
                else:
                    period = 10
                values = timeIndex % period
                
            # Create sin/cos features
            result[sinName] = np.sin(2 * np.pi * values / period)
            result[cosName] = np.cos(2 * np.pi * values / period)
            
        return result
    
    def getName(self) -> str:
        return f"TemporalCycleEngineer(cycles={self.cycles})"
