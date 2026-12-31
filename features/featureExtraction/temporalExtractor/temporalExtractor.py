"""
Temporal Feature Extractor Module
==================================
Extracts time-based and sequential features from network traffic.
"""

from typing import Any, Dict, List, Optional, Tuple
import pandas as pd
import numpy as np
from scipy import stats

from ..baseExtractor import BaseExtractor, ExtractionConfig


class TemporalExtractor(BaseExtractor):
    """
    Extract temporal features from time series data.
    
    Features include trends, seasonality, autocorrelation, etc.
    """
    
    def __init__(
        self,
        config: Optional[ExtractionConfig] = None,
        timestampCol: Optional[str] = None,
        lags: List[int] = None,
        windowSizes: List[int] = None
    ):
        """
        Initialize temporal extractor.
        
        Args:
            config: Extraction configuration
            timestampCol: Column containing timestamps
            lags: List of lag values for autocorrelation
            windowSizes: List of window sizes for rolling features
        """
        super().__init__(config)
        self.timestampCol = timestampCol
        self.lags = lags or [1, 2, 3, 5, 10]
        self.windowSizes = windowSizes or [3, 5, 10]
        
    def extract(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Extract temporal features.
        
        Args:
            data: Input DataFrame
            
        Returns:
            DataFrame with temporal features
        """
        self._log("Extracting temporal features...")
        
        features = pd.DataFrame(index=data.index)
        
        # Parse timestamps if column exists
        if self.timestampCol and self.timestampCol in data.columns:
            timestamps = pd.to_datetime(data[self.timestampCol], errors="coerce")
            features = self._extractTimestampFeatures(timestamps, features)
            
        # Extract rolling features for numeric columns
        if self.config.inputColumns:
            numericCols = [c for c in self.config.inputColumns if c in data.columns]
        else:
            numericCols = data.select_dtypes(include=[np.number]).columns.tolist()
            
        for col in numericCols:
            colFeatures = self._extractRollingFeatures(data[col], col)
            features = pd.concat([features, colFeatures], axis=1)
            
        self._extractedFeatureNames = features.columns.tolist()
        
        if self.config.keepOriginal:
            return pd.concat([data, features], axis=1)
        return features
    
    def _extractTimestampFeatures(
        self,
        timestamps: pd.Series,
        features: pd.DataFrame
    ) -> pd.DataFrame:
        """Extract features from timestamps."""
        prefix = self._addPrefix("time")
        
        # Time components
        features[f"{prefix}_hour"] = timestamps.dt.hour
        features[f"{prefix}_minute"] = timestamps.dt.minute
        features[f"{prefix}_second"] = timestamps.dt.second
        features[f"{prefix}_dayofweek"] = timestamps.dt.dayofweek
        features[f"{prefix}_dayofyear"] = timestamps.dt.dayofyear
        features[f"{prefix}_month"] = timestamps.dt.month
        features[f"{prefix}_quarter"] = timestamps.dt.quarter
        features[f"{prefix}_is_weekend"] = (timestamps.dt.dayofweek >= 5).astype(int)
        
        # Time since start
        if len(timestamps) > 0:
            startTime = timestamps.min()
            features[f"{prefix}_elapsed_seconds"] = (timestamps - startTime).dt.total_seconds()
            
        # Inter-event time
        features[f"{prefix}_delta_seconds"] = timestamps.diff().dt.total_seconds()
        
        return features
    
    def _extractRollingFeatures(
        self,
        series: pd.Series,
        colName: str
    ) -> pd.DataFrame:
        """Extract rolling window features."""
        features = pd.DataFrame(index=series.index)
        prefix = self._addPrefix(colName)
        
        for window in self.windowSizes:
            # Rolling statistics
            rolling = series.rolling(window=window, min_periods=1)
            
            features[f"{prefix}_roll{window}_mean"] = rolling.mean()
            features[f"{prefix}_roll{window}_std"] = rolling.std()
            features[f"{prefix}_roll{window}_min"] = rolling.min()
            features[f"{prefix}_roll{window}_max"] = rolling.max()
            features[f"{prefix}_roll{window}_sum"] = rolling.sum()
            
            # Exponential moving average
            features[f"{prefix}_ema{window}"] = series.ewm(span=window).mean()
            
        # Lag features
        for lag in self.lags:
            features[f"{prefix}_lag{lag}"] = series.shift(lag)
            features[f"{prefix}_diff{lag}"] = series.diff(lag)
            
        # Percentage change
        features[f"{prefix}_pct_change"] = series.pct_change()
        
        return features
    
    def getName(self) -> str:
        return "TemporalExtractor"
    
    def getRequiredColumns(self) -> List[str]:
        cols = []
        if self.timestampCol:
            cols.append(self.timestampCol)
        if self.config.inputColumns:
            cols.extend(self.config.inputColumns)
        return cols


class InterArrivalTimeExtractor(BaseExtractor):
    """
    Extract inter-arrival time features.
    
    Computes statistics on time between packets/flows.
    """
    
    def __init__(
        self,
        config: Optional[ExtractionConfig] = None,
        timestampCol: Optional[str] = None,
        groupByCol: Optional[str] = None
    ):
        """
        Initialize IAT extractor.
        
        Args:
            config: Extraction configuration
            timestampCol: Column containing timestamps
            groupByCol: Column to group by (e.g., flow ID)
        """
        super().__init__(config)
        self.timestampCol = timestampCol
        self.groupByCol = groupByCol
        
    def extract(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Extract IAT features.
        
        Args:
            data: Input DataFrame
            
        Returns:
            DataFrame with IAT features
        """
        self._log("Extracting inter-arrival time features...")
        
        if not self.timestampCol or self.timestampCol not in data.columns:
            self._log("No timestamp column found, returning empty features")
            return pd.DataFrame()
            
        timestamps = pd.to_datetime(data[self.timestampCol], errors="coerce")
        
        if self.groupByCol and self.groupByCol in data.columns:
            # Compute IAT per group
            features = self._extractGroupedIAT(data, timestamps)
        else:
            # Compute global IAT
            features = self._extractGlobalIAT(timestamps)
            
        self._extractedFeatureNames = features.columns.tolist()
        
        if self.config.keepOriginal:
            return pd.concat([data, features], axis=1)
        return features
    
    def _extractGlobalIAT(self, timestamps: pd.Series) -> pd.DataFrame:
        """Extract IAT features for entire dataset."""
        features = pd.DataFrame(index=timestamps.index)
        prefix = self._addPrefix("iat")
        
        # Sort by timestamp and compute differences
        sortedTs = timestamps.sort_values()
        iat = sortedTs.diff().dt.total_seconds()
        
        features[f"{prefix}_value"] = iat.reindex(timestamps.index)
        features[f"{prefix}_log1p"] = np.log1p(features[f"{prefix}_value"])
        
        return features
    
    def _extractGroupedIAT(
        self,
        data: pd.DataFrame,
        timestamps: pd.Series
    ) -> pd.DataFrame:
        """Extract IAT features per group."""
        features = pd.DataFrame(index=data.index)
        prefix = self._addPrefix("iat")
        
        # Create temporary DataFrame for grouping
        tempDf = pd.DataFrame({
            "timestamp": timestamps,
            "group": data[self.groupByCol]
        })
        
        # Sort by group and timestamp
        tempDf = tempDf.sort_values(["group", "timestamp"])
        
        # Compute IAT within groups
        iat = tempDf.groupby("group")["timestamp"].diff().dt.total_seconds()
        
        features[f"{prefix}_value"] = iat.reindex(data.index)
        features[f"{prefix}_log1p"] = np.log1p(features[f"{prefix}_value"])
        
        return features
    
    def getName(self) -> str:
        return "InterArrivalTimeExtractor"
    
    def getRequiredColumns(self) -> List[str]:
        cols = []
        if self.timestampCol:
            cols.append(self.timestampCol)
        if self.groupByCol:
            cols.append(self.groupByCol)
        return cols


class BurstExtractor(BaseExtractor):
    """
    Extract burst-related features.
    
    Identifies and characterizes traffic bursts.
    """
    
    def __init__(
        self,
        config: Optional[ExtractionConfig] = None,
        timestampCol: Optional[str] = None,
        valueCol: Optional[str] = None,
        burstThreshold: float = 0.1,  # seconds
        minBurstSize: int = 3
    ):
        """
        Initialize burst extractor.
        
        Args:
            config: Extraction configuration
            timestampCol: Column containing timestamps
            valueCol: Column with values (e.g., packet size)
            burstThreshold: Max IAT to be in same burst
            minBurstSize: Minimum packets in a burst
        """
        super().__init__(config)
        self.timestampCol = timestampCol
        self.valueCol = valueCol
        self.burstThreshold = burstThreshold
        self.minBurstSize = minBurstSize
        
    def extract(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Extract burst features.
        
        Args:
            data: Input DataFrame
            
        Returns:
            DataFrame with burst features
        """
        self._log("Extracting burst features...")
        
        if not self.timestampCol or self.timestampCol not in data.columns:
            return pd.DataFrame()
            
        timestamps = pd.to_datetime(data[self.timestampCol], errors="coerce")
        
        # Identify bursts
        burstLabels = self._identifyBursts(timestamps)
        
        features = pd.DataFrame(index=data.index)
        prefix = self._addPrefix("burst")
        
        features[f"{prefix}_id"] = burstLabels
        
        # Compute per-burst features
        burstStats = self._computeBurstStats(data, burstLabels, timestamps)
        
        # Map burst stats back to original rows
        for col in burstStats.columns:
            features[col] = burstLabels.map(burstStats[col].to_dict())
            
        self._extractedFeatureNames = features.columns.tolist()
        
        if self.config.keepOriginal:
            return pd.concat([data, features], axis=1)
        return features
    
    def _identifyBursts(self, timestamps: pd.Series) -> pd.Series:
        """Identify burst boundaries."""
        sortedTs = timestamps.sort_values()
        iat = sortedTs.diff().dt.total_seconds()
        
        # Start new burst when IAT exceeds threshold
        burstBoundaries = iat > self.burstThreshold
        burstLabels = burstBoundaries.cumsum()
        
        return burstLabels.reindex(timestamps.index)
    
    def _computeBurstStats(
        self,
        data: pd.DataFrame,
        burstLabels: pd.Series,
        timestamps: pd.Series
    ) -> pd.DataFrame:
        """Compute statistics per burst."""
        prefix = self._addPrefix("burst")
        
        burstDf = pd.DataFrame({
            "burst_id": burstLabels,
            "timestamp": timestamps
        })
        
        if self.valueCol and self.valueCol in data.columns:
            burstDf["value"] = data[self.valueCol]
            
        stats = burstDf.groupby("burst_id").agg({
            "timestamp": ["count", "min", "max"]
        })
        
        stats.columns = [f"{prefix}_size", f"{prefix}_start", f"{prefix}_end"]
        stats[f"{prefix}_duration"] = (
            stats[f"{prefix}_end"] - stats[f"{prefix}_start"]
        ).dt.total_seconds()
        
        stats = stats.drop(columns=[f"{prefix}_start", f"{prefix}_end"])
        
        return stats
    
    def getName(self) -> str:
        return "BurstExtractor"
    
    def getRequiredColumns(self) -> List[str]:
        cols = []
        if self.timestampCol:
            cols.append(self.timestampCol)
        if self.valueCol:
            cols.append(self.valueCol)
        return cols


class SessionExtractor(BaseExtractor):
    """
    Extract session-level temporal features.
    
    Computes session duration, packet rates, etc.
    """
    
    def __init__(
        self,
        config: Optional[ExtractionConfig] = None,
        sessionIdCol: Optional[str] = None,
        timestampCol: Optional[str] = None,
        packetSizeCol: Optional[str] = None
    ):
        """
        Initialize session extractor.
        
        Args:
            config: Extraction configuration
            sessionIdCol: Column identifying sessions/flows
            timestampCol: Timestamp column
            packetSizeCol: Packet size column
        """
        super().__init__(config)
        self.sessionIdCol = sessionIdCol
        self.timestampCol = timestampCol
        self.packetSizeCol = packetSizeCol
        
    def extract(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Extract session temporal features.
        
        Args:
            data: Input DataFrame
            
        Returns:
            DataFrame with session features
        """
        self._log("Extracting session temporal features...")
        
        if not self.sessionIdCol or self.sessionIdCol not in data.columns:
            return pd.DataFrame()
            
        features = pd.DataFrame(index=data.index)
        prefix = self._addPrefix("session")
        
        # Group by session
        grouped = data.groupby(self.sessionIdCol)
        
        # Session size (packet count)
        sessionSizes = grouped.size()
        features[f"{prefix}_packet_count"] = data[self.sessionIdCol].map(sessionSizes)
        
        # Session duration
        if self.timestampCol and self.timestampCol in data.columns:
            timestamps = pd.to_datetime(data[self.timestampCol], errors="coerce")
            
            sessionStart = grouped[self.timestampCol].transform("min")
            sessionEnd = grouped[self.timestampCol].transform("max")
            
            sessionStart = pd.to_datetime(sessionStart, errors="coerce")
            sessionEnd = pd.to_datetime(sessionEnd, errors="coerce")
            
            features[f"{prefix}_duration"] = (sessionEnd - sessionStart).dt.total_seconds()
            
            # Packet rate
            duration = features[f"{prefix}_duration"].replace(0, np.nan)
            features[f"{prefix}_packet_rate"] = features[f"{prefix}_packet_count"] / duration
            
            # Position in session
            features[f"{prefix}_position"] = grouped.cumcount() + 1
            features[f"{prefix}_position_norm"] = (
                features[f"{prefix}_position"] / features[f"{prefix}_packet_count"]
            )
            
        # Total bytes per session
        if self.packetSizeCol and self.packetSizeCol in data.columns:
            sessionBytes = grouped[self.packetSizeCol].transform("sum")
            features[f"{prefix}_total_bytes"] = sessionBytes
            
            # Byte rate
            if f"{prefix}_duration" in features.columns:
                duration = features[f"{prefix}_duration"].replace(0, np.nan)
                features[f"{prefix}_byte_rate"] = features[f"{prefix}_total_bytes"] / duration
                
        self._extractedFeatureNames = features.columns.tolist()
        
        if self.config.keepOriginal:
            return pd.concat([data, features], axis=1)
        return features
    
    def getName(self) -> str:
        return "SessionExtractor"
    
    def getRequiredColumns(self) -> List[str]:
        cols = []
        if self.sessionIdCol:
            cols.append(self.sessionIdCol)
        if self.timestampCol:
            cols.append(self.timestampCol)
        if self.packetSizeCol:
            cols.append(self.packetSizeCol)
        return cols
