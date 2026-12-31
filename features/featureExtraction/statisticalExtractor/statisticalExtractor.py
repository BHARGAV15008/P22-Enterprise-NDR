"""
Statistical Feature Extractor Module
=====================================
Extracts statistical features from network traffic data.
"""

from typing import Any, Dict, List, Optional
import pandas as pd
import numpy as np
from scipy import stats

from ..baseExtractor import BaseExtractor, ExtractionConfig


class StatisticalExtractor(BaseExtractor):
    """
    Extract statistical features from numeric columns.
    
    Features include mean, std, min, max, percentiles, skewness, kurtosis, etc.
    """
    
    def __init__(
        self,
        config: Optional[ExtractionConfig] = None,
        percentiles: List[float] = None,
        includeAdvanced: bool = True
    ):
        """
        Initialize statistical extractor.
        
        Args:
            config: Extraction configuration
            percentiles: List of percentiles to compute
            includeAdvanced: Whether to include skewness, kurtosis, etc.
        """
        super().__init__(config)
        self.percentiles = percentiles or [25, 50, 75]
        self.includeAdvanced = includeAdvanced
        
    def extract(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Extract statistical features.
        
        Args:
            data: Input DataFrame
            
        Returns:
            DataFrame with statistical features
        """
        self._log("Extracting statistical features...")
        
        # Select numeric columns
        if self.config.inputColumns:
            numericCols = [c for c in self.config.inputColumns if c in data.columns]
        else:
            numericCols = data.select_dtypes(include=[np.number]).columns.tolist()
            
        features = {}
        
        for col in numericCols:
            colData = data[col].dropna()
            
            if len(colData) == 0:
                continue
                
            prefix = self._addPrefix(col)
            
            # Basic statistics
            features[f"{prefix}_mean"] = colData.mean()
            features[f"{prefix}_std"] = colData.std()
            features[f"{prefix}_var"] = colData.var()
            features[f"{prefix}_min"] = colData.min()
            features[f"{prefix}_max"] = colData.max()
            features[f"{prefix}_range"] = colData.max() - colData.min()
            features[f"{prefix}_sum"] = colData.sum()
            
            # Percentiles
            for p in self.percentiles:
                features[f"{prefix}_p{int(p)}"] = np.percentile(colData, p)
                
            # IQR
            q75 = np.percentile(colData, 75)
            q25 = np.percentile(colData, 25)
            features[f"{prefix}_iqr"] = q75 - q25
            
            # Advanced statistics
            if self.includeAdvanced:
                features[f"{prefix}_skewness"] = stats.skew(colData)
                features[f"{prefix}_kurtosis"] = stats.kurtosis(colData)
                features[f"{prefix}_median"] = colData.median()
                features[f"{prefix}_mad"] = np.median(np.abs(colData - colData.median()))
                
                # Coefficient of variation
                if features[f"{prefix}_mean"] != 0:
                    features[f"{prefix}_cv"] = features[f"{prefix}_std"] / abs(features[f"{prefix}_mean"])
                else:
                    features[f"{prefix}_cv"] = 0
                    
        self._extractedFeatureNames = list(features.keys())
        
        # Create single-row DataFrame for aggregated features
        result = pd.DataFrame([features])
        
        self._log(f"Extracted {len(features)} statistical features")
        
        return result
    
    def extractPerRow(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Extract rolling statistical features per row.
        
        Args:
            data: Input DataFrame
            
        Returns:
            DataFrame with per-row statistical features
        """
        if self.config.inputColumns:
            numericCols = [c for c in self.config.inputColumns if c in data.columns]
        else:
            numericCols = data.select_dtypes(include=[np.number]).columns.tolist()
            
        numericData = data[numericCols].values
        
        features = pd.DataFrame(index=data.index)
        
        # Row-wise statistics
        features[self._addPrefix("row_mean")] = np.nanmean(numericData, axis=1)
        features[self._addPrefix("row_std")] = np.nanstd(numericData, axis=1)
        features[self._addPrefix("row_min")] = np.nanmin(numericData, axis=1)
        features[self._addPrefix("row_max")] = np.nanmax(numericData, axis=1)
        features[self._addPrefix("row_range")] = features[self._addPrefix("row_max")] - features[self._addPrefix("row_min")]
        features[self._addPrefix("row_sum")] = np.nansum(numericData, axis=1)
        
        self._extractedFeatureNames = features.columns.tolist()
        
        if self.config.keepOriginal:
            return pd.concat([data, features], axis=1)
        return features
    
    def getName(self) -> str:
        return "StatisticalExtractor"
    
    def getRequiredColumns(self) -> List[str]:
        return self.config.inputColumns or []


class FlowStatisticalExtractor(BaseExtractor):
    """
    Extract statistical features specific to network flows.
    
    Computes statistics on packet sizes, inter-arrival times, etc.
    """
    
    # Common flow feature columns
    PACKET_SIZE_COLS = ["packet_length", "pkt_len", "length", "size"]
    IAT_COLS = ["inter_arrival_time", "iat", "flow_iat"]
    DURATION_COLS = ["duration", "flow_duration"]
    
    def __init__(
        self,
        config: Optional[ExtractionConfig] = None,
        packetSizeCol: Optional[str] = None,
        iatCol: Optional[str] = None,
        durationCol: Optional[str] = None
    ):
        """
        Initialize flow statistical extractor.
        
        Args:
            config: Extraction configuration
            packetSizeCol: Column name for packet sizes
            iatCol: Column name for inter-arrival times
            durationCol: Column name for flow duration
        """
        super().__init__(config)
        self.packetSizeCol = packetSizeCol
        self.iatCol = iatCol
        self.durationCol = durationCol
        
    def extract(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Extract flow statistical features.
        
        Args:
            data: Input DataFrame
            
        Returns:
            DataFrame with flow features
        """
        self._log("Extracting flow statistical features...")
        
        features = pd.DataFrame(index=data.index)
        
        # Auto-detect columns if not specified
        packetSizeCol = self._detectColumn(data, self.packetSizeCol, self.PACKET_SIZE_COLS)
        iatCol = self._detectColumn(data, self.iatCol, self.IAT_COLS)
        durationCol = self._detectColumn(data, self.durationCol, self.DURATION_COLS)
        
        # Packet size features
        if packetSizeCol and packetSizeCol in data.columns:
            pktData = data[packetSizeCol]
            features["pkt_size_mean"] = pktData.mean()
            features["pkt_size_std"] = pktData.std()
            features["pkt_size_min"] = pktData.min()
            features["pkt_size_max"] = pktData.max()
            features["pkt_size_total"] = pktData.sum()
            
        # Inter-arrival time features
        if iatCol and iatCol in data.columns:
            iatData = data[iatCol]
            features["iat_mean"] = iatData.mean()
            features["iat_std"] = iatData.std()
            features["iat_min"] = iatData.min()
            features["iat_max"] = iatData.max()
            
        # Duration features
        if durationCol and durationCol in data.columns:
            durData = data[durationCol]
            features["duration_mean"] = durData.mean()
            features["duration_std"] = durData.std()
            
        # Compute derived features
        self._computeDerivedFeatures(data, features)
        
        self._extractedFeatureNames = features.columns.tolist()
        
        if self.config.keepOriginal:
            return pd.concat([data, features], axis=1)
        return features
    
    def _detectColumn(
        self,
        data: pd.DataFrame,
        specifiedCol: Optional[str],
        candidateCols: List[str]
    ) -> Optional[str]:
        """Detect column from candidates."""
        if specifiedCol and specifiedCol in data.columns:
            return specifiedCol
            
        for col in candidateCols:
            # Exact match
            if col in data.columns:
                return col
            # Case-insensitive match
            for dataCol in data.columns:
                if col.lower() == dataCol.lower():
                    return dataCol
                    
        return None
    
    def _computeDerivedFeatures(
        self,
        data: pd.DataFrame,
        features: pd.DataFrame
    ) -> None:
        """Compute derived flow features."""
        # Bytes per packet
        if "pkt_size_total" in features.columns and "pkt_size_mean" in features.columns:
            nPackets = features["pkt_size_total"] / features["pkt_size_mean"]
            nPackets = nPackets.replace([np.inf, -np.inf], 0)
            features["estimated_packet_count"] = nPackets
            
        # Throughput estimation
        if "pkt_size_total" in features.columns and "duration_mean" in features.columns:
            throughput = features["pkt_size_total"] / features["duration_mean"]
            throughput = throughput.replace([np.inf, -np.inf], 0)
            features["estimated_throughput"] = throughput
    
    def getName(self) -> str:
        return "FlowStatisticalExtractor"
    
    def getRequiredColumns(self) -> List[str]:
        return []  # Auto-detects columns


class DistributionExtractor(BaseExtractor):
    """
    Extract distribution-based features.
    
    Computes histogram bins, entropy, and other distribution metrics.
    """
    
    def __init__(
        self,
        config: Optional[ExtractionConfig] = None,
        nBins: int = 10,
        computeEntropy: bool = True
    ):
        """
        Initialize distribution extractor.
        
        Args:
            config: Extraction configuration
            nBins: Number of histogram bins
            computeEntropy: Whether to compute entropy
        """
        super().__init__(config)
        self.nBins = nBins
        self.computeEntropy = computeEntropy
        
    def extract(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Extract distribution features.
        
        Args:
            data: Input DataFrame
            
        Returns:
            DataFrame with distribution features
        """
        self._log("Extracting distribution features...")
        
        if self.config.inputColumns:
            numericCols = [c for c in self.config.inputColumns if c in data.columns]
        else:
            numericCols = data.select_dtypes(include=[np.number]).columns.tolist()
            
        features = {}
        
        for col in numericCols:
            colData = data[col].dropna()
            
            if len(colData) == 0:
                continue
                
            prefix = self._addPrefix(col)
            
            # Histogram features
            hist, binEdges = np.histogram(colData, bins=self.nBins, density=True)
            for i, binValue in enumerate(hist):
                features[f"{prefix}_bin_{i}"] = binValue
                
            # Entropy
            if self.computeEntropy:
                # Normalize histogram for entropy calculation
                histNorm = hist / (hist.sum() + 1e-10)
                entropy = -np.sum(histNorm * np.log(histNorm + 1e-10))
                features[f"{prefix}_entropy"] = entropy
                
            # Mode
            features[f"{prefix}_mode"] = stats.mode(colData, keepdims=False).mode
            
        self._extractedFeatureNames = list(features.keys())
        
        return pd.DataFrame([features])
    
    def getName(self) -> str:
        return "DistributionExtractor"
    
    def getRequiredColumns(self) -> List[str]:
        return self.config.inputColumns or []
