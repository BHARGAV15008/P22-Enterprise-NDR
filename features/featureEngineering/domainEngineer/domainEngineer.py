"""
Domain-Specific Feature Engineering Module
===========================================
Network traffic specific feature engineering.
"""

from typing import Any, Dict, List, Optional, Tuple
import pandas as pd
import numpy as np
import hashlib

from ..baseEngineer import BaseEngineer, EngineeringConfig, EngineeringResult


class NetworkFlowEngineer(BaseEngineer):
    """
    Network flow feature engineer.
    
    Creates network-specific flow features.
    """
    
    def __init__(
        self,
        config: Optional[EngineeringConfig] = None,
        srcIpCol: Optional[str] = None,
        dstIpCol: Optional[str] = None,
        srcPortCol: Optional[str] = None,
        dstPortCol: Optional[str] = None,
        protocolCol: Optional[str] = None
    ):
        """
        Initialize network flow engineer.
        
        Args:
            config: Engineering configuration
            srcIpCol: Source IP column
            dstIpCol: Destination IP column
            srcPortCol: Source port column
            dstPortCol: Destination port column
            protocolCol: Protocol column
        """
        super().__init__(config)
        self.srcIpCol = srcIpCol
        self.dstIpCol = dstIpCol
        self.srcPortCol = srcPortCol
        self.dstPortCol = dstPortCol
        self.protocolCol = protocolCol
        
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "NetworkFlowEngineer":
        """
        Fit network flow engineer.
        
        Args:
            X: Feature DataFrame
            y: Target series (unused)
            
        Returns:
            Fitted engineer
        """
        self._originalFeatures = X.columns.tolist()
        
        # Auto-detect columns if not specified
        self._detectColumns(X)
        
        self._newFeatures = [
            "flow_id_hash",
            "is_well_known_port_src",
            "is_well_known_port_dst",
            "is_registered_port_src",
            "is_registered_port_dst",
            "port_difference",
            "port_sum",
            "is_symmetric_flow"
        ]
        
        self._isFitted = True
        return self
    
    def _detectColumns(self, X: pd.DataFrame):
        """Auto-detect network columns."""
        colNames = [c.lower() for c in X.columns]
        columns = X.columns.tolist()
        
        if self.srcIpCol is None:
            for i, name in enumerate(colNames):
                if any(k in name for k in ["src_ip", "source_ip", "srcip", "sip"]):
                    self.srcIpCol = columns[i]
                    break
                    
        if self.dstIpCol is None:
            for i, name in enumerate(colNames):
                if any(k in name for k in ["dst_ip", "dest_ip", "dstip", "dip"]):
                    self.dstIpCol = columns[i]
                    break
                    
        if self.srcPortCol is None:
            for i, name in enumerate(colNames):
                if any(k in name for k in ["src_port", "source_port", "sport"]):
                    self.srcPortCol = columns[i]
                    break
                    
        if self.dstPortCol is None:
            for i, name in enumerate(colNames):
                if any(k in name for k in ["dst_port", "dest_port", "dport"]):
                    self.dstPortCol = columns[i]
                    break
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform with network flow features.
        
        Args:
            X: Feature DataFrame
            
        Returns:
            DataFrame with flow features
        """
        if not self._isFitted:
            raise ValueError("Engineer not fitted. Call fit() first.")
            
        result = X.copy()
        
        # Flow ID hash
        if self.srcIpCol and self.dstIpCol and self.srcPortCol and self.dstPortCol:
            flowStrs = (
                X.get(self.srcIpCol, "").astype(str) + "_" +
                X.get(self.dstIpCol, "").astype(str) + "_" +
                X.get(self.srcPortCol, "0").astype(str) + "_" +
                X.get(self.dstPortCol, "0").astype(str)
            )
            result["flow_id_hash"] = flowStrs.apply(
                lambda x: int(hashlib.md5(x.encode()).hexdigest()[:8], 16)
            )
        else:
            result["flow_id_hash"] = 0
            
        # Well-known ports (0-1023)
        if self.srcPortCol and self.srcPortCol in X.columns:
            result["is_well_known_port_src"] = (X[self.srcPortCol] < 1024).astype(int)
            result["is_registered_port_src"] = (
                (X[self.srcPortCol] >= 1024) & (X[self.srcPortCol] < 49152)
            ).astype(int)
        else:
            result["is_well_known_port_src"] = 0
            result["is_registered_port_src"] = 0
            
        if self.dstPortCol and self.dstPortCol in X.columns:
            result["is_well_known_port_dst"] = (X[self.dstPortCol] < 1024).astype(int)
            result["is_registered_port_dst"] = (
                (X[self.dstPortCol] >= 1024) & (X[self.dstPortCol] < 49152)
            ).astype(int)
        else:
            result["is_well_known_port_dst"] = 0
            result["is_registered_port_dst"] = 0
            
        # Port features
        if self.srcPortCol and self.dstPortCol:
            if self.srcPortCol in X.columns and self.dstPortCol in X.columns:
                result["port_difference"] = abs(X[self.srcPortCol] - X[self.dstPortCol])
                result["port_sum"] = X[self.srcPortCol] + X[self.dstPortCol]
                result["is_symmetric_flow"] = (X[self.srcPortCol] == X[self.dstPortCol]).astype(int)
            else:
                result["port_difference"] = 0
                result["port_sum"] = 0
                result["is_symmetric_flow"] = 0
        else:
            result["port_difference"] = 0
            result["port_sum"] = 0
            result["is_symmetric_flow"] = 0
            
        return result
    
    def getName(self) -> str:
        return "NetworkFlowEngineer"


class ProtocolEngineer(BaseEngineer):
    """
    Protocol-specific feature engineer.
    
    Creates protocol-based features.
    """
    
    COMMON_PORTS = {
        "http": [80, 8080, 8000],
        "https": [443, 8443],
        "ssh": [22],
        "ftp": [20, 21],
        "smtp": [25, 465, 587],
        "dns": [53],
        "mysql": [3306],
        "postgres": [5432],
        "rdp": [3389],
        "telnet": [23]
    }
    
    def __init__(
        self,
        config: Optional[EngineeringConfig] = None,
        portCol: Optional[str] = None,
        protocolCol: Optional[str] = None
    ):
        """
        Initialize protocol engineer.
        
        Args:
            config: Engineering configuration
            portCol: Port column name
            protocolCol: Protocol column name
        """
        super().__init__(config)
        self.portCol = portCol
        self.protocolCol = protocolCol
        
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "ProtocolEngineer":
        """
        Fit protocol engineer.
        
        Args:
            X: Feature DataFrame
            y: Target series (unused)
            
        Returns:
            Fitted engineer
        """
        self._originalFeatures = X.columns.tolist()
        
        # Auto-detect port column
        if self.portCol is None:
            for col in X.columns:
                if any(k in col.lower() for k in ["port", "dport", "dst_port"]):
                    self.portCol = col
                    break
                    
        self._newFeatures = [f"is_{proto}_port" for proto in self.COMMON_PORTS.keys()]
        self._newFeatures.append("detected_protocol")
        
        self._isFitted = True
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform with protocol features.
        
        Args:
            X: Feature DataFrame
            
        Returns:
            DataFrame with protocol features
        """
        if not self._isFitted:
            raise ValueError("Engineer not fitted. Call fit() first.")
            
        result = X.copy()
        
        if self.portCol and self.portCol in X.columns:
            ports = X[self.portCol]
            
            for proto, protoPort in self.COMMON_PORTS.items():
                result[f"is_{proto}_port"] = ports.isin(protoPort).astype(int)
                
            # Detected protocol based on port
            def detectProtocol(port):
                for proto, protoPorts in self.COMMON_PORTS.items():
                    if port in protoPorts:
                        return proto
                return "unknown"
                
            result["detected_protocol"] = ports.apply(detectProtocol)
        else:
            for proto in self.COMMON_PORTS.keys():
                result[f"is_{proto}_port"] = 0
            result["detected_protocol"] = "unknown"
            
        return result
    
    def getName(self) -> str:
        return "ProtocolEngineer"


class TrafficPatternEngineer(BaseEngineer):
    """
    Traffic pattern feature engineer.
    
    Creates features based on traffic patterns.
    """
    
    def __init__(
        self,
        config: Optional[EngineeringConfig] = None,
        bytesCol: Optional[str] = None,
        packetsCol: Optional[str] = None,
        durationCol: Optional[str] = None
    ):
        """
        Initialize traffic pattern engineer.
        
        Args:
            config: Engineering configuration
            bytesCol: Bytes column
            packetsCol: Packets column
            durationCol: Duration column
        """
        super().__init__(config)
        self.bytesCol = bytesCol
        self.packetsCol = packetsCol
        self.durationCol = durationCol
        
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "TrafficPatternEngineer":
        """
        Fit traffic pattern engineer.
        
        Args:
            X: Feature DataFrame
            y: Target series (unused)
            
        Returns:
            Fitted engineer
        """
        self._originalFeatures = X.columns.tolist()
        
        # Auto-detect columns
        self._detectColumns(X)
        
        self._newFeatures = [
            "bytes_per_packet",
            "packets_per_second",
            "bytes_per_second",
            "is_large_flow",
            "is_small_flow",
            "is_long_duration",
            "is_short_burst",
            "flow_intensity"
        ]
        
        self._isFitted = True
        return self
    
    def _detectColumns(self, X: pd.DataFrame):
        """Auto-detect traffic columns."""
        for col in X.columns:
            colLower = col.lower()
            
            if self.bytesCol is None:
                if any(k in colLower for k in ["byte", "octets", "totlen"]):
                    self.bytesCol = col
                    
            if self.packetsCol is None:
                if any(k in colLower for k in ["packet", "pkt", "totpkt"]):
                    self.packetsCol = col
                    
            if self.durationCol is None:
                if any(k in colLower for k in ["duration", "dur", "flow_dur"]):
                    self.durationCol = col
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform with traffic pattern features.
        
        Args:
            X: Feature DataFrame
            
        Returns:
            DataFrame with pattern features
        """
        if not self._isFitted:
            raise ValueError("Engineer not fitted. Call fit() first.")
            
        result = X.copy()
        
        # Extract values with defaults
        if self.bytesCol and self.bytesCol in X.columns:
            bytes_vals = X[self.bytesCol].fillna(0)
        else:
            bytes_vals = pd.Series(0, index=X.index)
            
        if self.packetsCol and self.packetsCol in X.columns:
            packets_vals = X[self.packetsCol].fillna(1).replace(0, 1)
        else:
            packets_vals = pd.Series(1, index=X.index)
            
        if self.durationCol and self.durationCol in X.columns:
            duration_vals = X[self.durationCol].fillna(1).replace(0, 1)
        else:
            duration_vals = pd.Series(1, index=X.index)
            
        # Calculate features
        result["bytes_per_packet"] = bytes_vals / packets_vals
        result["packets_per_second"] = packets_vals / duration_vals
        result["bytes_per_second"] = bytes_vals / duration_vals
        
        # Categorization features
        bytesMedian = bytes_vals.median()
        durationMedian = duration_vals.median()
        
        result["is_large_flow"] = (bytes_vals > bytesMedian * 2).astype(int)
        result["is_small_flow"] = (bytes_vals < bytesMedian * 0.1).astype(int)
        result["is_long_duration"] = (duration_vals > durationMedian * 2).astype(int)
        result["is_short_burst"] = (
            (duration_vals < durationMedian * 0.1) & 
            (packets_vals > packets_vals.median())
        ).astype(int)
        
        # Flow intensity
        result["flow_intensity"] = (
            bytes_vals / (duration_vals * packets_vals)
        ).replace([np.inf, -np.inf], 0).fillna(0)
        
        return result
    
    def getName(self) -> str:
        return "TrafficPatternEngineer"


class EntropyEngineer(BaseEngineer):
    """
    Entropy-based feature engineer for encrypted traffic.
    
    Creates entropy and randomness features.
    """
    
    def __init__(
        self,
        config: Optional[EngineeringConfig] = None,
        payloadCol: Optional[str] = None
    ):
        """
        Initialize entropy engineer.
        
        Args:
            config: Engineering configuration
            payloadCol: Payload column name
        """
        super().__init__(config)
        self.payloadCol = payloadCol
        
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "EntropyEngineer":
        """
        Fit entropy engineer.
        
        Args:
            X: Feature DataFrame
            y: Target series (unused)
            
        Returns:
            Fitted engineer
        """
        self._originalFeatures = X.columns.tolist()
        
        # Find numeric columns that might represent payload data
        numericCols = X.select_dtypes(include=[np.number]).columns.tolist()
        self._entropyColumns = numericCols[:min(10, len(numericCols))]
        
        self._newFeatures = [
            "row_entropy",
            "row_uniformity",
            "row_concentration",
            "is_high_entropy",
            "entropy_category"
        ]
        
        self._isFitted = True
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform with entropy features.
        
        Args:
            X: Feature DataFrame
            
        Returns:
            DataFrame with entropy features
        """
        if not self._isFitted:
            raise ValueError("Engineer not fitted. Call fit() first.")
            
        result = X.copy()
        
        # Calculate row-wise entropy across selected numeric columns
        numericData = X[self._entropyColumns].fillna(0)
        
        # Normalize each row
        rowSums = numericData.abs().sum(axis=1).replace(0, 1)
        normalizedData = numericData.abs().div(rowSums, axis=0)
        
        # Calculate entropy
        def calcEntropy(row):
            row = row[row > 0]
            if len(row) == 0:
                return 0
            return -np.sum(row * np.log2(row + 1e-10))
            
        result["row_entropy"] = normalizedData.apply(calcEntropy, axis=1)
        
        # Uniformity (how evenly distributed)
        maxEntropy = np.log2(len(self._entropyColumns))
        result["row_uniformity"] = result["row_entropy"] / max(maxEntropy, 1)
        
        # Concentration (opposite of entropy)
        result["row_concentration"] = 1 - result["row_uniformity"]
        
        # High entropy indicator
        entropyMedian = result["row_entropy"].median()
        result["is_high_entropy"] = (result["row_entropy"] > entropyMedian).astype(int)
        
        # Entropy category
        def categorizeEntropy(e):
            if e < 0.5:
                return "low"
            elif e < 1.5:
                return "medium"
            elif e < 2.5:
                return "high"
            else:
                return "very_high"
                
        result["entropy_category"] = result["row_entropy"].apply(categorizeEntropy)
        
        return result
    
    def getName(self) -> str:
        return "EntropyEngineer"


class AnomalyIndicatorEngineer(BaseEngineer):
    """
    Anomaly indicator feature engineer.
    
    Creates features indicating potential anomalies.
    """
    
    def __init__(
        self,
        config: Optional[EngineeringConfig] = None,
        anomalyThresholds: Optional[Dict[str, float]] = None
    ):
        """
        Initialize anomaly indicator engineer.
        
        Args:
            config: Engineering configuration
            anomalyThresholds: Custom anomaly thresholds
        """
        super().__init__(config)
        self.anomalyThresholds = anomalyThresholds or {}
        self._columnBounds: Dict[str, Tuple[float, float]] = {}
        
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "AnomalyIndicatorEngineer":
        """
        Fit anomaly indicator engineer.
        
        Args:
            X: Feature DataFrame
            y: Target series (unused)
            
        Returns:
            Fitted engineer
        """
        self._originalFeatures = X.columns.tolist()
        numericCols = X.select_dtypes(include=[np.number]).columns.tolist()
        
        # Calculate bounds for each column
        self._columnBounds = {}
        for col in numericCols:
            q1 = X[col].quantile(0.01)
            q99 = X[col].quantile(0.99)
            mean = X[col].mean()
            std = X[col].std()
            
            self._columnBounds[col] = {
                "q01": q1,
                "q99": q99,
                "mean": mean,
                "std": std,
                "lower": mean - 3 * std,
                "upper": mean + 3 * std
            }
            
        self._newFeatures = [
            "anomaly_score",
            "n_anomalous_features",
            "most_anomalous_feature_idx",
            "is_potential_anomaly"
        ]
        
        self._isFitted = True
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform with anomaly indicator features.
        
        Args:
            X: Feature DataFrame
            
        Returns:
            DataFrame with anomaly features
        """
        if not self._isFitted:
            raise ValueError("Engineer not fitted. Call fit() first.")
            
        result = X.copy()
        
        # Calculate anomaly scores per column
        anomalyScores = np.zeros((len(X), len(self._columnBounds)))
        columns = list(self._columnBounds.keys())
        
        for i, col in enumerate(columns):
            if col not in X.columns:
                continue
                
            bounds = self._columnBounds[col]
            values = X[col].fillna(bounds["mean"])
            
            # Calculate z-scores
            if bounds["std"] > 0:
                zScores = np.abs((values - bounds["mean"]) / bounds["std"])
            else:
                zScores = np.zeros(len(values))
                
            anomalyScores[:, i] = zScores
            
        # Aggregate anomaly features
        result["anomaly_score"] = np.mean(anomalyScores, axis=1)
        result["n_anomalous_features"] = np.sum(anomalyScores > 3, axis=1)
        result["most_anomalous_feature_idx"] = np.argmax(anomalyScores, axis=1)
        result["is_potential_anomaly"] = (result["anomaly_score"] > 2).astype(int)
        
        return result
    
    def getName(self) -> str:
        return "AnomalyIndicatorEngineer"
