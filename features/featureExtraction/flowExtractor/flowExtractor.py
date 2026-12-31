"""
Flow Feature Extractor Module
==============================
Extracts network flow-level features.
"""

from typing import Any, Dict, List, Optional, Tuple
import pandas as pd
import numpy as np
from collections import Counter

from ..baseExtractor import BaseExtractor, ExtractionConfig


class FlowExtractor(BaseExtractor):
    """
    Extract flow-level features from network traffic.
    
    Computes features based on flow characteristics like
    source/destination IPs, ports, protocols, etc.
    """
    
    def __init__(
        self,
        config: Optional[ExtractionConfig] = None,
        srcIpCol: Optional[str] = None,
        dstIpCol: Optional[str] = None,
        srcPortCol: Optional[str] = None,
        dstPortCol: Optional[str] = None,
        protocolCol: Optional[str] = None,
        bytesCol: Optional[str] = None,
        packetsCol: Optional[str] = None,
        durationCol: Optional[str] = None
    ):
        """
        Initialize flow extractor.
        
        Args:
            config: Extraction configuration
            srcIpCol: Source IP column
            dstIpCol: Destination IP column
            srcPortCol: Source port column
            dstPortCol: Destination port column
            protocolCol: Protocol column
            bytesCol: Bytes column
            packetsCol: Packets column
            durationCol: Flow duration column
        """
        super().__init__(config)
        self.srcIpCol = srcIpCol
        self.dstIpCol = dstIpCol
        self.srcPortCol = srcPortCol
        self.dstPortCol = dstPortCol
        self.protocolCol = protocolCol
        self.bytesCol = bytesCol
        self.packetsCol = packetsCol
        self.durationCol = durationCol
        
    def extract(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Extract flow features.
        
        Args:
            data: Input DataFrame
            
        Returns:
            DataFrame with flow features
        """
        self._log("Extracting flow features...")
        
        features = pd.DataFrame(index=data.index)
        prefix = self._addPrefix("flow")
        
        # Port-based features
        if self.srcPortCol and self.srcPortCol in data.columns:
            features[f"{prefix}_src_port"] = data[self.srcPortCol]
            features[f"{prefix}_src_port_is_ephemeral"] = (
                data[self.srcPortCol] >= 49152
            ).astype(int)
            features[f"{prefix}_src_port_is_wellknown"] = (
                data[self.srcPortCol] < 1024
            ).astype(int)
            
        if self.dstPortCol and self.dstPortCol in data.columns:
            features[f"{prefix}_dst_port"] = data[self.dstPortCol]
            features[f"{prefix}_dst_port_is_ephemeral"] = (
                data[self.dstPortCol] >= 49152
            ).astype(int)
            features[f"{prefix}_dst_port_is_wellknown"] = (
                data[self.dstPortCol] < 1024
            ).astype(int)
            features[f"{prefix}_dst_is_http"] = (
                data[self.dstPortCol].isin([80, 8080])
            ).astype(int)
            features[f"{prefix}_dst_is_https"] = (
                data[self.dstPortCol] == 443
            ).astype(int)
            features[f"{prefix}_dst_is_dns"] = (
                data[self.dstPortCol] == 53
            ).astype(int)
            
        # Protocol features
        if self.protocolCol and self.protocolCol in data.columns:
            protocolData = data[self.protocolCol]
            features[f"{prefix}_protocol"] = protocolData
            
            # One-hot encode common protocols
            features[f"{prefix}_is_tcp"] = (
                protocolData.astype(str).str.lower().isin(["tcp", "6"])
            ).astype(int)
            features[f"{prefix}_is_udp"] = (
                protocolData.astype(str).str.lower().isin(["udp", "17"])
            ).astype(int)
            features[f"{prefix}_is_icmp"] = (
                protocolData.astype(str).str.lower().isin(["icmp", "1"])
            ).astype(int)
            
        # Rate features
        if self.bytesCol and self.bytesCol in data.columns:
            features[f"{prefix}_bytes"] = data[self.bytesCol]
            
            if self.durationCol and self.durationCol in data.columns:
                duration = data[self.durationCol].replace(0, np.nan)
                features[f"{prefix}_bytes_per_second"] = data[self.bytesCol] / duration
                
            if self.packetsCol and self.packetsCol in data.columns:
                packets = data[self.packetsCol].replace(0, np.nan)
                features[f"{prefix}_bytes_per_packet"] = data[self.bytesCol] / packets
                
        if self.packetsCol and self.packetsCol in data.columns:
            features[f"{prefix}_packets"] = data[self.packetsCol]
            
            if self.durationCol and self.durationCol in data.columns:
                duration = data[self.durationCol].replace(0, np.nan)
                features[f"{prefix}_packets_per_second"] = data[self.packetsCol] / duration
                
        # IP-based features
        if self.srcIpCol and self.srcIpCol in data.columns:
            features = pd.concat([
                features,
                self._extractIpFeatures(data[self.srcIpCol], f"{prefix}_src")
            ], axis=1)
            
        if self.dstIpCol and self.dstIpCol in data.columns:
            features = pd.concat([
                features,
                self._extractIpFeatures(data[self.dstIpCol], f"{prefix}_dst")
            ], axis=1)
            
        self._extractedFeatureNames = features.columns.tolist()
        
        if self.config.keepOriginal:
            return pd.concat([data, features], axis=1)
        return features
    
    def _extractIpFeatures(self, ipSeries: pd.Series, prefix: str) -> pd.DataFrame:
        """Extract features from IP addresses."""
        features = pd.DataFrame(index=ipSeries.index)
        
        for idx, ip in ipSeries.items():
            if ip is None or (isinstance(ip, float) and np.isnan(ip)):
                continue
                
            ipStr = str(ip)
            
            # Check IP type
            if ":" in ipStr:
                # IPv6
                features.loc[idx, f"{prefix}_is_ipv6"] = 1
                features.loc[idx, f"{prefix}_is_ipv4"] = 0
            else:
                # IPv4
                features.loc[idx, f"{prefix}_is_ipv6"] = 0
                features.loc[idx, f"{prefix}_is_ipv4"] = 1
                
                try:
                    octets = [int(o) for o in ipStr.split(".")]
                    if len(octets) == 4:
                        # Private IP detection
                        isPrivate = (
                            octets[0] == 10 or
                            (octets[0] == 172 and 16 <= octets[1] <= 31) or
                            (octets[0] == 192 and octets[1] == 168) or
                            octets[0] == 127
                        )
                        features.loc[idx, f"{prefix}_is_private"] = int(isPrivate)
                        
                        # Multicast detection
                        features.loc[idx, f"{prefix}_is_multicast"] = int(224 <= octets[0] <= 239)
                        
                        # First octet for class detection
                        features.loc[idx, f"{prefix}_first_octet"] = octets[0]
                except (ValueError, AttributeError):
                    pass
                    
        return features
    
    def getName(self) -> str:
        return "FlowExtractor"
    
    def getRequiredColumns(self) -> List[str]:
        cols = []
        for col in [self.srcIpCol, self.dstIpCol, self.srcPortCol, 
                    self.dstPortCol, self.protocolCol, self.bytesCol,
                    self.packetsCol, self.durationCol]:
            if col:
                cols.append(col)
        return cols


class BidirectionalFlowExtractor(BaseExtractor):
    """
    Extract bidirectional flow features.
    
    Computes features for both forward and backward directions.
    """
    
    def __init__(
        self,
        config: Optional[ExtractionConfig] = None,
        fwdBytesCol: Optional[str] = None,
        bwdBytesCol: Optional[str] = None,
        fwdPacketsCol: Optional[str] = None,
        bwdPacketsCol: Optional[str] = None,
        fwdIatCol: Optional[str] = None,
        bwdIatCol: Optional[str] = None
    ):
        """
        Initialize bidirectional flow extractor.
        
        Args:
            config: Extraction configuration
            fwdBytesCol: Forward bytes column
            bwdBytesCol: Backward bytes column
            fwdPacketsCol: Forward packets column
            bwdPacketsCol: Backward packets column
            fwdIatCol: Forward IAT column
            bwdIatCol: Backward IAT column
        """
        super().__init__(config)
        self.fwdBytesCol = fwdBytesCol
        self.bwdBytesCol = bwdBytesCol
        self.fwdPacketsCol = fwdPacketsCol
        self.bwdPacketsCol = bwdPacketsCol
        self.fwdIatCol = fwdIatCol
        self.bwdIatCol = bwdIatCol
        
    def extract(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Extract bidirectional flow features.
        
        Args:
            data: Input DataFrame
            
        Returns:
            DataFrame with bidirectional features
        """
        self._log("Extracting bidirectional flow features...")
        
        features = pd.DataFrame(index=data.index)
        prefix = self._addPrefix("bidir")
        
        # Byte ratios
        if self.fwdBytesCol and self.bwdBytesCol:
            if self.fwdBytesCol in data.columns and self.bwdBytesCol in data.columns:
                fwdBytes = data[self.fwdBytesCol]
                bwdBytes = data[self.bwdBytesCol]
                
                totalBytes = fwdBytes + bwdBytes
                features[f"{prefix}_total_bytes"] = totalBytes
                
                # Ratio (protected against division by zero)
                totalBytes = totalBytes.replace(0, np.nan)
                features[f"{prefix}_fwd_bytes_ratio"] = fwdBytes / totalBytes
                features[f"{prefix}_bwd_bytes_ratio"] = bwdBytes / totalBytes
                
                # Byte difference
                features[f"{prefix}_bytes_diff"] = fwdBytes - bwdBytes
                features[f"{prefix}_bytes_abs_diff"] = (fwdBytes - bwdBytes).abs()
                
        # Packet ratios
        if self.fwdPacketsCol and self.bwdPacketsCol:
            if self.fwdPacketsCol in data.columns and self.bwdPacketsCol in data.columns:
                fwdPkts = data[self.fwdPacketsCol]
                bwdPkts = data[self.bwdPacketsCol]
                
                totalPkts = fwdPkts + bwdPkts
                features[f"{prefix}_total_packets"] = totalPkts
                
                totalPkts = totalPkts.replace(0, np.nan)
                features[f"{prefix}_fwd_packets_ratio"] = fwdPkts / totalPkts
                features[f"{prefix}_bwd_packets_ratio"] = bwdPkts / totalPkts
                
                # Bytes per packet in each direction
                if self.fwdBytesCol and self.bwdBytesCol:
                    fwdBytes = data[self.fwdBytesCol]
                    bwdBytes = data[self.bwdBytesCol]
                    
                    fwdPktsNonZero = fwdPkts.replace(0, np.nan)
                    bwdPktsNonZero = bwdPkts.replace(0, np.nan)
                    
                    features[f"{prefix}_fwd_bytes_per_packet"] = fwdBytes / fwdPktsNonZero
                    features[f"{prefix}_bwd_bytes_per_packet"] = bwdBytes / bwdPktsNonZero
                    
        # IAT ratios
        if self.fwdIatCol and self.bwdIatCol:
            if self.fwdIatCol in data.columns and self.bwdIatCol in data.columns:
                fwdIat = data[self.fwdIatCol]
                bwdIat = data[self.bwdIatCol]
                
                features[f"{prefix}_iat_diff"] = fwdIat - bwdIat
                
                totalIat = fwdIat + bwdIat
                totalIat = totalIat.replace(0, np.nan)
                features[f"{prefix}_fwd_iat_ratio"] = fwdIat / totalIat
                
        self._extractedFeatureNames = features.columns.tolist()
        
        if self.config.keepOriginal:
            return pd.concat([data, features], axis=1)
        return features
    
    def getName(self) -> str:
        return "BidirectionalFlowExtractor"
    
    def getRequiredColumns(self) -> List[str]:
        cols = []
        for col in [self.fwdBytesCol, self.bwdBytesCol, self.fwdPacketsCol,
                    self.bwdPacketsCol, self.fwdIatCol, self.bwdIatCol]:
            if col:
                cols.append(col)
        return cols


class TCPFlagsExtractor(BaseExtractor):
    """
    Extract TCP flags-based features.
    
    Analyzes TCP flag patterns for anomaly detection.
    """
    
    # TCP flag bit positions
    TCP_FLAGS = {
        "FIN": 0x01,
        "SYN": 0x02,
        "RST": 0x04,
        "PSH": 0x08,
        "ACK": 0x10,
        "URG": 0x20,
        "ECE": 0x40,
        "CWR": 0x80
    }
    
    def __init__(
        self,
        config: Optional[ExtractionConfig] = None,
        tcpFlagsCol: Optional[str] = None,
        fwdFlagsCol: Optional[str] = None,
        bwdFlagsCol: Optional[str] = None
    ):
        """
        Initialize TCP flags extractor.
        
        Args:
            config: Extraction configuration
            tcpFlagsCol: Column with TCP flags (numeric or string)
            fwdFlagsCol: Forward direction flags
            bwdFlagsCol: Backward direction flags
        """
        super().__init__(config)
        self.tcpFlagsCol = tcpFlagsCol
        self.fwdFlagsCol = fwdFlagsCol
        self.bwdFlagsCol = bwdFlagsCol
        
    def extract(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Extract TCP flags features.
        
        Args:
            data: Input DataFrame
            
        Returns:
            DataFrame with TCP flags features
        """
        self._log("Extracting TCP flags features...")
        
        features = pd.DataFrame(index=data.index)
        prefix = self._addPrefix("tcp")
        
        # Main flags column
        if self.tcpFlagsCol and self.tcpFlagsCol in data.columns:
            features = pd.concat([
                features,
                self._extractFlagFeatures(data[self.tcpFlagsCol], prefix)
            ], axis=1)
            
        # Forward flags
        if self.fwdFlagsCol and self.fwdFlagsCol in data.columns:
            features = pd.concat([
                features,
                self._extractFlagFeatures(data[self.fwdFlagsCol], f"{prefix}_fwd")
            ], axis=1)
            
        # Backward flags
        if self.bwdFlagsCol and self.bwdFlagsCol in data.columns:
            features = pd.concat([
                features,
                self._extractFlagFeatures(data[self.bwdFlagsCol], f"{prefix}_bwd")
            ], axis=1)
            
        self._extractedFeatureNames = features.columns.tolist()
        
        if self.config.keepOriginal:
            return pd.concat([data, features], axis=1)
        return features
    
    def _extractFlagFeatures(self, flagSeries: pd.Series, prefix: str) -> pd.DataFrame:
        """Extract features from TCP flags."""
        features = pd.DataFrame(index=flagSeries.index)
        
        for idx, flags in flagSeries.items():
            if flags is None or (isinstance(flags, float) and np.isnan(flags)):
                continue
                
            flagValue = self._parseFlags(flags)
            
            # Individual flag presence
            for flagName, flagBit in self.TCP_FLAGS.items():
                features.loc[idx, f"{prefix}_{flagName.lower()}"] = int(bool(flagValue & flagBit))
                
            # Flag combinations
            features.loc[idx, f"{prefix}_flag_count"] = bin(flagValue).count("1")
            features.loc[idx, f"{prefix}_is_syn_only"] = int(flagValue == 0x02)
            features.loc[idx, f"{prefix}_is_syn_ack"] = int(flagValue == 0x12)
            features.loc[idx, f"{prefix}_is_fin_ack"] = int(flagValue == 0x11)
            features.loc[idx, f"{prefix}_is_rst"] = int(bool(flagValue & 0x04))
            
        return features
    
    def _parseFlags(self, flags: Any) -> int:
        """Parse TCP flags from various formats."""
        if isinstance(flags, int):
            return flags
        elif isinstance(flags, str):
            # Check if it's a hex string
            if flags.startswith("0x"):
                return int(flags, 16)
            # Check if it's a string of flag letters
            flagValue = 0
            for flagName, flagBit in self.TCP_FLAGS.items():
                if flagName[0] in flags.upper():
                    flagValue |= flagBit
            return flagValue
        return 0
    
    def getName(self) -> str:
        return "TCPFlagsExtractor"
    
    def getRequiredColumns(self) -> List[str]:
        cols = []
        for col in [self.tcpFlagsCol, self.fwdFlagsCol, self.bwdFlagsCol]:
            if col:
                cols.append(col)
        return cols


class ConnectionStateExtractor(BaseExtractor):
    """
    Extract connection state features.
    
    Analyzes connection establishment, data transfer, and termination patterns.
    """
    
    # Common connection states
    CONNECTION_STATES = {
        "S0": 0,    # Connection attempt seen, no reply
        "S1": 1,    # Connection established, not terminated
        "SF": 2,    # Normal establishment and termination
        "REJ": 3,   # Connection rejected
        "S2": 4,    # Connection established and close attempted
        "S3": 5,    # Connection established and close attempted
        "RSTO": 6,  # Connection established, originator aborted
        "RSTR": 7,  # Connection established, responder aborted
        "RSTOS0": 8,  # Originator sent SYN, responder sent RST
        "RSTRH": 9,   # Responder sent SYN ACK, then RST
        "SH": 10,   # Originator sent SYN, received FIN
        "SHR": 11,  # Responder sent SYN ACK, received FIN
        "OTH": 12   # Other
    }
    
    def __init__(
        self,
        config: Optional[ExtractionConfig] = None,
        stateCol: Optional[str] = None
    ):
        """
        Initialize connection state extractor.
        
        Args:
            config: Extraction configuration
            stateCol: Column with connection state
        """
        super().__init__(config)
        self.stateCol = stateCol
        
    def extract(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Extract connection state features.
        
        Args:
            data: Input DataFrame
            
        Returns:
            DataFrame with connection state features
        """
        self._log("Extracting connection state features...")
        
        if not self.stateCol or self.stateCol not in data.columns:
            return pd.DataFrame()
            
        features = pd.DataFrame(index=data.index)
        prefix = self._addPrefix("conn")
        
        # Numeric encoding
        features[f"{prefix}_state_code"] = data[self.stateCol].map(
            lambda x: self.CONNECTION_STATES.get(str(x).upper(), -1)
        )
        
        # One-hot for important states
        stateData = data[self.stateCol].astype(str).str.upper()
        
        features[f"{prefix}_is_established"] = stateData.isin(["SF", "S1", "S2", "S3"]).astype(int)
        features[f"{prefix}_is_rejected"] = stateData.isin(["REJ", "S0"]).astype(int)
        features[f"{prefix}_is_reset"] = stateData.str.contains("RST").astype(int)
        features[f"{prefix}_is_normal"] = (stateData == "SF").astype(int)
        
        self._extractedFeatureNames = features.columns.tolist()
        
        if self.config.keepOriginal:
            return pd.concat([data, features], axis=1)
        return features
    
    def getName(self) -> str:
        return "ConnectionStateExtractor"
    
    def getRequiredColumns(self) -> List[str]:
        return [self.stateCol] if self.stateCol else []
