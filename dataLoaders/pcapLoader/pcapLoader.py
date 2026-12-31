"""
PCAP Loader Module
==================
Handles loading of PCAP/PCAPNG network packet capture files.
"""

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import pandas as pd
import numpy as np

from ..baseLoader import BaseLoader, LoaderConfig, LoaderResult


class PcapLoader(BaseLoader):
    """
    PCAP Data Loader for network packet captures.
    
    Supports PCAP and PCAPNG file formats. Extracts flow-level
    features from raw packet data.
    
    Features:
        - Packet-level feature extraction
        - Flow aggregation
        - Protocol parsing
        - Payload analysis (encrypted traffic indicators)
        
    Requirements:
        - scapy (optional, for advanced parsing)
        - dpkt (optional, lightweight alternative)
        
    Example:
        >>> loader = PcapLoader()
        >>> result = loader.load("path/to/capture.pcap")
        >>> print(result.numRows, result.numColumns)
    """
    
    supportedExtensions = [".pcap", ".pcapng", ".cap", ".PCAP", ".PCAPNG"]
    
    def __init__(self, config: Optional[LoaderConfig] = None):
        """
        Initialize PCAP loader.
        
        Args:
            config: Optional loader configuration
        """
        super().__init__(config)
        self._scapyAvailable = self._checkScapy()
        self._dpktAvailable = self._checkDpkt()
        
    def _checkScapy(self) -> bool:
        """Check if scapy is available."""
        try:
            import scapy.all
            return True
        except ImportError:
            return False
            
    def _checkDpkt(self) -> bool:
        """Check if dpkt is available."""
        try:
            import dpkt
            return True
        except ImportError:
            return False
    
    def load(
        self,
        source: Union[str, Path],
        extractFlows: bool = True,
        flowTimeout: int = 120,
        maxPackets: Optional[int] = None,
        **kwargs
    ) -> LoaderResult:
        """
        Load data from a PCAP file.
        
        Args:
            source: Path to the PCAP file
            extractFlows: Whether to aggregate packets into flows
            flowTimeout: Flow timeout in seconds
            maxPackets: Maximum packets to process (None for all)
            **kwargs: Additional arguments
            
        Returns:
            LoaderResult with loaded data and metadata
            
        Raises:
            FileNotFoundError: If file doesn't exist
            ImportError: If no PCAP library is available
        """
        startTime = time.time()
        path = Path(source)
        
        if not path.exists():
            raise FileNotFoundError(f"PCAP file not found: {source}")
            
        if not self.canHandle(path):
            raise ValueError(f"Unsupported file type: {path.suffix}")
            
        if not self._scapyAvailable and not self._dpktAvailable:
            raise ImportError(
                "No PCAP parsing library available. "
                "Install scapy or dpkt: pip install scapy dpkt"
            )
        
        errors = []
        warnings = []
        
        try:
            # Extract packets
            if self._scapyAvailable:
                packets = self._loadWithScapy(path, maxPackets)
            else:
                packets = self._loadWithDpkt(path, maxPackets)
            
            # Convert to DataFrame
            if extractFlows:
                data = self._aggregateFlows(packets, flowTimeout)
            else:
                data = pd.DataFrame(packets)
                
            # Validate if configured
            if self.config.validateData:
                isValid, validationErrors = self.validate(data)
                if not isValid:
                    warnings.extend(validationErrors)
                    
        except Exception as e:
            self._logger.error(f"Error loading PCAP: {e}")
            raise
            
        loadTime = time.time() - startTime
        
        return LoaderResult(
            data=data,
            metadata={
                "source": str(path.absolute()),
                "extractFlows": extractFlows,
                "flowTimeout": flowTimeout,
                "totalPackets": len(packets),
                "parsingLibrary": "scapy" if self._scapyAvailable else "dpkt"
            },
            fileType="pcap",
            numRows=len(data),
            numColumns=len(data.columns),
            columnNames=list(data.columns),
            dtypes={col: str(dtype) for col, dtype in data.dtypes.items()},
            memoryUsage=data.memory_usage(deep=True).sum() / 1024**2,
            loadTime=loadTime,
            errors=errors,
            warnings=warnings
        )
    
    def _loadWithScapy(
        self,
        path: Path,
        maxPackets: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Load PCAP using scapy.
        
        Args:
            path: Path to PCAP file
            maxPackets: Maximum packets to read
            
        Returns:
            List of packet dictionaries
        """
        from scapy.all import rdpcap, IP, TCP, UDP, Ether
        
        packets = rdpcap(str(path), count=maxPackets or -1)
        
        extractedPackets = []
        
        for pkt in packets:
            packetInfo = {
                "timestamp": float(pkt.time),
                "length": len(pkt),
                "protocol": None,
                "srcIp": None,
                "dstIp": None,
                "srcPort": None,
                "dstPort": None,
                "tcpFlags": None,
                "payloadLength": 0,
                "ttl": None
            }
            
            if pkt.haslayer(IP):
                ip = pkt[IP]
                packetInfo["srcIp"] = ip.src
                packetInfo["dstIp"] = ip.dst
                packetInfo["protocol"] = ip.proto
                packetInfo["ttl"] = ip.ttl
                
                if pkt.haslayer(TCP):
                    tcp = pkt[TCP]
                    packetInfo["srcPort"] = tcp.sport
                    packetInfo["dstPort"] = tcp.dport
                    packetInfo["tcpFlags"] = str(tcp.flags)
                    if tcp.payload:
                        packetInfo["payloadLength"] = len(tcp.payload)
                        
                elif pkt.haslayer(UDP):
                    udp = pkt[UDP]
                    packetInfo["srcPort"] = udp.sport
                    packetInfo["dstPort"] = udp.dport
                    if udp.payload:
                        packetInfo["payloadLength"] = len(udp.payload)
            
            extractedPackets.append(packetInfo)
            
        return extractedPackets
    
    def _loadWithDpkt(
        self,
        path: Path,
        maxPackets: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Load PCAP using dpkt.
        
        Args:
            path: Path to PCAP file
            maxPackets: Maximum packets to read
            
        Returns:
            List of packet dictionaries
        """
        import dpkt
        import socket
        
        extractedPackets = []
        count = 0
        
        with open(path, "rb") as f:
            # Try PCAP first, then PCAPNG
            try:
                pcap = dpkt.pcap.Reader(f)
            except ValueError:
                f.seek(0)
                pcap = dpkt.pcapng.Reader(f)
            
            for timestamp, buf in pcap:
                if maxPackets and count >= maxPackets:
                    break
                    
                packetInfo = {
                    "timestamp": timestamp,
                    "length": len(buf),
                    "protocol": None,
                    "srcIp": None,
                    "dstIp": None,
                    "srcPort": None,
                    "dstPort": None,
                    "tcpFlags": None,
                    "payloadLength": 0,
                    "ttl": None
                }
                
                try:
                    eth = dpkt.ethernet.Ethernet(buf)
                    
                    if isinstance(eth.data, dpkt.ip.IP):
                        ip = eth.data
                        packetInfo["srcIp"] = socket.inet_ntoa(ip.src)
                        packetInfo["dstIp"] = socket.inet_ntoa(ip.dst)
                        packetInfo["protocol"] = ip.p
                        packetInfo["ttl"] = ip.ttl
                        
                        if isinstance(ip.data, dpkt.tcp.TCP):
                            tcp = ip.data
                            packetInfo["srcPort"] = tcp.sport
                            packetInfo["dstPort"] = tcp.dport
                            packetInfo["tcpFlags"] = tcp.flags
                            packetInfo["payloadLength"] = len(tcp.data)
                            
                        elif isinstance(ip.data, dpkt.udp.UDP):
                            udp = ip.data
                            packetInfo["srcPort"] = udp.sport
                            packetInfo["dstPort"] = udp.dport
                            packetInfo["payloadLength"] = len(udp.data)
                            
                except Exception:
                    pass
                    
                extractedPackets.append(packetInfo)
                count += 1
                
        return extractedPackets
    
    def _aggregateFlows(
        self,
        packets: List[Dict[str, Any]],
        flowTimeout: int = 120
    ) -> pd.DataFrame:
        """
        Aggregate packets into bidirectional flows.
        
        Args:
            packets: List of packet dictionaries
            flowTimeout: Flow timeout in seconds
            
        Returns:
            DataFrame of flow-level features
        """
        flows = {}
        
        for pkt in packets:
            if not pkt["srcIp"] or not pkt["dstIp"]:
                continue
                
            # Create bidirectional flow key
            endpoints = tuple(sorted([
                (pkt["srcIp"], pkt["srcPort"] or 0),
                (pkt["dstIp"], pkt["dstPort"] or 0)
            ]))
            flowKey = (endpoints, pkt["protocol"])
            
            if flowKey not in flows:
                flows[flowKey] = {
                    "srcIp": pkt["srcIp"],
                    "dstIp": pkt["dstIp"],
                    "srcPort": pkt["srcPort"],
                    "dstPort": pkt["dstPort"],
                    "protocol": pkt["protocol"],
                    "startTime": pkt["timestamp"],
                    "endTime": pkt["timestamp"],
                    "totalPackets": 0,
                    "totalBytes": 0,
                    "fwdPackets": 0,
                    "bwdPackets": 0,
                    "fwdBytes": 0,
                    "bwdBytes": 0,
                    "packetLengths": [],
                    "interArrivalTimes": [],
                    "lastTimestamp": pkt["timestamp"]
                }
            
            flow = flows[flowKey]
            
            # Check for timeout
            if pkt["timestamp"] - flow["lastTimestamp"] > flowTimeout:
                # Start new flow
                flow["startTime"] = pkt["timestamp"]
                flow["totalPackets"] = 0
                flow["totalBytes"] = 0
                
            # Update flow statistics
            flow["endTime"] = pkt["timestamp"]
            flow["totalPackets"] += 1
            flow["totalBytes"] += pkt["length"]
            flow["packetLengths"].append(pkt["length"])
            
            if flow["totalPackets"] > 1:
                iat = pkt["timestamp"] - flow["lastTimestamp"]
                flow["interArrivalTimes"].append(iat)
                
            flow["lastTimestamp"] = pkt["timestamp"]
            
            # Determine direction
            if (pkt["srcIp"], pkt["srcPort"]) == (flow["srcIp"], flow["srcPort"]):
                flow["fwdPackets"] += 1
                flow["fwdBytes"] += pkt["length"]
            else:
                flow["bwdPackets"] += 1
                flow["bwdBytes"] += pkt["length"]
        
        # Calculate statistics and create DataFrame
        flowRecords = []
        
        for flowKey, flow in flows.items():
            pktLengths = flow["packetLengths"]
            iats = flow["interArrivalTimes"]
            
            record = {
                "srcIp": flow["srcIp"],
                "dstIp": flow["dstIp"],
                "srcPort": flow["srcPort"],
                "dstPort": flow["dstPort"],
                "protocol": flow["protocol"],
                "flowDuration": (flow["endTime"] - flow["startTime"]) * 1e6,  # microseconds
                "totalPackets": flow["totalPackets"],
                "totalBytes": flow["totalBytes"],
                "fwdPackets": flow["fwdPackets"],
                "bwdPackets": flow["bwdPackets"],
                "fwdBytes": flow["fwdBytes"],
                "bwdBytes": flow["bwdBytes"],
                "pktLenMin": min(pktLengths) if pktLengths else 0,
                "pktLenMax": max(pktLengths) if pktLengths else 0,
                "pktLenMean": np.mean(pktLengths) if pktLengths else 0,
                "pktLenStd": np.std(pktLengths) if len(pktLengths) > 1 else 0,
                "iatMin": min(iats) if iats else 0,
                "iatMax": max(iats) if iats else 0,
                "iatMean": np.mean(iats) if iats else 0,
                "iatStd": np.std(iats) if len(iats) > 1 else 0,
                "bytesPerSecond": flow["totalBytes"] / max(flow["endTime"] - flow["startTime"], 1e-6),
                "packetsPerSecond": flow["totalPackets"] / max(flow["endTime"] - flow["startTime"], 1e-6)
            }
            
            flowRecords.append(record)
            
        return pd.DataFrame(flowRecords)
    
    def validate(self, data: pd.DataFrame) -> Tuple[bool, List[str]]:
        """
        Validate loaded PCAP data.
        
        Args:
            data: DataFrame to validate
            
        Returns:
            Tuple of (is_valid, errors)
        """
        errors = []
        
        if data.empty:
            errors.append("No flows extracted from PCAP")
            
        return len(errors) == 0, errors
