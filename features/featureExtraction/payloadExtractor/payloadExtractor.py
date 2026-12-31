"""
Payload Feature Extractor Module
=================================
Extracts features from packet payload data.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import pandas as pd
import numpy as np
from collections import Counter
import math

from ..baseExtractor import BaseExtractor, ExtractionConfig


class PayloadExtractor(BaseExtractor):
    """
    Extract features from packet payloads.
    
    Features include byte distribution, entropy, printable ratio, etc.
    """
    
    def __init__(
        self,
        config: Optional[ExtractionConfig] = None,
        payloadCol: str = "payload",
        maxBytes: int = 1500,
        nBins: int = 256
    ):
        """
        Initialize payload extractor.
        
        Args:
            config: Extraction configuration
            payloadCol: Column containing payload bytes
            maxBytes: Maximum bytes to analyze
            nBins: Number of bins for byte distribution
        """
        super().__init__(config)
        self.payloadCol = payloadCol
        self.maxBytes = maxBytes
        self.nBins = nBins
        
    def extract(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Extract payload features.
        
        Args:
            data: Input DataFrame
            
        Returns:
            DataFrame with payload features
        """
        self._log("Extracting payload features...")
        
        if self.payloadCol not in data.columns:
            self._log(f"Payload column '{self.payloadCol}' not found")
            return pd.DataFrame()
            
        features = pd.DataFrame(index=data.index)
        prefix = self._addPrefix("payload")
        
        for idx, payload in data[self.payloadCol].items():
            if payload is None or (isinstance(payload, float) and np.isnan(payload)):
                continue
                
            payloadBytes = self._toBytes(payload)
            
            if payloadBytes is None or len(payloadBytes) == 0:
                continue
                
            # Limit bytes analyzed
            payloadBytes = payloadBytes[:self.maxBytes]
            
            # Basic features
            features.loc[idx, f"{prefix}_length"] = len(payloadBytes)
            
            # Byte distribution features
            byteFeatures = self._extractByteFeatures(payloadBytes, prefix)
            for key, value in byteFeatures.items():
                features.loc[idx, key] = value
                
        self._extractedFeatureNames = features.columns.tolist()
        
        if self.config.keepOriginal:
            return pd.concat([data, features], axis=1)
        return features
    
    def _toBytes(self, payload: Any) -> Optional[bytes]:
        """Convert payload to bytes."""
        if isinstance(payload, bytes):
            return payload
        elif isinstance(payload, str):
            try:
                return bytes.fromhex(payload.replace(" ", "").replace(":", ""))
            except ValueError:
                return payload.encode("utf-8", errors="ignore")
        elif isinstance(payload, (list, np.ndarray)):
            return bytes(payload)
        return None
    
    def _extractByteFeatures(self, payload: bytes, prefix: str) -> Dict[str, float]:
        """Extract features from byte sequence."""
        features = {}
        
        # Byte frequency distribution
        byteCounts = Counter(payload)
        totalBytes = len(payload)
        
        # Entropy
        entropy = 0.0
        for count in byteCounts.values():
            if count > 0:
                prob = count / totalBytes
                entropy -= prob * math.log2(prob)
        features[f"{prefix}_entropy"] = entropy
        
        # Normalized entropy (0-1)
        maxEntropy = math.log2(256)
        features[f"{prefix}_entropy_norm"] = entropy / maxEntropy
        
        # Printable character ratio
        printableCount = sum(1 for b in payload if 32 <= b <= 126)
        features[f"{prefix}_printable_ratio"] = printableCount / totalBytes
        
        # Null byte ratio
        nullCount = payload.count(0)
        features[f"{prefix}_null_ratio"] = nullCount / totalBytes
        
        # High byte ratio (>127)
        highCount = sum(1 for b in payload if b > 127)
        features[f"{prefix}_high_byte_ratio"] = highCount / totalBytes
        
        # Unique byte count
        features[f"{prefix}_unique_bytes"] = len(byteCounts)
        features[f"{prefix}_unique_ratio"] = len(byteCounts) / totalBytes
        
        # Mean and std of byte values
        byteArray = np.frombuffer(payload, dtype=np.uint8)
        features[f"{prefix}_mean"] = np.mean(byteArray)
        features[f"{prefix}_std"] = np.std(byteArray)
        
        # First N bytes (for pattern detection)
        nFirst = min(8, len(payload))
        for i in range(nFirst):
            features[f"{prefix}_byte_{i}"] = payload[i]
            
        return features
    
    def getName(self) -> str:
        return "PayloadExtractor"
    
    def getRequiredColumns(self) -> List[str]:
        return [self.payloadCol]


class EntropyExtractor(BaseExtractor):
    """
    Extract entropy-based features from various data columns.
    
    Computes Shannon entropy and related metrics.
    """
    
    def __init__(
        self,
        config: Optional[ExtractionConfig] = None,
        windowSize: int = 256
    ):
        """
        Initialize entropy extractor.
        
        Args:
            config: Extraction configuration
            windowSize: Window size for sliding entropy
        """
        super().__init__(config)
        self.windowSize = windowSize
        
    def extract(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Extract entropy features.
        
        Args:
            data: Input DataFrame
            
        Returns:
            DataFrame with entropy features
        """
        self._log("Extracting entropy features...")
        
        features = pd.DataFrame(index=data.index)
        
        if self.config.inputColumns:
            columns = self.config.inputColumns
        else:
            columns = data.columns.tolist()
            
        for col in columns:
            if col not in data.columns:
                continue
                
            prefix = self._addPrefix(col)
            
            # For string/bytes columns
            if data[col].dtype == object:
                for idx, value in data[col].items():
                    if value is not None:
                        ent = self._computeEntropy(value)
                        features.loc[idx, f"{prefix}_entropy"] = ent
            # For numeric columns - use discretization
            else:
                colData = data[col].dropna()
                if len(colData) > 0:
                    # Bin the values and compute entropy
                    binned = pd.cut(colData, bins=min(256, len(colData.unique())))
                    valueCounts = binned.value_counts(normalize=True)
                    entropy = -np.sum(valueCounts * np.log2(valueCounts + 1e-10))
                    features[f"{prefix}_column_entropy"] = entropy
                    
        self._extractedFeatureNames = features.columns.tolist()
        
        if self.config.keepOriginal:
            return pd.concat([data, features], axis=1)
        return features
    
    def _computeEntropy(self, value: Any) -> float:
        """Compute Shannon entropy of a value."""
        if isinstance(value, str):
            data = value.encode("utf-8")
        elif isinstance(value, bytes):
            data = value
        else:
            return 0.0
            
        if len(data) == 0:
            return 0.0
            
        byteCounts = Counter(data)
        total = len(data)
        
        entropy = 0.0
        for count in byteCounts.values():
            if count > 0:
                prob = count / total
                entropy -= prob * math.log2(prob)
                
        return entropy
    
    def computeSlidingEntropy(self, payload: bytes) -> List[float]:
        """
        Compute sliding window entropy.
        
        Args:
            payload: Byte sequence
            
        Returns:
            List of entropy values for each window
        """
        if len(payload) < self.windowSize:
            return [self._computeEntropy(payload)]
            
        entropies = []
        for i in range(len(payload) - self.windowSize + 1):
            window = payload[i:i + self.windowSize]
            entropies.append(self._computeEntropy(window))
            
        return entropies
    
    def getName(self) -> str:
        return "EntropyExtractor"
    
    def getRequiredColumns(self) -> List[str]:
        return self.config.inputColumns or []


class TLSFingerprintExtractor(BaseExtractor):
    """
    Extract TLS fingerprint features.
    
    Analyzes TLS handshake data for client/server fingerprinting.
    """
    
    # Common TLS cipher suites
    KNOWN_CIPHERS = {
        0x1301: "TLS_AES_128_GCM_SHA256",
        0x1302: "TLS_AES_256_GCM_SHA384",
        0x1303: "TLS_CHACHA20_POLY1305_SHA256",
        0xc02c: "TLS_ECDHE_ECDSA_WITH_AES_256_GCM_SHA384",
        0xc02b: "TLS_ECDHE_ECDSA_WITH_AES_128_GCM_SHA256",
    }
    
    def __init__(
        self,
        config: Optional[ExtractionConfig] = None,
        cipherSuitesCol: Optional[str] = None,
        extensionsCol: Optional[str] = None,
        tlsVersionCol: Optional[str] = None
    ):
        """
        Initialize TLS fingerprint extractor.
        
        Args:
            config: Extraction configuration
            cipherSuitesCol: Column with cipher suites
            extensionsCol: Column with TLS extensions
            tlsVersionCol: Column with TLS version
        """
        super().__init__(config)
        self.cipherSuitesCol = cipherSuitesCol
        self.extensionsCol = extensionsCol
        self.tlsVersionCol = tlsVersionCol
        
    def extract(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Extract TLS fingerprint features.
        
        Args:
            data: Input DataFrame
            
        Returns:
            DataFrame with TLS features
        """
        self._log("Extracting TLS fingerprint features...")
        
        features = pd.DataFrame(index=data.index)
        prefix = self._addPrefix("tls")
        
        # TLS version features
        if self.tlsVersionCol and self.tlsVersionCol in data.columns:
            features[f"{prefix}_version"] = data[self.tlsVersionCol]
            
            # Version encoding
            versionMap = {
                "TLS 1.0": 0x0301,
                "TLS 1.1": 0x0302,
                "TLS 1.2": 0x0303,
                "TLS 1.3": 0x0304
            }
            features[f"{prefix}_version_numeric"] = data[self.tlsVersionCol].map(
                lambda x: versionMap.get(str(x), 0)
            )
            
        # Cipher suite features
        if self.cipherSuitesCol and self.cipherSuitesCol in data.columns:
            for idx, ciphers in data[self.cipherSuitesCol].items():
                if ciphers is not None:
                    cipherList = self._parseCipherSuites(ciphers)
                    features.loc[idx, f"{prefix}_num_ciphers"] = len(cipherList)
                    features.loc[idx, f"{prefix}_cipher_hash"] = hash(tuple(cipherList)) % (2**32)
                    
        # Extension features
        if self.extensionsCol and self.extensionsCol in data.columns:
            for idx, exts in data[self.extensionsCol].items():
                if exts is not None:
                    extList = self._parseExtensions(exts)
                    features.loc[idx, f"{prefix}_num_extensions"] = len(extList)
                    features.loc[idx, f"{prefix}_ext_hash"] = hash(tuple(extList)) % (2**32)
                    
        self._extractedFeatureNames = features.columns.tolist()
        
        if self.config.keepOriginal:
            return pd.concat([data, features], axis=1)
        return features
    
    def _parseCipherSuites(self, ciphers: Any) -> List[int]:
        """Parse cipher suites from various formats."""
        if isinstance(ciphers, (list, tuple)):
            return list(ciphers)
        elif isinstance(ciphers, str):
            # Parse comma-separated or hex values
            parts = ciphers.replace(" ", "").split(",")
            result = []
            for part in parts:
                try:
                    result.append(int(part, 16) if "0x" in part.lower() else int(part))
                except ValueError:
                    pass
            return result
        return []
    
    def _parseExtensions(self, extensions: Any) -> List[int]:
        """Parse TLS extensions from various formats."""
        if isinstance(extensions, (list, tuple)):
            return list(extensions)
        elif isinstance(extensions, str):
            parts = extensions.replace(" ", "").split(",")
            result = []
            for part in parts:
                try:
                    result.append(int(part))
                except ValueError:
                    pass
            return result
        return []
    
    def computeJA3(
        self,
        tlsVersion: int,
        cipherSuites: List[int],
        extensions: List[int],
        ellipticCurves: List[int] = None,
        ecPointFormats: List[int] = None
    ) -> str:
        """
        Compute JA3 fingerprint hash.
        
        Args:
            tlsVersion: TLS version
            cipherSuites: List of cipher suites
            extensions: List of extensions
            ellipticCurves: List of elliptic curves
            ecPointFormats: List of EC point formats
            
        Returns:
            JA3 hash string
        """
        import hashlib
        
        ellipticCurves = ellipticCurves or []
        ecPointFormats = ecPointFormats or []
        
        # Build JA3 string
        ja3String = ",".join([
            str(tlsVersion),
            "-".join(str(c) for c in cipherSuites),
            "-".join(str(e) for e in extensions),
            "-".join(str(c) for c in ellipticCurves),
            "-".join(str(f) for f in ecPointFormats)
        ])
        
        # Compute MD5 hash
        return hashlib.md5(ja3String.encode()).hexdigest()
    
    def getName(self) -> str:
        return "TLSFingerprintExtractor"
    
    def getRequiredColumns(self) -> List[str]:
        cols = []
        if self.cipherSuitesCol:
            cols.append(self.cipherSuitesCol)
        if self.extensionsCol:
            cols.append(self.extensionsCol)
        if self.tlsVersionCol:
            cols.append(self.tlsVersionCol)
        return cols


class DNSExtractor(BaseExtractor):
    """
    Extract DNS-related features from network data.
    
    Analyzes DNS queries and responses for anomaly detection.
    """
    
    def __init__(
        self,
        config: Optional[ExtractionConfig] = None,
        domainCol: Optional[str] = None,
        queryTypeCol: Optional[str] = None,
        responseSizeCol: Optional[str] = None
    ):
        """
        Initialize DNS extractor.
        
        Args:
            config: Extraction configuration
            domainCol: Column with domain names
            queryTypeCol: Column with query types
            responseSizeCol: Column with response sizes
        """
        super().__init__(config)
        self.domainCol = domainCol
        self.queryTypeCol = queryTypeCol
        self.responseSizeCol = responseSizeCol
        
    def extract(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Extract DNS features.
        
        Args:
            data: Input DataFrame
            
        Returns:
            DataFrame with DNS features
        """
        self._log("Extracting DNS features...")
        
        features = pd.DataFrame(index=data.index)
        prefix = self._addPrefix("dns")
        
        if self.domainCol and self.domainCol in data.columns:
            for idx, domain in data[self.domainCol].items():
                if domain and isinstance(domain, str):
                    domainFeatures = self._extractDomainFeatures(domain, prefix)
                    for key, value in domainFeatures.items():
                        features.loc[idx, key] = value
                        
        if self.queryTypeCol and self.queryTypeCol in data.columns:
            features[f"{prefix}_query_type"] = data[self.queryTypeCol]
            
        if self.responseSizeCol and self.responseSizeCol in data.columns:
            features[f"{prefix}_response_size"] = data[self.responseSizeCol]
            
        self._extractedFeatureNames = features.columns.tolist()
        
        if self.config.keepOriginal:
            return pd.concat([data, features], axis=1)
        return features
    
    def _extractDomainFeatures(self, domain: str, prefix: str) -> Dict[str, float]:
        """Extract features from domain name."""
        features = {}
        
        # Length features
        features[f"{prefix}_domain_length"] = len(domain)
        
        # Subdomain analysis
        parts = domain.split(".")
        features[f"{prefix}_num_subdomains"] = len(parts) - 1
        features[f"{prefix}_max_subdomain_len"] = max(len(p) for p in parts) if parts else 0
        
        # Character distribution
        features[f"{prefix}_digit_ratio"] = sum(c.isdigit() for c in domain) / len(domain)
        features[f"{prefix}_alpha_ratio"] = sum(c.isalpha() for c in domain) / len(domain)
        features[f"{prefix}_hyphen_count"] = domain.count("-")
        features[f"{prefix}_underscore_count"] = domain.count("_")
        
        # Entropy
        if len(domain) > 0:
            charCounts = Counter(domain)
            entropy = 0
            for count in charCounts.values():
                prob = count / len(domain)
                entropy -= prob * math.log2(prob)
            features[f"{prefix}_entropy"] = entropy
        else:
            features[f"{prefix}_entropy"] = 0
            
        # Consonant to vowel ratio
        vowels = set("aeiouAEIOU")
        vowelCount = sum(1 for c in domain if c in vowels)
        consonantCount = sum(1 for c in domain if c.isalpha() and c not in vowels)
        
        if vowelCount > 0:
            features[f"{prefix}_consonant_vowel_ratio"] = consonantCount / vowelCount
        else:
            features[f"{prefix}_consonant_vowel_ratio"] = consonantCount
            
        return features
    
    def getName(self) -> str:
        return "DNSExtractor"
    
    def getRequiredColumns(self) -> List[str]:
        cols = []
        if self.domainCol:
            cols.append(self.domainCol)
        if self.queryTypeCol:
            cols.append(self.queryTypeCol)
        if self.responseSizeCol:
            cols.append(self.responseSizeCol)
        return cols
