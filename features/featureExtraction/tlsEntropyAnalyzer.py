"""
TLS Entropy Analyzer
Extracts entropy-based features from TLS/SSL encrypted traffic
"""

import pandas as pd
import numpy as np
from typing import List, Optional
import logging

logger = logging.getLogger(__name__)


class TlsEntropyAnalyzer:
    """
    Analyzes TLS/SSL traffic and extracts entropy-based features
    Novel features for encrypted traffic classification
    """
    
    def __init__(self):
        """Initialize TLS Entropy Analyzer"""
        self.featureNames = []
        logger.debug("TlsEntropyAnalyzer initialized")
    
    def extract(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Extract TLS entropy features
        
        Args:
            data: Input DataFrame with network flow features
            
        Returns:
            DataFrame with TLS entropy features
        """
        logger.info("Extracting TLS entropy features...")
        
        features = pd.DataFrame(index=data.index)
        self.featureNames = []
        
        # Cipher suite entropy (based on payload characteristics)
        features['tlsCipherSuiteEntropy'] = self._calculateCipherSuiteEntropy(data)
        self.featureNames.append('tlsCipherSuiteEntropy')
        
        # Certificate entropy (based on handshake patterns)
        features['tlsCertificateEntropy'] = self._calculateCertificateEntropy(data)
        self.featureNames.append('tlsCertificateEntropy')
        
        # Extension entropy
        features['tlsExtensionEntropy'] = self._calculateExtensionEntropy(data)
        self.featureNames.append('tlsExtensionEntropy')
        
        # Handshake duration (timing feature)
        features['tlsHandshakeDuration'] = self._calculateHandshakeDuration(data)
        self.featureNames.append('tlsHandshakeDuration')
        
        # Cipher strength indicator
        features['tlsCipherStrength'] = self._estimateCipherStrength(data)
        self.featureNames.append('tlsCipherStrength')
        
        # Perfect Forward Secrecy indicator
        features['tlsPfsIndicator'] = self._calculatePfsIndicator(data)
        self.featureNames.append('tlsPfsIndicator')
        
        logger.info(f"Extracted {len(features.columns)} TLS entropy features")
        
        return features
    
    def _calculateCipherSuiteEntropy(self, data: pd.DataFrame) -> pd.Series:
        """
        Calculate entropy of cipher suite selection patterns
        Uses Shannon entropy on packet size distribution as proxy
        """
        # Use forward packet lengths as proxy for cipher patterns
        if 'fwdPktLenMean' in data.columns and 'fwdPktLenStd' in data.columns:
            entropy = self._shannonEntropy(data['fwdPktLenMean'], data['fwdPktLenStd'])
        else:
            # Fallback: use any available packet length column
            pktLenCols = [col for col in data.columns if 'pkt' in col.lower() and 'len' in col.lower()]
            if pktLenCols:
                entropy = self._shannonEntropy(data[pktLenCols[0]])
            else:
                entropy = pd.Series(0.5, index=data.index)  # Default value
        
        return entropy
    
    def _calculateCertificateEntropy(self, data: pd.DataFrame) -> pd.Series:
        """
        Calculate entropy of certificate exchange patterns
        Based on backward packet patterns during handshake
        """
        if 'bwdPktLenMean' in data.columns:
            # Certificate usually transmitted in backward direction
            certEntropy = self._shannonEntropy(data['bwdPktLenMean'])
        else:
            certEntropy = pd.Series(0.5, index=data.index)
        
        return certEntropy
    
    def _calculateExtensionEntropy(self, data: pd.DataFrame) -> pd.Series:
        """
        Calculate entropy of TLS extensions
        Based on packet count and size variations
        """
        if 'fwdPktCount' in data.columns and 'bwdPktCount' in data.columns:
            # Use packet count ratio as proxy for extension complexity
            totalPkts = data['fwdPktCount'] + data['bwdPktCount']
            ratio = data['fwdPktCount'] / (totalPkts + 1e-6)
            extEntropy = -ratio * np.log2(ratio + 1e-6) - (1 - ratio) * np.log2(1 - ratio + 1e-6)
        else:
            extEntropy = pd.Series(0.5, index=data.index)
        
        return extEntropy
    
    def _calculateHandshakeDuration(self, data: pd.DataFrame) -> pd.Series:
        """
        Calculate TLS handshake duration
        Based on flow duration and packet timing
        """
        if 'flowDuration' in data.columns:
            # Normalize duration
            duration = data['flowDuration'] / (data['flowDuration'].max() + 1e-6)
        elif 'duration' in data.columns:
            duration = data['duration'] / (data['duration'].max() + 1e-6)
        else:
            duration = pd.Series(0.1, index=data.index)
        
        return duration
    
    def _estimateCipherStrength(self, data: pd.DataFrame) -> pd.Series:
        """
        Estimate cipher strength based on packet characteristics
        Higher values indicate stronger encryption
        """
        if 'fwdPktLenMean' in data.columns:
            # Larger packets often indicate stronger encryption overhead
            strength = (data['fwdPktLenMean'] - data['fwdPktLenMean'].min()) / \
                      (data['fwdPktLenMean'].max() - data['fwdPktLenMean'].min() + 1e-6)
        else:
            strength = pd.Series(0.75, index=data.index)  # Assume strong encryption
        
        return strength
    
    def _calculatePfsIndicator(self, data: pd.DataFrame) -> pd.Series:
        """
        Calculate Perfect Forward Secrecy indicator
        Based on handshake characteristics
        """
        if 'flowIatMean' in data.columns:
            # PFS requires more computation, reflected in timing
            pfsIndicator = (data['flowIatMean'] > data['flowIatMean'].median()).astype(float)
        else:
            pfsIndicator = pd.Series(0.5, index=data.index)
        
        return pfsIndicator
    
    @staticmethod
    def _shannonEntropy(series: pd.Series, weights: Optional[pd.Series] = None) -> pd.Series:
        """
        Calculate Shannon entropy for a series
        
        Args:
            series: Input series
            weights: Optional weights for entropy calculation
            
        Returns:
            Entropy values
        """
        # Normalize values to probability distribution
        probDist = (series - series.min()) / (series.max() - series.min() + 1e-6)
        probDist = probDist.clip(1e-6, 1 - 1e-6)  # Avoid log(0)
        
        # Calculate Shannon entropy: -sum(p * log2(p))
        entropy = -probDist * np.log2(probDist) - (1 - probDist) * np.log2(1 - probDist)
        
        return entropy
    
    def getFeatureNames(self) -> List[str]:
        """Get names of extracted features"""
        return self.featureNames.copy()
