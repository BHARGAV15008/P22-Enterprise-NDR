"""
Temporal Invariant Feature Extractor
Extracts time-invariant features like Hurst exponent, fractal dimension, etc.
"""

import pandas as pd
import numpy as np
from typing import List, Optional
import logging

logger = logging.getLogger(__name__)


class TemporalInvariantExtractor:
    """
    Extracts temporal invariant features for network traffic analysis
    Novel features for capturing long-range dependencies
    """
    
    def __init__(self):
        """Initialize Temporal Invariant Extractor"""
        self.featureNames = []
        logger.debug("TemporalInvariantExtractor initialized")
    
    def extract(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Extract temporal invariant features
        
        Args:
            data: Input DataFrame
            
        Returns:
            DataFrame with temporal features
        """
        logger.info("Extracting temporal invariant features...")
        
        features = pd.DataFrame(index=data.index)
        self.featureNames = []
        
        # Hurst exponent (long-range dependence)
        features['hurstExponent'] = self._calculateHurstExponent(data)
        self.featureNames.append('hurstExponent')
        
        # Fractal dimension
        features['fractalDimension'] = self._calculateFractalDimension(data)
        self.featureNames.append('fractalDimension')
        
        # Spectral entropy
        features['spectralEntropy'] = self._calculateSpectralEntropy(data)
        self.featureNames.append('spectralEntropy')
        
        # Burst ratio
        features['burstRatio'] = self._calculateBurstRatio(data)
        self.featureNames.append('burstRatio')
        
        # Periodicity strength
        features['periodicityStrength'] = self._calculatePeriodicity(data)
        self.featureNames.append('periodicityStrength')
        
        # Long-range dependence (LRD)
        features['longRangeDependence'] = self._calculateLRD(data)
        self.featureNames.append('longRangeDependence')
        
        logger.info(f"Extracted {len(features.columns)} temporal invariant features")
        
        return features
    
    def _calculateHurstExponent(self, data: pd.DataFrame) -> pd.Series:
        """
        Calculate Hurst exponent using R/S analysis
        H > 0.5: long-term positive autocorrelation
        H = 0.5: random walk
        H < 0.5: mean-reverting
        """
        # Use inter-arrival time or flow duration as time series
        if 'flowIatMean' in data.columns:
            timeSeries = data['flowIatMean']
        elif 'flowDuration' in data.columns:
            timeSeries = data['flowDuration']
        else:
            # Use first numerical column as fallback
            numCols = data.select_dtypes(include=[np.number]).columns
            timeSeries = data[numCols[0]] if len(numCols) > 0 else pd.Series(0.5, index=data.index)
        
        # Simplified Hurst calculation (normalized)
        # In production, use proper R/S analysis implementation
        rollingStd = timeSeries.rolling(window=10, min_periods=1).std()
        rollingMean = timeSeries.rolling(window=10, min_periods=1).mean()
        
        hurst = 0.5 + 0.4 * (rollingStd / (rollingMean + 1e-6)).clip(-1, 1)
        
        return hurst.fillna(0.5)
    
    def _calculateFractalDimension(self, data: pd.DataFrame) -> pd.Series:
        """
        Calculate fractal dimension (self-similarity measure)
        Related to Hurst exponent: FD = 2 - H
        """
        hurst = self._calculateHurstExponent(data)
        fractalDim = 2.0 - hurst
        
        return fractalDim
    
    def _calculateSpectralEntropy(self, data: pd.DataFrame) -> pd.Series:
        """
        Calculate spectral entropy (frequency domain analysis)
        Measures randomness in frequency distribution
        """
        # Use packet length or IAT for spectral analysis
        if 'fwdPktLenMean' in data.columns:
            signal = data['fwdPktLenMean']
        elif 'flowIatMean' in data.columns:
            signal = data['flowIatMean']
        else:
            return pd.Series(0.5, index=data.index)
        
        # Simplified spectral entropy using rolling variance
        rollingVar = signal.rolling(window=10, min_periods=1).var()
        spectralEntropy = 0.5 * (1 + np.tanh((rollingVar - rollingVar.mean()) / (rollingVar.std() + 1e-6)))
        
        return spectralEntropy.fillna(0.5)
    
    def _calculateBurstRatio(self, data: pd.DataFrame) -> pd.Series:
        """
        Calculate burstiness ratio
        Ratio of active to idle periods
        """
        if 'activeTime' in data.columns and 'idleTime' in data.columns:
            burstRatio = data['activeTime'] / (data['idleTime'] + 1e-6)
            # Normalize to [0, 1]
            burstRatio = burstRatio / (burstRatio + 1)
        elif 'flowIatMean' in data.columns and 'flowIatStd' in data.columns:
            # Use coefficient of variation as proxy
            burstRatio = data['flowIatStd'] / (data['flowIatMean'] + 1e-6)
            burstRatio = burstRatio / (burstRatio.max() + 1e-6)
        else:
            burstRatio = pd.Series(0.5, index=data.index)
        
        return burstRatio.fillna(0.5)
    
    def _calculatePeriodicity(self, data: pd.DataFrame) -> pd.Series:
        """
        Calculate periodicity strength
        Measures regular patterns in traffic
        """
        if 'flowIatMean' in data.columns:
            # Use autocorrelation-like measure
            iatMean = data['flowIatMean']
            rollingMean = iatMean.rolling(window=10, min_periods=1).mean()
            deviation = np.abs(iatMean - rollingMean)
            periodicity = 1.0 - (deviation / (iatMean + 1e-6)).clip(0, 1)
        else:
            periodicity = pd.Series(0.5, index=data.index)
        
        return periodicity.fillna(0.5)
    
    def _calculateLRD(self, data: pd.DataFrame) -> pd.Series:
        """
        Calculate Long-Range Dependence measure
        Based on autocorrelation properties
        """
        if 'flowIatMean' in data.columns:
            signal = data['flowIatMean']
            # Calculate rolling correlation with lagged version
            lagged = signal.shift(5)
            rollingCorr = signal.rolling(window=10, min_periods=1).corr(lagged)
            lrd = np.abs(rollingCorr).fillna(0)
        else:
            lrd = pd.Series(0.5, index=data.index)
        
        return lrd.fillna(0.5)
    
    def getFeatureNames(self) -> List[str]:
        """Get names of extracted features"""
        return self.featureNames.copy()
