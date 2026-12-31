"""
Feature Engineering Service
Coordinates feature extraction, engineering, and selection
"""

import pandas as pd
from typing import Optional, Dict, Any, List, Tuple
import logging
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from encryptedTrafficIDS.features.featureExtraction.statisticalFeatureExtractor import StatisticalFeatureExtractor
from encryptedTrafficIDS.features.featureExtraction.tlsEntropyAnalyzer import TlsEntropyAnalyzer
from encryptedTrafficIDS.features.featureExtraction.temporalInvariantExtractor import TemporalInvariantExtractor
from encryptedTrafficIDS.features.featureSelection.mutualInformationSelector import MutualInformationSelector
from encryptedTrafficIDS.features.featureSelection.randomForestSelector import RandomForestSelector
from encryptedTrafficIDS.features.featureSelection.ensembleFeatureSelector import EnsembleFeatureSelector

try:
    from encryptedTrafficIDS.utils.configLoader import getConfigLoader
    from encryptedTrafficIDS.utils.fileUtils import FileUtils
except ImportError:
    getConfigLoader = None
    FileUtils = None

logger = logging.getLogger(__name__)


class FeatureEngineeringService:
    """
    Enterprise-level feature engineering service
    Orchestrates feature extraction and selection pipeline
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize feature engineering service
        
        Args:
            config: Optional configuration dictionary
        """
        if config is None:
            configLoader = getConfigLoader()
            try:
                self.config = configLoader.loadConfig('featureConfig', 'featureConfigs')
            except:
                self.config = self._getDefaultConfig()
        else:
            self.config = config
        
        # Initialize extractors
        self.statisticalExtractor = StatisticalFeatureExtractor()
        self.tlsAnalyzer = TlsEntropyAnalyzer()
        self.temporalExtractor = TemporalInvariantExtractor()
        
        # Selectors (fitted later)
        self.featureSelectors = []
        self.ensembleSelector = None
        
        self.selectedFeatures = []
        
        logger.info("FeatureEngineeringService initialized")
    
    def _getDefaultConfig(self) -> Dict[str, Any]:
        """Get default configuration"""
        return {
            'extraction': {
                'statistical': True,
                'tlsEntropy': True,
                'temporal': True
            },
            'selection': {
                'enabled': True,
                'methods': ['mutual_info', 'random_forest'],
                'votingThreshold': 0.5,
                'maxFeatures': 100
            }
        }
    
    def extractFeatures(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Extract all configured features
        
        Args:
            data: Input DataFrame
            
        Returns:
            DataFrame with all extracted features
        """
        logger.info("Starting feature extraction...")
        
        features = data.copy()
        
        # Extract statistical features
        if self.config['extraction'].get('statistical', True):
            logger.info("Extracting statistical features...")
            statFeatures = self.statisticalExtractor.extract(data)
            features = pd.concat([features, statFeatures], axis=1)
        
        # Extract TLS entropy features
        if self.config['extraction'].get('tlsEntropy', True):
            logger.info("Extracting TLS entropy features...")
            tlsFeatures = self.tlsAnalyzer.extract(data)
            features = pd.concat([features, tlsFeatures], axis=1)
        
        # Extract temporal invariant features
        if self.config['extraction'].get('temporal', True):
            logger.info("Extracting temporal invariant features...")
            temporalFeatures = self.temporalExtractor.extract(data)
            features = pd.concat([features, temporalFeatures], axis=1)
        
        logger.info(f"Feature extraction complete. Total features: {features.shape[1]}")
        
        return features
    
    def selectFeatures(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        methods: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Select important features using ensemble method
        
        Args:
            X: Feature DataFrame
            y: Target Series
            methods: List of selection methods to use
            
        Returns:
            DataFrame with selected features
        """
        if not self.config['selection'].get('enabled', True):
            logger.info("Feature selection disabled, returning all features")
            return X
        
        logger.info("Starting feature selection...")
        
        if methods is None:
            methods = self.config['selection'].get('methods', ['mutual_info', 'random_forest'])
        
        self.featureSelectors = []
        
        # Apply each selection method
        maxFeatures = self.config['selection'].get('maxFeatures', 100)
        
        if 'mutual_info' in methods:
            logger.info("Applying mutual information selection...")
            miSelector = MutualInformationSelector(kBest=maxFeatures)
            miSelector.fit(X, y)
            self.featureSelectors.append(miSelector)
        
        if 'random_forest' in methods:
            logger.info("Applying random forest selection...")
            rfSelector = RandomForestSelector(kBest=maxFeatures)
            rfSelector.fit(X, y)
            self.featureSelectors.append(rfSelector)
        
        # Ensemble selection
        if len(self.featureSelectors) > 1:
            logger.info("Performing ensemble feature selection...")
            self.ensembleSelector = EnsembleFeatureSelector(
                selectors=self.featureSelectors,
                votingThreshold=self.config['selection'].get('votingThreshold', 0.5),
                maxFeatures=maxFeatures
            )
            self.selectedFeatures = self.ensembleSelector.select()
            XSelected = self.ensembleSelector.transform(X)
        else:
            # Only one selector
            self.selectedFeatures = self.featureSelectors[0].getSelectedFeatures()
            XSelected = self.featureSelectors[0].transform(X)
        
        logger.info(f"Feature selection complete. Selected {XSelected.shape[1]} features")
        
        return XSelected
    
    def extractAndSelect(
        self,
        data: pd.DataFrame,
        y: Optional[pd.Series] = None,
        labelColumn: Optional[str] = None
    ) -> Tuple[pd.DataFrame, Optional[pd.Series]]:
        """
        Extract features and select important ones
        
        Args:
            data: Input DataFrame
            y: Optional target Series
            labelColumn: Optional label column name in data
            
        Returns:
            Tuple of (selected_features, labels)
        """
        # Extract label if needed
        if y is None and labelColumn and labelColumn in data.columns:
            y = data[labelColumn]
            data = data.drop(columns=[labelColumn])
        
        # Extract features
        features = self.extractFeatures(data)
        
        # Select features if target provided
        if y is not None:
            features = self.selectFeatures(features, y)
        
        return features, y
    
    def getSelectedFeatureNames(self) -> List[str]:
        """Get list of selected feature names"""
        return self.selectedFeatures.copy()
    
    def getFeatureImportance(self) -> Dict[str, float]:
        """
        Get feature importance scores
        
        Returns:
            Dictionary of feature: importance_score
        """
        if not self.featureSelectors:
            return {}
        
        # Combine importance scores from all selectors
        allScores = {}
        
        for selector in self.featureSelectors:
            if hasattr(selector, 'getFeatureScores'):
                scores = selector.getFeatureScores()
            elif hasattr(selector, 'getFeatureImportances'):
                scores = selector.getFeatureImportances()
            else:
                continue
            
            for feature, score in scores.items():
                if feature not in allScores:
                    allScores[feature] = []
                allScores[feature].append(score)
        
        # Average scores
        avgScores = {
            feature: sum(scores) / len(scores)
            for feature, scores in allScores.items()
        }
        
        return avgScores
    
    def saveFeatureInfo(self, filepath: str):
        """
        Save feature selection information
        
        Args:
            filepath: Output file path
        """
        featureInfo = {
            'selectedFeatures': self.selectedFeatures,
            'numFeatures': len(self.selectedFeatures),
            'featureImportance': self.getFeatureImportance(),
            'config': self.config
        }
        
        FileUtils.saveJson(featureInfo, filepath)
        logger.info(f"Feature info saved to: {filepath}")
