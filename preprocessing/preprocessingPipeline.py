"""
Preprocessing Pipeline
Orchestrates the complete preprocessing workflow
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Dict, Any, Tuple
import logging
import pickle

from encryptedTrafficIDS.preprocessing.missingValueHandlers.meanImputer import MeanImputer
from encryptedTrafficIDS.preprocessing.scalers.standardScaler import StandardScaler
from encryptedTrafficIDS.preprocessing.encoders.labelEncoder import LabelEncoder
from encryptedTrafficIDS.preprocessing.balancers.smoteBalancer import SmoteBalancer
from encryptedTrafficIDS.utils.configLoader import getConfigLoader
from encryptedTrafficIDS.utils.pathUtils import getPathUtils
from encryptedTrafficIDS.utils.fileUtils import FileUtils

logger = logging.getLogger(__name__)


class PreprocessingPipeline:
    """
    Enterprise-level preprocessing pipeline
    Coordinates all preprocessing steps in proper sequence
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize preprocessing pipeline
        
        Args:
            config: Optional configuration dictionary
        """
        if config is None:
        if config is None:
            configLoader = getConfigLoader()
            try:
                self.config = configLoader.loadConfig('preprocessingConfig', 'dataConfigs')
            except:
                self.config = self._getDefaultConfig()
        else:
            self.config = config
        
        self.pathUtils = getPathUtils()
        
        # Initialize components
        self.imputer: Optional[MeanImputer] = None
        self.scaler: Optional[StandardScaler] = None
        self.encoder: Optional[LabelEncoder] = None
        self.balancer: Optional[SmoteBalancer] = None
        
        self.isFitted = False
        self.featureColumns = []
        self.labelColumn = None
        
        logger.info("PreprocessingPipeline initialized")
    
    def _getDefaultConfig(self) -> Dict[str, Any]:
        """Get default configuration"""
        return {
            'missingValues': {
                'enabled': True,
                'strategy': 'mean'
            },
            'encoding': {
                'strategy': 'label'
            },
            'scaling': {
                'enabled': True,
                'method': 'standard',
                'standardScaler': {
                    'withMean': True,
                    'withStd': True
                }
            },
            'balancing': {
                'enabled': True,
                'method': 'smote',
                'smote': {
                    'samplingStrategy': 'auto',
                    'kNeighbors': 5,
                    'randomState': 42
                }
            }
        }
    
    def fit(
        self,
        X: pd.DataFrame,
        y: Optional[pd.Series] = None,
        labelColumn: Optional[str] = None
    ) -> 'PreprocessingPipeline':
        """
        Fit preprocessing pipeline on training data
        
        Args:
            X: Feature DataFrame
            y: Optional target Series
            labelColumn: Optional label column name (if y is None)
            
        Returns:
            Self for method chaining
        """
        logger.info("Fitting preprocessing pipeline...")
        
        self.featureColumns = list(X.columns)
        self.labelColumn = labelColumn if labelColumn else (y.name if y is not None else None)
        
        # Step 1: Handle missing values
        if self.config['missingValues']['enabled']:
            logger.info("Step 1: Fitting missing value imputer...")
            self.imputer = MeanImputer()
            self.imputer.fit(X)
        
        # Step 2: Encode categorical variables (before scaling)
        categoricalCols = X.select_dtypes(include=['object', 'category']).columns.tolist()
        if categoricalCols and self.config['encoding']['strategy'] == 'label':
            logger.info("Step 2: Fitting label encoder...")
            self.encoder = LabelEncoder(handleUnknown='unknown')
            self.encoder.fit(X)
        
        # Step 3: Fit scaler
        if self.config['scaling']['enabled']:
            logger.info("Step 3: Fitting scaler...")
            method = self.config['scaling']['method']
            
            if method == 'standard':
                self.scaler = StandardScaler(
                    withMean=self.config['scaling']['standardScaler']['withMean'],
                    withStd=self.config['scaling']['standardScaler']['withStd']
                )
            # Can add MinMaxScaler, RobustScaler here
            
            # Apply imputation and encoding before fitting scaler
            XTemp = X.copy()
            if self.imputer:
                XTemp = self.imputer.transform(XTemp)
            if self.encoder:
                XTemp = self.encoder.transform(XTemp)
            
            self.scaler.fit(XTemp)
        
        # Step 4: Initialize balancer (if needed)
        if self.config['balancing']['enabled'] and y is not None:
            logger.info("Step 4: Initializing class balancer...")
            method = self.config['balancing']['method']
            
            if method == 'smote':
                self.balancer = SmoteBalancer(
                    samplingStrategy=self.config['balancing']['smote']['samplingStrategy'],
                    kNeighbors=self.config['balancing']['smote']['kNeighbors'],
                    randomState=self.config['balancing']['smote']['randomState']
                )
                self.balancer.fit(X, y)
        
        self.isFitted = True
        logger.info("Preprocessing pipeline fitted successfully")
        
        return self
    
    def transform(
        self,
        X: pd.DataFrame,
        y: Optional[pd.Series] = None,
        applyBalancing: bool = False
    ) -> Union[pd.DataFrame, Tuple[pd.DataFrame, pd.Series]]:
        """
        Transform data using fitted pipeline
        
        Args:
            X: Feature DataFrame
            y: Optional target Series
            applyBalancing: Whether to apply class balancing (only for training data)
            
        Returns:
            Transformed X, or (X, y) if y provided and balancing applied
        """
        if not self.isFitted:
            raise ValueError("Pipeline not fitted yet. Call fit() first.")
        
        logger.info("Transforming data with preprocessing pipeline...")
        
        XTransformed = X.copy()
        
        # Step 1: Handle missing values
        if self.imputer:
            logger.info("Step 1: Imputing missing values...")
            XTransformed = self.imputer.transform(XTransformed)
        
        # Step 2: Encode categorical variables
        if self.encoder:
            logger.info("Step 2: Encoding categorical variables...")
            XTransformed = self.encoder.transform(XTransformed)
        
        # Step 3: Scale features
        if self.scaler:
            logger.info("Step 3: Scaling features...")
            XTransformed = self.scaler.transform(XTransformed)
        
        # Step 4: Balance classes (only if requested and y provided)
        if applyBalancing and self.balancer and y is not None:
            logger.info("Step 4: Balancing classes...")
            XTransformed, yTransformed = self.balancer.transform(XTransformed, y)
            logger.info("Preprocessing transformation complete")
            return XTransformed, yTransformed
        
        logger.info("Preprocessing transformation complete")
        
        if y is not None:
            return XTransformed, y
        return XTransformed
    
    def fitTransform(
        self,
        X: pd.DataFrame,
        y: Optional[pd.Series] = None,
        applyBalancing: bool = False
    ) -> Union[pd.DataFrame, Tuple[pd.DataFrame, pd.Series]]:
        """
        Fit and transform in one step
        
        Args:
            X: Feature DataFrame
            y: Optional target Series
            applyBalancing: Whether to apply class balancing
            
        Returns:
            Transformed X, or (X, y) if y provided
        """
        self.fit(X, y)
        return self.transform(X, y, applyBalancing=applyBalancing)
    
    def savePipeline(self, filepath: Optional[str] = None):
        """
        Save fitted pipeline to disk
        
        Args:
            filepath: Optional custom save path
        """
        if not self.isFitted:
            raise ValueError("Pipeline not fitted yet. Call fit() first.")
        
        if filepath is None:
            filepath = self.pathUtils.processedDataDir / "preprocessing_pipeline.pkl"
        else:
            filepath = Path(filepath)
        
        FileUtils.ensureDir(filepath.parent)
        
        pipelineData = {
            'config': self.config,
            'imputer': self.imputer,
            'scaler': self.scaler,
            'encoder': self.encoder,
            'balancer': self.balancer,
            'featureColumns': self.featureColumns,
            'labelColumn': self.labelColumn,
            'isFitted': self.isFitted
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(pipelineData, f)
        
        logger.info(f"Preprocessing pipeline saved to: {filepath}")
    
    @staticmethod
    def loadPipeline(filepath: str) -> 'PreprocessingPipeline':
        """
        Load fitted pipeline from disk
        
        Args:
            filepath: Path to saved pipeline
            
        Returns:
            Loaded PreprocessingPipeline instance
        """
        if not Path(filepath).exists():
            raise FileNotFoundError(f"Pipeline file not found: {filepath}")
        
        with open(filepath, 'rb') as f:
            pipelineData = pickle.load(f)
        
        # Create new pipeline instance
        pipeline = PreprocessingPipeline(config=pipelineData['config'])
        
        # Restore fitted components
        pipeline.imputer = pipelineData['imputer']
        pipeline.scaler = pipelineData['scaler']
        pipeline.encoder = pipelineData['encoder']
        pipeline.balancer = pipelineData['balancer']
        pipeline.featureColumns = pipelineData['featureColumns']
        pipeline.labelColumn = pipelineData['labelColumn']
        pipeline.isFitted = pipelineData['isFitted']
        
        logger.info(f"Preprocessing pipeline loaded from: {filepath}")
        
        return pipeline
    
    def getPipelineInfo(self) -> Dict[str, Any]:
        """
        Get information about fitted pipeline
        
        Returns:
            Dictionary with pipeline information
        """
        if not self.isFitted:
            raise ValueError("Pipeline not fitted yet. Call fit() first.")
        
        info = {
            'isFitted': self.isFitted,
            'numFeatures': len(self.featureColumns),
            'featureColumns': self.featureColumns,
            'labelColumn': self.labelColumn,
            'components': {
                'imputer': self.imputer is not None,
                'scaler': self.scaler is not None,
                'encoder': self.encoder is not None,
                'balancer': self.balancer is not None
            }
        }
        
        return info


Union = Any  # Fix for type hint
