"""
Data Loader Service
High-level service for managing data loading operations
"""

import pandas as pd
from pathlib import Path
from typing import Optional, Tuple, Dict, Any, List
import logging

from encryptedTrafficIDS.dataLoaders.autoDetectLoader.autoDetectFactory import AutoDetectFactory
from encryptedTrafficIDS.utils.pathUtils import getPathUtils
from encryptedTrafficIDS.utils.configLoader import getConfigLoader

logger = logging.getLogger(__name__)


class DataLoaderService:
    """
    Enterprise-level data loader service
    Coordinates data loading across different formats and sources
    """
    
    def __init__(self, configPath: Optional[str] = None):
        """
        Initialize data loader service
        
        Args:
            configPath: Optional path to loader configuration
        """
        self.pathUtils = getPathUtils()
        self.configLoader = getConfigLoader()
        
        # Load configuration if provided
        if configPath:
            self.config = self.configLoader.loadConfig('loaderConfig', 'dataConfigs')
        else:
            self.config = self._getDefaultConfig()
        
        logger.info("DataLoaderService initialized")
    
    def _getDefaultConfig(self) -> Dict[str, Any]:
        """
        Get default configuration
        
        Returns:
            Default config dictionary
        """
        return {
            'defaultEncoding': 'utf-8',
            'chunkSize': None,
            'lowMemory': True,
            'autoCleanColumns': True,
            'autoInferTypes': True,
            'autoValidate': True
        }
    
    def loadData(
        self,
        filePath: str,
        dataType: Optional[str] = None,
        **kwargs
    ) -> pd.DataFrame:
        """
        Load data from file with auto-detection
        
        Args:
            filePath: Path to data file (can be relative)
            dataType: Optional data type ('csv', 'arff', etc.)
            **kwargs: Additional loader parameters
            
        Returns:
            Loaded DataFrame
        """
        # Resolve path
        resolvedPath = self._resolvePath(filePath)
        
        logger.info(f"Loading data from: {resolvedPath}")
        
        # Merge configs
        loaderKwargs = {**self.config, **kwargs}
        
        # Load data
        data = AutoDetectFactory.loadData(
            str(resolvedPath),
            autoValidate=loaderKwargs.pop('autoValidate', True),
            **loaderKwargs
        )
        
        logger.info(f"Loaded data with shape: {data.shape}")
        
        return data
    
    def loadMultipleFiles(
        self,
        filePaths: List[str],
        concat: bool = True,
        **kwargs
    ) -> Union[pd.DataFrame, List[pd.DataFrame]]:
        """
        Load multiple files
        
        Args:
            filePaths: List of file paths
            concat: Whether to concatenate all dataframes
            **kwargs: Additional loader parameters
            
        Returns:
            Single DataFrame if concat=True, otherwise list of DataFrames
        """
        logger.info(f"Loading {len(filePaths)} files")
        
        dataframes = []
        
        for filePath in filePaths:
            try:
                df = self.loadData(filePath, **kwargs)
                dataframes.append(df)
                logger.debug(f"Loaded: {filePath} with shape {df.shape}")
            except Exception as e:
                logger.error(f"Error loading {filePath}: {str(e)}")
                raise
        
        if concat:
            logger.info("Concatenating all dataframes")
            combined = pd.concat(dataframes, ignore_index=True)
            logger.info(f"Combined shape: {combined.shape}")
            return combined
        
        return dataframes
    
    def loadFromRawData(
        self,
        dataType: str,
        filename: str,
        **kwargs
    ) -> pd.DataFrame:
        """
        Load data from raw data directory
        
        Args:
            dataType: Type of data ('csv', 'arff', 'pcap', 'live')
            filename: Name of the file
            **kwargs: Additional loader parameters
            
        Returns:
            Loaded DataFrame
        """
        filePath = self.pathUtils.getRawDataPath(dataType, filename)
        
        if not filePath.exists():
            raise FileNotFoundError(f"File not found: {filePath}")
        
        return self.loadData(str(filePath), dataType=dataType, **kwargs)
    
    def loadAndSplit(
        self,
        filePath: str,
        labelColumn: str,
        trainSize: float = 0.64,
        valSize: float = 0.16,
        testSize: float = 0.20,
        randomState: int = 42,
        stratify: bool = True,
        **kwargs
    ) -> Dict[str, Tuple[pd.DataFrame, pd.Series]]:
        """
        Load data and split into train/val/test sets
        
        Args:
            filePath: Path to data file
            labelColumn: Name of label column
            trainSize: Proportion for training set
            valSize: Proportion for validation set
            testSize: Proportion for test set
            randomState: Random seed
            stratify: Whether to use stratified splitting
            **kwargs: Additional loader parameters
            
        Returns:
            Dictionary with 'train', 'val', 'test' splits
        """
        from sklearn.model_selection import train_test_split
        
        # Validate split proportions
        if not abs(trainSize + valSize + testSize - 1.0) < 1e-6:
            raise ValueError("Split proportions must sum to 1.0")
        
        # Load data
        data = self.loadData(filePath, **kwargs)
        
        # Separate features and labels
        if labelColumn not in data.columns:
            raise ValueError(f"Label column '{labelColumn}' not found")
        
        X = data.drop(columns=[labelColumn])
        y = data[labelColumn]
        
        logger.info(f"Splitting data: train={trainSize}, val={valSize}, test={testSize}")
        
        # First split: separate test set
        stratifyArg = y if stratify else None
        
        XTemp, XTest, yTemp, yTest = train_test_split(
            X, y,
            test_size=testSize,
            random_state=randomState,
            stratify=stratifyArg
        )
        
        # Second split: separate train and validation
        valProportion = valSize / (trainSize + valSize)
        stratifyArg = yTemp if stratify else None
        
        XTrain, XVal, yTrain, yVal = train_test_split(
            XTemp, yTemp,
            test_size=valProportion,
            random_state=randomState,
            stratify=stratifyArg
        )
        
        logger.info(f"Split complete - Train: {XTrain.shape}, Val: {XVal.shape}, Test: {XTest.shape}")
        
        return {
            'train': (XTrain, yTrain),
            'val': (XVal, yVal),
            'test': (XTest, yTest)
        }
    
    def _resolvePath(self, filePath: str) -> Path:
        """
        Resolve file path (handle relative paths)
        
        Args:
            filePath: Original file path
            
        Returns:
            Resolved Path object
        """
        path = Path(filePath)
        
        if path.is_absolute() and path.exists():
            return path
        
        # Try relative to raw data directory
        for dataType in ['csv', 'arff', 'pcap', 'live']:
            candidatePath = self.pathUtils.getRawDataPath(dataType, path.name)
            if candidatePath.exists():
                return candidatePath
        
        # Try as is
        if path.exists():
            return path
        
        raise FileNotFoundError(f"Could not resolve path: {filePath}")
    
    def getSupportedFormats(self) -> List[str]:
        """
        Get list of supported file formats
        
        Returns:
            List of supported file extensions
        """
        return AutoDetectFactory.getSupportedFormats()


Union = Any  # Fix for type hint
