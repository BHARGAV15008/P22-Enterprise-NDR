"""
Auto-Detect Data Loader Factory
Automatically detects file type and returns appropriate loader
"""

from pathlib import Path
from typing import Union
import logging

from encryptedTrafficIDS.dataLoaders.baseLoader.abstractDataLoader import AbstractDataLoader
from encryptedTrafficIDS.dataLoaders.csvLoader.csvDataLoader import CsvDataLoader
from encryptedTrafficIDS.dataLoaders.arffLoader.arffDataLoader import ArffDataLoader

logger = logging.getLogger(__name__)


class AutoDetectFactory:
    """
    Factory for auto-detecting file type and creating appropriate loader
    """
    
    # Supported file extensions and their loaders
    LOADER_MAPPING = {
        '.csv': CsvDataLoader,
        '.arff': ArffDataLoader,
        '.txt': CsvDataLoader,  # Assume CSV-like format
        '.dat': CsvDataLoader,  # Assume CSV-like format
    }
    
    @staticmethod
    def createLoader(filePath: str, **kwargs) -> AbstractDataLoader:
        """
        Auto-detect file type and create appropriate loader
        
        Args:
            filePath: Path to data file
            **kwargs: Additional loader-specific parameters
            
        Returns:
            Appropriate data loader instance
        """
        path = Path(filePath)
        
        if not path.exists():
            raise FileNotFoundError(f"File not found: {filePath}")
        
        # Get file extension
        extension = path.suffix.lower()
        
        if not extension:
            logger.warning(f"No file extension found for: {filePath}")
            # Try to detect by content
            return AutoDetectFactory._detectByContent(filePath, **kwargs)
        
        # Get appropriate loader
        loaderClass = AutoDetectFactory.LOADER_MAPPING.get(extension)
        
        if loaderClass is None:
            # Try to detect by content as fallback
            logger.warning(f"Unknown file extension: {extension}, attempting content detection")
            return AutoDetectFactory._detectByContent(filePath, **kwargs)
        
        logger.info(f"Detected file type: {extension} -> Using {loaderClass.__name__}")
        return loaderClass(filePath, **kwargs)
    
    @staticmethod
    def _detectByContent(filePath: str, **kwargs) -> AbstractDataLoader:
        """
        Detect file type by examining content
        
        Args:
            filePath: Path to data file
            **kwargs: Additional loader parameters
            
        Returns:
            Appropriate data loader instance
        """
        logger.info(f"Attempting to detect file type by content: {filePath}")
        
        try:
            with open(filePath, 'r', encoding='utf-8', errors='ignore') as f:
                # Read first few lines
                lines = []
                for i, line in enumerate(f):
                    if i >= 20:  # Read first 20 lines
                        break
                    lines.append(line.strip())
            
            # Check for ARFF format
            if any(line.lower().startswith('@relation') for line in lines):
                logger.info("Detected ARFF format by content")
                return ArffDataLoader(filePath, **kwargs)
            
            # Check for CSV format (look for commas)
            if any(',' in line for line in lines[:5]):
                logger.info("Detected CSV format by content")
                return CsvDataLoader(filePath, **kwargs)
            
            # Check for tab-separated
            if any('\t' in line for line in lines[:5]):
                logger.info("Detected tab-separated format, using CSV loader")
                kwargs['sep'] = '\t'
                return CsvDataLoader(filePath, **kwargs)
            
            # Default to CSV
            logger.warning("Could not determine format, defaulting to CSV loader")
            return CsvDataLoader(filePath, **kwargs)
            
        except Exception as e:
            logger.error(f"Error detecting file type: {str(e)}")
            raise ValueError(f"Could not detect file type for: {filePath}")
    
    @staticmethod
    def getSupportedFormats() -> list:
        """
        Get list of supported file formats
        
        Returns:
            List of supported extensions
        """
        return list(AutoDetectFactory.LOADER_MAPPING.keys())
    
    @staticmethod
    def isSupported(filePath: str) -> bool:
        """
        Check if file format is supported
        
        Args:
            filePath: Path to data file
            
        Returns:
            True if format is supported
        """
        extension = Path(filePath).suffix.lower()
        return extension in AutoDetectFactory.LOADER_MAPPING
    
    @staticmethod
    def loadData(filePath: str, autoValidate: bool = True, **kwargs) -> 'pd.DataFrame':
        """
        Convenience method to auto-detect, load, and validate data
        
        Args:
            filePath: Path to data file
            autoValidate: Whether to automatically validate after loading
            **kwargs: Additional loader parameters
            
        Returns:
            Loaded DataFrame
        """
        # Create appropriate loader
        loader = AutoDetectFactory.createLoader(filePath, **kwargs)
        
        # Load data
        data = loader.load()
        
        # Validate if requested
        if autoValidate:
            isValid = loader.validate()
            if not isValid:
                logger.warning("Data validation failed")
        
        logger.info(f"Successfully loaded data from: {filePath}")
        
        return data
