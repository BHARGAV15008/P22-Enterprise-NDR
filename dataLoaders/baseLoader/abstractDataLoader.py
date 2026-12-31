"""
Abstract Data Loader Base Class
Defines the interface for all data loaders
"""

from abc import ABC, abstractmethod
from typing import Optional, Tuple, Dict, Any
import pandas as pd
import logging

logger = logging.getLogger(__name__)


class AbstractDataLoader(ABC):
    """
    Base abstract class for all data loaders
    Enterprise-level design with validation and error handling
    """
    
    def __init__(self, filePath: str, **kwargs):
        """
        Initialize data loader
        
        Args:
            filePath: Path to data file
            **kwargs: Additional loader-specific parameters
        """
        self.filePath = filePath
        self.kwargs = kwargs
        self.data: Optional[pd.DataFrame] = None
        self.metadata: Dict[str, Any] = {}
        
        logger.info(f"Initialized {self.__class__.__name__} for file: {filePath}")
    
    @abstractmethod
    def load(self) -> pd.DataFrame:
        """
        Load data from file
        Must be implemented by subclasses
        
        Returns:
            DataFrame containing loaded data
        """
        pass
    
    @abstractmethod
    def validate(self) -> bool:
        """
        Validate loaded data
        Must be implemented by subclasses
        
        Returns:
            True if data is valid, False otherwise
        """
        pass
    
    def getMetadata(self) -> Dict[str, Any]:
        """
        Get metadata about loaded data
        
        Returns:
            Dictionary containing metadata
        """
        if self.data is None:
            raise ValueError("Data not loaded yet. Call load() first.")
        
        self.metadata.update({
            'numRows': len(self.data),
            'numColumns': len(self.data.columns),
            'columns': list(self.data.columns),
            'dtypes': self.data.dtypes.to_dict(),
            'memoryUsageMB': self.data.memory_usage(deep=True).sum() / 1024 ** 2,
            'filePath': self.filePath
        })
        
        return self.metadata
    
    def getBasicStats(self) -> Dict[str, Any]:
        """
        Get basic statistics about the data
        
        Returns:
            Dictionary with statistics
        """
        if self.data is None:
            raise ValueError("Data not loaded yet. Call load() first.")
        
        stats = {
            'shape': self.data.shape,
            'missingValues': self.data.isnull().sum().to_dict(),
            'missingPercentage': (self.data.isnull().sum() / len(self.data) * 100).to_dict(),
            'duplicateRows': self.data.duplicated().sum(),
            'numericColumns': list(self.data.select_dtypes(include=['number']).columns),
            'categoricalColumns': list(self.data.select_dtypes(include=['object', 'category']).columns)
        }
        
        return stats
    
    def checkRequiredColumns(self, requiredColumns: list) -> bool:
        """
        Check if required columns exist in data
        
        Args:
            requiredColumns: List of required column names
            
        Returns:
            True if all required columns exist
        """
        if self.data is None:
            raise ValueError("Data not loaded yet. Call load() first.")
        
        missingColumns = set(requiredColumns) - set(self.data.columns)
        
        if missingColumns:
            logger.error(f"Missing required columns: {missingColumns}")
            return False
        
        return True
    
    def getData(self) -> pd.DataFrame:
        """
        Get loaded data
        
        Returns:
            DataFrame containing data
        """
        if self.data is None:
            raise ValueError("Data not loaded yet. Call load() first.")
        
        return self.data
    
    def splitFeaturesLabels(
        self,
        labelColumn: str,
        dropColumns: Optional[list] = None
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Split data into features and labels
        
        Args:
            labelColumn: Name of the label column
            dropColumns: Additional columns to drop
            
        Returns:
            Tuple of (features DataFrame, labels Series)
        """
        if self.data is None:
            raise ValueError("Data not loaded yet. Call load() first.")
        
        if labelColumn not in self.data.columns:
            raise ValueError(f"Label column '{labelColumn}' not found in data")
        
        # Get features
        X = self.data.copy()
        
        # Drop label column
        y = X.pop(labelColumn)
        
        # Drop additional columns if specified
        if dropColumns:
            existingDropColumns = [col for col in dropColumns if col in X.columns]
            if existingDropColumns:
                X = X.drop(columns=existingDropColumns)
                logger.debug(f"Dropped columns: {existingDropColumns}")
        
        logger.info(f"Split data into features {X.shape} and labels {y.shape}")
        
        return X, y
    
    def __repr__(self) -> str:
        """String representation"""
        return f"{self.__class__.__name__}(filePath='{self.filePath}')"
