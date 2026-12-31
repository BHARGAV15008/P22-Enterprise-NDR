"""
ARFF Data Loader
Handles loading and validation of ARFF (Attribute-Relation File Format) files
"""

import pandas as pd
from pathlib import Path
from typing import Optional
import logging

from encryptedTrafficIDS.dataLoaders.baseLoader.abstractDataLoader import AbstractDataLoader

logger = logging.getLogger(__name__)


class ArffDataLoader(AbstractDataLoader):
    """
    ARFF data loader for Weka-format files
    Common in VPN scenario datasets
    """
    
    def __init__(self, filePath: str, **kwargs):
        """
        Initialize ARFF loader
        
        Args:
            filePath: Path to ARFF file
            **kwargs: Additional loader parameters
        """
        super().__init__(filePath, **kwargs)
        
        # Validate file exists
        if not Path(filePath).exists():
            raise FileNotFoundError(f"ARFF file not found: {filePath}")
    
    def load(self) -> pd.DataFrame:
        """
        Load ARFF file
        
        Returns:
            DataFrame containing loaded data
        """
        try:
            logger.info(f"Loading ARFF file: {self.filePath}")
            
            # Try scipy first (most common)
            try:
                from scipy.io import arff as scipy_arff
                
                with open(self.filePath, 'r', encoding='utf-8') as f:
                    data, meta = scipy_arff.loadarff(f)
                
                # Convert to pandas DataFrame
                self.data = pd.DataFrame(data)
                
                # Decode byte strings if present
                for col in self.data.columns:
                    if self.data[col].dtype == 'object':
                        try:
                            self.data[col] = self.data[col].str.decode('utf-8')
                        except (AttributeError, UnicodeDecodeError):
                            pass
                
                logger.info(f"Loaded ARFF with shape: {self.data.shape}")
                
                # Store attribute metadata
                self.metadata['attributes'] = meta.names()
                self.metadata['attributeTypes'] = {
                    name: str(attr_type) for name, attr_type in zip(meta.names(), meta.types())
                }
                
            except ImportError:
                logger.warning("scipy not available, trying liac-arff")
                self._loadWithLiacArff()
            
            # Store metadata
            self.metadata.update(self.getMetadata())
            
            return self.data
            
        except Exception as e:
            logger.error(f"Error loading ARFF file: {str(e)}")
            raise
    
    def _loadWithLiacArff(self):
        """Fallback loading with liac-arff library"""
        try:
            import arff
            
            with open(self.filePath, 'r', encoding='utf-8') as f:
                arffData = arff.load(f)
            
            # Extract data
            data = arffData['data']
            attributes = [attr[0] for attr in arffData['attributes']]
            
            # Create DataFrame
            self.data = pd.DataFrame(data, columns=attributes)
            
            logger.info(f"Loaded ARFF with liac-arff, shape: {self.data.shape}")
            
            # Store attribute metadata
            self.metadata['attributes'] = attributes
            self.metadata['relation'] = arffData.get('relation', 'unknown')
            
        except ImportError:
            raise ImportError(
                "Neither scipy nor liac-arff is available. "
                "Install with: pip install scipy or pip install liac-arff"
            )
    
    def validate(self) -> bool:
        """
        Validate loaded ARFF data
        
        Returns:
            True if validation passes
        """
        if self.data is None:
            raise ValueError("Data not loaded yet. Call load() first.")
        
        logger.info("Validating ARFF data...")
        
        # Check if data is empty
        if self.data.empty:
            logger.error("Loaded data is empty")
            return False
        
        # Check for required attributes in ARFF
        if 'attributes' in self.metadata:
            logger.info(f"ARFF attributes: {self.metadata['attributes']}")
        
        # Check for completely null columns
        nullColumns = self.data.columns[self.data.isnull().all()].tolist()
        if nullColumns:
            logger.warning(f"Found completely null columns: {nullColumns}")
        
        # Log basic statistics
        stats = self.getBasicStats()
        logger.info(f"Total missing values: {sum(stats['missingValues'].values())}")
        logger.info(f"Duplicate rows: {stats['duplicateRows']}")
        
        logger.info("ARFF validation complete")
        return True
    
    def convertNominalToNumeric(self, columns: Optional[list] = None):
        """
        Convert nominal (categorical) attributes to numeric
        
        Args:
            columns: List of columns to convert, or None for all categorical
        """
        if self.data is None:
            raise ValueError("Data not loaded yet. Call load() first.")
        
        if columns is None:
            columns = self.data.select_dtypes(include=['object', 'category']).columns.tolist()
        
        logger.info(f"Converting {len(columns)} nominal columns to numeric")
        
        for col in columns:
            if col in self.data.columns:
                self.data[col] = pd.Categorical(self.data[col]).codes
                logger.debug(f"Converted '{col}' to numeric codes")
        
        logger.info("Nominal to numeric conversion complete")
    
    def getAttributeInfo(self) -> dict:
        """
        Get information about ARFF attributes
        
        Returns:
            Dictionary with attribute information
        """
        if 'attributes' not in self.metadata:
            logger.warning("Attribute metadata not available")
            return {}
        
        info = {
            'numAttributes': len(self.metadata['attributes']),
            'attributeNames': self.metadata['attributes']
        }
        
        if 'attributeTypes' in self.metadata:
            info['attributeTypes'] = self.metadata['attributeTypes']
        
        return info
