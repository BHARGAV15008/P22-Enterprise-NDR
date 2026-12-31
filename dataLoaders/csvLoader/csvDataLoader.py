"""
CSV Data Loader
Handles loading and validation of CSV files
"""

import pandas as pd
from pathlib import Path
from typing import Optional, Dict, Any
import logging

from encryptedTrafficIDS.dataLoaders.baseLoader.abstractDataLoader import AbstractDataLoader

logger = logging.getLogger(__name__)


class CsvDataLoader(AbstractDataLoader):
    """
    CSV data loader with chunked reading support for large files
    """
    
    def __init__(
        self,
        filePath: str,
        chunkSize: Optional[int] = None,
        nrows: Optional[int] = None,
        encoding: str = 'utf-8',
        lowMemory: bool = True,
        **kwargs
    ):
        """
        Initialize CSV loader
        
        Args:
            filePath: Path to CSV file
            chunkSize: Number of rows per chunk for large files
            nrows: Number of rows to read (for testing)
            encoding: File encoding
            lowMemory: pandas low_memory option
            **kwargs: Additional pd.read_csv arguments
        """
        super().__init__(filePath, **kwargs)
        
        self.chunkSize = chunkSize
        self.nrows = nrows
        self.encoding = encoding
        self.lowMemory = lowMemory
        
        # Validate file exists
        if not Path(filePath).exists():
            raise FileNotFoundError(f"CSV file not found: {filePath}")
    
    def load(self) -> pd.DataFrame:
        """
        Load CSV file
        
        Returns:
            DataFrame containing loaded data
        """
        try:
            logger.info(f"Loading CSV file: {self.filePath}")
            
            if self.chunkSize:
                logger.info(f"Using chunked loading with chunk size: {self.chunkSize}")
                chunks = []
                
                for chunk in pd.read_csv(
                    self.filePath,
                    chunksize=self.chunkSize,
                    nrows=self.nrows,
                    encoding=self.encoding,
                    low_memory=self.lowMemory,
                    **self.kwargs
                ):
                    chunks.append(chunk)
                    logger.debug(f"Loaded chunk with {len(chunk)} rows")
                
                self.data = pd.concat(chunks, ignore_index=True)
                logger.info(f"Loaded {len(chunks)} chunks, total rows: {len(self.data)}")
            else:
                self.data = pd.read_csv(
                    self.filePath,
                    nrows=self.nrows,
                    encoding=self.encoding,
                    low_memory=self.lowMemory,
                    **self.kwargs
                )
                logger.info(f"Loaded CSV with shape: {self.data.shape}")
            
            # Store metadata
            self.metadata = self.getMetadata()
            
            return self.data
            
        except Exception as e:
            logger.error(f"Error loading CSV file: {str(e)}")
            raise
    
    def validate(self) -> bool:
        """
        Validate loaded CSV data
        
        Returns:
            True if validation passes
        """
        if self.data is None:
            raise ValueError("Data not loaded yet. Call load() first.")
        
        logger.info("Validating CSV data...")
        
        # Check if data is empty
        if self.data.empty:
            logger.error("Loaded data is empty")
            return False
        
        # Check for completely null columns
        nullColumns = self.data.columns[self.data.isnull().all()].tolist()
        if nullColumns:
            logger.warning(f"Found completely null columns: {nullColumns}")
        
        # Check data types
        logger.info(f"Data types: {self.data.dtypes.value_counts().to_dict()}")
        
        # Log basic statistics
        stats = self.getBasicStats()
        logger.info(f"Total missing values: {sum(stats['missingValues'].values())}")
        logger.info(f"Duplicate rows: {stats['duplicateRows']}")
        
        logger.info("CSV validation complete")
        return True
    
    def cleanColumnNames(self):
        """
        Clean column names (remove spaces, special characters)
        """
        if self.data is None:
            raise ValueError("Data not loaded yet. Call load() first.")
        
        originalColumns = self.data.columns.tolist()
        
        # Clean column names
        self.data.columns = (
            self.data.columns
            .str.strip()
            .str.lower()
            .str.replace(' ', '_')
            .str.replace('[^a-z0-9_]', '', regex=True)
        )
        
        renamedColumns = dict(zip(originalColumns, self.data.columns))
        logger.info(f"Cleaned {len(renamedColumns)} column names")
        
        return renamedColumns
    
    def inferDataTypes(self):
        """
        Infer and convert data types for better memory efficiency
        """
        if self.data is None:
            raise ValueError("Data not loaded yet. Call load() first.")
        
        logger.info("Inferring data types...")
        
        for col in self.data.columns:
            # Try to convert object columns to numeric if possible
            if self.data[col].dtype == 'object':
                try:
                    # Try numeric conversion
                    self.data[col] = pd.to_numeric(self.data[col])
                    logger.debug(f"Converted '{col}' to numeric")
                except (ValueError, TypeError):
                    # Try categorical if low cardinality
                    if self.data[col].nunique() / len(self.data) < 0.05:
                        self.data[col] = self.data[col].astype('category')
                        logger.debug(f"Converted '{col}' to category")
        
        logger.info("Data type inference complete")
    
    def getPreview(self, nrows: int = 5) -> pd.DataFrame:
        """
        Get preview of data
        
        Args:
            nrows: Number of rows to preview
            
        Returns:
            Preview DataFrame
        """
        if self.data is None:
            raise ValueError("Data not loaded yet. Call load() first.")
        
        return self.data.head(nrows)
