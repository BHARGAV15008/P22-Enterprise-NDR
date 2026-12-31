"""
CSV Loader Module
=================
Handles loading of CSV files for network traffic data.
"""

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union, Generator
import pandas as pd
import numpy as np

from ..baseLoader import BaseLoader, LoaderConfig, LoaderResult


class CsvLoader(BaseLoader):
    """
    CSV Data Loader for network traffic datasets.
    
    Supports various CSV formats commonly used in IDS datasets including
    CIC-IDS2017, UNSW-NB15, and custom network traffic CSVs.
    
    Features:
        - Chunked loading for large files
        - Parallel loading for multiple files
        - Automatic type inference
        - Memory optimization
        - Data validation
        
    Example:
        >>> loader = CsvLoader()
        >>> result = loader.load("path/to/traffic.csv")
        >>> print(result.numRows, result.numColumns)
    """
    
    supportedExtensions = [".csv", ".CSV", ".txt", ".tsv"]
    
    def __init__(self, config: Optional[LoaderConfig] = None):
        """
        Initialize CSV loader.
        
        Args:
            config: Optional loader configuration
        """
        super().__init__(config)
        self._defaultDtypes = self._getDefaultDtypes()
        
    def _getDefaultDtypes(self) -> Dict[str, str]:
        """Get default data types for common columns."""
        return {
            "Flow ID": "object",
            "Source IP": "object",
            "Src IP": "object",
            "Destination IP": "object",
            "Dst IP": "object",
            "Source Port": "int32",
            "Src Port": "int32",
            "Destination Port": "int32",
            "Dst Port": "int32",
            "Protocol": "int8",
            "Timestamp": "object",
            "Flow Duration": "int64",
            "Label": "object"
        }
    
    def load(
        self,
        source: Union[str, Path],
        delimiter: str = ",",
        header: Union[int, List[int], str] = "infer",
        useCols: Optional[List[str]] = None,
        dtype: Optional[Dict[str, Any]] = None,
        naValues: Optional[List[str]] = None,
        lowMemory: bool = True,
        **kwargs
    ) -> LoaderResult:
        """
        Load data from a CSV file.
        
        Args:
            source: Path to the CSV file
            delimiter: Column delimiter
            header: Row number(s) to use as column names
            useCols: Columns to load (None for all)
            dtype: Column data types
            naValues: Additional strings to recognize as NA/NaN
            lowMemory: Use low memory mode for large files
            **kwargs: Additional pandas read_csv arguments
            
        Returns:
            LoaderResult with loaded data and metadata
            
        Raises:
            FileNotFoundError: If file doesn't exist
            pd.errors.ParserError: If CSV parsing fails
        """
        startTime = time.time()
        path = Path(source)
        
        if not path.exists():
            raise FileNotFoundError(f"CSV file not found: {source}")
            
        if not self.canHandle(path):
            raise ValueError(f"Unsupported file type: {path.suffix}")
        
        errors = []
        warnings = []
        
        # Prepare NA values
        defaultNaValues = ["", "NA", "N/A", "NaN", "nan", "null", "NULL", "None", "Infinity", "-Infinity"]
        allNaValues = list(set(defaultNaValues + (naValues or [])))
        
        # Prepare dtype mapping
        finalDtypes = {**self._defaultDtypes, **(dtype or {})}
        
        try:
            # Read CSV with optimizations
            data = pd.read_csv(
                path,
                delimiter=delimiter,
                header=header,
                usecols=useCols or self.config.columns,
                dtype=finalDtypes if not lowMemory else None,
                na_values=allNaValues,
                low_memory=lowMemory,
                skiprows=self.config.skipRows,
                nrows=self.config.nRows,
                encoding=self.config.encoding,
                on_bad_lines="warn",
                **kwargs
            )
            
            # Clean column names
            data.columns = data.columns.str.strip()
            
            # Optimize memory usage
            data = self._optimizeMemory(data)
            
            # Validate if configured
            if self.config.validateData:
                isValid, validationErrors = self.validate(data)
                if not isValid:
                    warnings.extend(validationErrors)
                    
        except Exception as e:
            self._logger.error(f"Error loading CSV: {e}")
            raise
            
        loadTime = time.time() - startTime
        
        return LoaderResult(
            data=data,
            metadata={
                "source": str(path.absolute()),
                "delimiter": delimiter,
                "encoding": self.config.encoding,
                "originalShape": data.shape
            },
            fileType="csv",
            numRows=len(data),
            numColumns=len(data.columns),
            columnNames=list(data.columns),
            dtypes={col: str(dtype) for col, dtype in data.dtypes.items()},
            memoryUsage=data.memory_usage(deep=True).sum() / 1024**2,
            loadTime=loadTime,
            errors=errors,
            warnings=warnings
        )
    
    def loadChunked(
        self,
        source: Union[str, Path],
        chunkSize: int = 10000,
        **kwargs
    ) -> Generator[pd.DataFrame, None, None]:
        """
        Load CSV in chunks for memory-efficient processing.
        
        Args:
            source: Path to CSV file
            chunkSize: Number of rows per chunk
            **kwargs: Additional arguments for read_csv
            
        Yields:
            DataFrame chunks
        """
        path = Path(source)
        
        if not path.exists():
            raise FileNotFoundError(f"CSV file not found: {source}")
            
        chunkIterator = pd.read_csv(
            path,
            chunksize=chunkSize,
            encoding=self.config.encoding,
            on_bad_lines="warn",
            **kwargs
        )
        
        for chunk in chunkIterator:
            chunk.columns = chunk.columns.str.strip()
            yield self._optimizeMemory(chunk)
    
    def validate(self, data: pd.DataFrame) -> Tuple[bool, List[str]]:
        """
        Validate loaded CSV data.
        
        Args:
            data: DataFrame to validate
            
        Returns:
            Tuple of (is_valid, errors)
        """
        errors = []
        
        # Check for empty DataFrame
        if data.empty:
            errors.append("DataFrame is empty")
            
        # Check for duplicate columns
        duplicateCols = data.columns[data.columns.duplicated()].tolist()
        if duplicateCols:
            errors.append(f"Duplicate columns found: {duplicateCols}")
            
        # Check for high percentage of missing values
        missingPct = (data.isnull().sum() / len(data) * 100)
        highMissing = missingPct[missingPct > 50].index.tolist()
        if highMissing:
            errors.append(f"Columns with >50% missing values: {highMissing}")
            
        # Check for infinite values in numeric columns
        numericCols = data.select_dtypes(include=[np.number]).columns
        for col in numericCols:
            if np.isinf(data[col]).any():
                errors.append(f"Infinite values found in column: {col}")
                
        return len(errors) == 0, errors
    
    def _optimizeMemory(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Optimize DataFrame memory usage by downcasting types.
        
        Args:
            data: DataFrame to optimize
            
        Returns:
            Memory-optimized DataFrame
        """
        for col in data.columns:
            colType = data[col].dtype
            
            if pd.api.types.is_object_dtype(colType) or pd.api.types.is_string_dtype(colType):
                # Check if can convert to category
                numUnique = data[col].nunique()
                numTotal = len(data[col])
                if numTotal > 0 and numUnique / numTotal < 0.5:  # Less than 50% unique
                    data[col] = data[col].astype("category")
                    
            elif pd.api.types.is_integer_dtype(colType):
                # Downcast integers
                data[col] = pd.to_numeric(data[col], downcast="integer")
                
            elif pd.api.types.is_float_dtype(colType):
                # Downcast floats
                data[col] = pd.to_numeric(data[col], downcast="float")
                
        return data
    
    def getPreview(
        self,
        source: Union[str, Path],
        nRows: int = 5,
        **kwargs
    ) -> pd.DataFrame:
        """
        Get a preview of the CSV file without loading entirely.
        
        Args:
            source: Path to CSV file
            nRows: Number of rows to preview
            **kwargs: Additional arguments
            
        Returns:
            Preview DataFrame
        """
        return pd.read_csv(source, nrows=nRows, **kwargs)
    
    def inferSchema(
        self,
        source: Union[str, Path],
        sampleSize: int = 1000
    ) -> Dict[str, str]:
        """
        Infer data types from a sample of the CSV.
        
        Args:
            source: Path to CSV file
            sampleSize: Number of rows to sample
            
        Returns:
            Dictionary of column names to inferred types
        """
        sample = pd.read_csv(source, nrows=sampleSize)
        return {col: str(dtype) for col, dtype in sample.dtypes.items()}
