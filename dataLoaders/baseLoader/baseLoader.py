"""
Base Loader Module - Abstract Base Class for All Data Loaders
==============================================================
Provides the foundation for all data loading implementations.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Union, Tuple
from pathlib import Path
import pandas as pd
import numpy as np
from dataclasses import dataclass, field


@dataclass
class LoaderConfig:
    """Configuration dataclass for data loaders."""
    
    filePath: Optional[str] = None
    directoryPath: Optional[str] = None
    chunkSize: Optional[int] = None
    columns: Optional[List[str]] = None
    skipRows: int = 0
    nRows: Optional[int] = None
    encoding: str = "utf-8"
    parallelLoading: bool = False
    numWorkers: int = 4
    verbose: bool = True
    validateData: bool = True
    extraOptions: Dict[str, Any] = field(default_factory=dict)


@dataclass
class LoaderResult:
    """Result dataclass returned by data loaders."""
    
    data: pd.DataFrame
    metadata: Dict[str, Any]
    fileType: str
    numRows: int
    numColumns: int
    columnNames: List[str]
    dtypes: Dict[str, str]
    memoryUsage: float
    loadTime: float
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def success(self) -> bool:
        """True when data was loaded without any errors (CLI contract)."""
        return self.data is not None and len(self.errors) == 0

    @property
    def message(self) -> str:
        """Human-readable status message summarizing the load outcome."""
        if self.errors:
            return "Data loading failed: " + "; ".join(self.errors)
        return (
            f"Loaded {self.numRows} rows x {self.numColumns} columns "
            f"({self.fileType}) in {self.loadTime:.2f}s"
        )


class BaseLoader(ABC):
    """
    Abstract Base Class for all data loaders.
    
    This class defines the interface that all concrete loader implementations
    must follow. It provides common functionality and enforces a consistent API.
    
    Attributes:
        config (LoaderConfig): Configuration for the loader
        supportedExtensions (List[str]): List of file extensions this loader supports
        
    Example:
        >>> class MyLoader(BaseLoader):
        ...     supportedExtensions = ['.myext']
        ...     def load(self, source): ...
        ...     def validate(self, data): ...
    """
    
    supportedExtensions: List[str] = []
    
    def __init__(self, config: Optional[LoaderConfig] = None):
        """
        Initialize the base loader.
        
        Args:
            config: Optional LoaderConfig instance
        """
        self.config = config or LoaderConfig()
        self._logger = self._setupLogger()
        
    def _setupLogger(self):
        """Set up logging for the loader."""
        import logging
        logger = logging.getLogger(f"encryptedTrafficIDS.dataLoaders.{self.__class__.__name__}")
        return logger
    
    @abstractmethod
    def load(
        self,
        source: Union[str, Path],
        **kwargs
    ) -> LoaderResult:
        """
        Load data from the specified source.
        
        Args:
            source: Path to the file or directory to load
            **kwargs: Additional keyword arguments
            
        Returns:
            LoaderResult containing the loaded data and metadata
            
        Raises:
            FileNotFoundError: If the source does not exist
            ValueError: If the file format is not supported
        """
        pass
    
    @abstractmethod
    def validate(self, data: pd.DataFrame) -> Tuple[bool, List[str]]:
        """
        Validate the loaded data.
        
        Args:
            data: DataFrame to validate
            
        Returns:
            Tuple of (is_valid, list_of_errors)
        """
        pass
    
    def loadChunked(
        self,
        source: Union[str, Path],
        chunkSize: int = 10000,
        **kwargs
    ):
        """
        Generator that yields data in chunks.
        
        Args:
            source: Path to the file to load
            chunkSize: Number of rows per chunk
            **kwargs: Additional keyword arguments
            
        Yields:
            DataFrame chunks
        """
        raise NotImplementedError("Chunked loading not implemented for this loader")
    
    def loadMultiple(
        self,
        sources: List[Union[str, Path]],
        concat: bool = True,
        **kwargs
    ) -> Union[LoaderResult, List[LoaderResult]]:
        """
        Load data from multiple sources.
        
        Args:
            sources: List of paths to load
            concat: Whether to concatenate results into single DataFrame
            **kwargs: Additional keyword arguments
            
        Returns:
            Single LoaderResult if concat=True, else list of LoaderResults
        """
        import time
        
        results = []
        startTime = time.time()
        
        for source in sources:
            result = self.load(source, **kwargs)
            results.append(result)
            
        if concat and results:
            combinedData = pd.concat([r.data for r in results], ignore_index=True)
            totalTime = time.time() - startTime
            
            return LoaderResult(
                data=combinedData,
                metadata={"sources": [str(s) for s in sources], "numFiles": len(sources)},
                fileType=results[0].fileType,
                numRows=len(combinedData),
                numColumns=len(combinedData.columns),
                columnNames=list(combinedData.columns),
                dtypes={col: str(dtype) for col, dtype in combinedData.dtypes.items()},
                memoryUsage=combinedData.memory_usage(deep=True).sum() / 1024**2,
                loadTime=totalTime,
                errors=[e for r in results for e in r.errors],
                warnings=[w for r in results for w in r.warnings]
            )
        
        return results
    
    def canHandle(self, source: Union[str, Path]) -> bool:
        """
        Check if this loader can handle the given source.
        
        Args:
            source: Path to check
            
        Returns:
            True if this loader can handle the source
        """
        path = Path(source)
        return path.suffix.lower() in self.supportedExtensions
    
    def getFileInfo(self, source: Union[str, Path]) -> Dict[str, Any]:
        """
        Get information about a file without loading it.
        
        Args:
            source: Path to the file
            
        Returns:
            Dictionary with file information
        """
        import os
        
        path = Path(source)
        
        if not path.exists():
            raise FileNotFoundError(f"File not found: {source}")
            
        stat = path.stat()
        
        return {
            "name": path.name,
            "extension": path.suffix,
            "size": stat.st_size,
            "sizeHuman": self._formatFileSize(stat.st_size),
            "modified": stat.st_mtime,
            "created": stat.st_ctime,
            "isFile": path.is_file(),
            "isDirectory": path.is_dir(),
            "absolutePath": str(path.absolute())
        }
    
    @staticmethod
    def _formatFileSize(size: int) -> str:
        """Format file size in human-readable format."""
        for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
            if size < 1024.0:
                return f"{size:.2f} {unit}"
            size /= 1024.0
        return f"{size:.2f} PB"
    
    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(extensions={self.supportedExtensions})"
