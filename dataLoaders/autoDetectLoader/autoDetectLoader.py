"""
Auto-Detect Loader Module
=========================
Automatically detects file type and uses appropriate loader.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from ..baseLoader import BaseLoader, LoaderConfig, LoaderResult
from ..csvLoader import CsvLoader
from ..arffLoader import ArffLoader
from ..pcapLoader import PcapLoader


class AutoDetectLoader:
    """
    Auto-detecting data loader.
    
    Automatically determines the appropriate loader based on file extension
    or content inspection, and delegates loading to the correct implementation.
    
    Features:
        - Extension-based detection
        - Content-based detection for ambiguous files
        - Unified interface for all file types
        - Fallback mechanisms
        
    Example:
        >>> loader = AutoDetectLoader()
        >>> result = loader.load("path/to/data.csv")  # Uses CsvLoader
        >>> result = loader.load("path/to/data.arff")  # Uses ArffLoader
    """
    
    def __init__(self, config: Optional[LoaderConfig] = None):
        """
        Initialize auto-detect loader with all available loaders.
        
        Args:
            config: Optional shared configuration
        """
        self.config = config or LoaderConfig()
        
        # Initialize all loaders
        self._loaders: Dict[str, BaseLoader] = {
            "csv": CsvLoader(self.config),
            "arff": ArffLoader(self.config),
            "pcap": PcapLoader(self.config)
        }
        
        # Extension to loader mapping
        self._extensionMap: Dict[str, str] = {
            ".csv": "csv",
            ".CSV": "csv",
            ".txt": "csv",
            ".tsv": "csv",
            ".arff": "arff",
            ".ARFF": "arff",
            ".pcap": "pcap",
            ".pcapng": "pcap",
            ".cap": "pcap",
            ".PCAP": "pcap",
            ".PCAPNG": "pcap"
        }
        
    def load(
        self,
        source: Union[str, Path],
        forceType: Optional[str] = None,
        **kwargs
    ) -> LoaderResult:
        """
        Load data from file, auto-detecting the type.
        
        Args:
            source: Path to the file
            forceType: Force a specific loader type (csv, arff, pcap)
            **kwargs: Additional arguments passed to the loader
            
        Returns:
            LoaderResult from the appropriate loader
            
        Raises:
            ValueError: If file type cannot be determined
            FileNotFoundError: If file doesn't exist
        """
        path = Path(source)
        
        if not path.exists():
            raise FileNotFoundError(f"File not found: {source}")
        
        # Determine loader type
        if forceType:
            loaderType = forceType.lower()
        else:
            loaderType = self._detectType(path)
            
        if loaderType not in self._loaders:
            raise ValueError(
                f"Unknown loader type: {loaderType}. "
                f"Available: {list(self._loaders.keys())}"
            )
            
        # Use appropriate loader
        loader = self._loaders[loaderType]
        return loader.load(source, **kwargs)
    
    def _detectType(self, path: Path) -> str:
        """
        Detect file type from extension or content.
        
        Args:
            path: Path to file
            
        Returns:
            Loader type string
            
        Raises:
            ValueError: If type cannot be determined
        """
        extension = path.suffix.lower()
        
        # Try extension mapping
        if extension in self._extensionMap:
            return self._extensionMap[extension]
            
        # Try content inspection
        detectedType = self._inspectContent(path)
        if detectedType:
            return detectedType
            
        raise ValueError(
            f"Cannot determine file type for: {path.name}. "
            f"Supported extensions: {list(self._extensionMap.keys())}"
        )
    
    def _inspectContent(self, path: Path) -> Optional[str]:
        """
        Inspect file content to determine type.
        
        Args:
            path: Path to file
            
        Returns:
            Detected loader type or None
        """
        try:
            with open(path, "rb") as f:
                header = f.read(1024)
                
            # Check for PCAP magic bytes
            pcapMagic = [
                b"\xa1\xb2\xc3\xd4",  # PCAP big-endian
                b"\xd4\xc3\xb2\xa1",  # PCAP little-endian
                b"\x0a\x0d\x0d\x0a"   # PCAPNG
            ]
            if any(header.startswith(magic) for magic in pcapMagic):
                return "pcap"
                
            # Try to decode as text
            try:
                text = header.decode("utf-8").lower()
                
                # Check for ARFF markers
                if "@relation" in text or "@attribute" in text:
                    return "arff"
                    
                # Default to CSV for text files
                return "csv"
                
            except UnicodeDecodeError:
                pass
                
        except Exception:
            pass
            
        return None
    
    def getSupportedTypes(self) -> List[str]:
        """Get list of supported file types."""
        return list(self._loaders.keys())
    
    def getSupportedExtensions(self) -> List[str]:
        """Get list of supported file extensions."""
        return list(self._extensionMap.keys())
    
    def getFileInfo(self, source: Union[str, Path]) -> Dict[str, Any]:
        """
        Get file information including detected type.
        
        Args:
            source: Path to file
            
        Returns:
            Dictionary with file info
        """
        path = Path(source)
        
        info = {
            "name": path.name,
            "extension": path.suffix,
            "size": path.stat().st_size if path.exists() else 0,
            "exists": path.exists(),
            "detectedType": None
        }
        
        if path.exists():
            try:
                info["detectedType"] = self._detectType(path)
            except ValueError:
                pass
                
        return info
    
    def loadDirectory(
        self,
        directory: Union[str, Path],
        recursive: bool = False,
        fileTypes: Optional[List[str]] = None,
        concat: bool = True,
        **kwargs
    ) -> Union[LoaderResult, List[LoaderResult]]:
        """
        Load all supported files from a directory.
        
        Args:
            directory: Path to directory
            recursive: Whether to search recursively
            fileTypes: Filter by specific file types
            concat: Whether to concatenate results
            **kwargs: Additional loader arguments
            
        Returns:
            Combined or list of LoaderResults
        """
        import pandas as pd
        import time
        
        dirPath = Path(directory)
        
        if not dirPath.is_dir():
            raise ValueError(f"Not a directory: {directory}")
            
        # Find all files
        pattern = "**/*" if recursive else "*"
        files = []
        
        for ext in self._extensionMap.keys():
            files.extend(dirPath.glob(f"{pattern}{ext}"))
            
        # Filter by type if specified
        if fileTypes:
            files = [
                f for f in files 
                if self._extensionMap.get(f.suffix.lower()) in fileTypes
            ]
            
        # Load all files
        results = []
        startTime = time.time()
        
        for filePath in files:
            try:
                result = self.load(filePath, **kwargs)
                results.append(result)
            except Exception as e:
                print(f"Warning: Failed to load {filePath}: {e}")
                
        if concat and results:
            combinedData = pd.concat([r.data for r in results], ignore_index=True)
            
            return LoaderResult(
                data=combinedData,
                metadata={
                    "directory": str(dirPath.absolute()),
                    "numFiles": len(results),
                    "files": [r.metadata.get("source", "") for r in results]
                },
                fileType="mixed",
                numRows=len(combinedData),
                numColumns=len(combinedData.columns),
                columnNames=list(combinedData.columns),
                dtypes={col: str(dtype) for col, dtype in combinedData.dtypes.items()},
                memoryUsage=combinedData.memory_usage(deep=True).sum() / 1024**2,
                loadTime=time.time() - startTime,
                errors=[e for r in results for e in r.errors],
                warnings=[w for r in results for w in r.warnings]
            )
            
        return results
