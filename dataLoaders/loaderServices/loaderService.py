"""
Loader Service Module
=====================
Service layer for data loading operations with factory pattern.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Type, Union

from ..baseLoader import BaseLoader, LoaderConfig, LoaderResult
from ..csvLoader import CsvLoader
from ..arffLoader import ArffLoader
from ..pcapLoader import PcapLoader
from ..autoDetectLoader import AutoDetectLoader


class LoaderFactory:
    """
    Factory class for creating data loaders.
    
    Provides a centralized way to instantiate and manage data loaders
    based on configuration or file type requirements.
    
    Example:
        >>> factory = LoaderFactory()
        >>> loader = factory.getLoader("csv")
        >>> result = loader.load("data.csv")
    """
    
    _loaderRegistry: Dict[str, Type[BaseLoader]] = {
        "csv": CsvLoader,
        "arff": ArffLoader,
        "pcap": PcapLoader
    }
    
    @classmethod
    def registerLoader(cls, name: str, loaderClass: Type[BaseLoader]) -> None:
        """
        Register a new loader type.
        
        Args:
            name: Loader type name
            loaderClass: Loader class to register
        """
        cls._loaderRegistry[name.lower()] = loaderClass
    
    @classmethod
    def getLoader(
        cls,
        loaderType: str,
        config: Optional[LoaderConfig] = None
    ) -> BaseLoader:
        """
        Get a loader instance by type.
        
        Args:
            loaderType: Type of loader (csv, arff, pcap)
            config: Optional loader configuration
            
        Returns:
            Loader instance
            
        Raises:
            ValueError: If loader type is not registered
        """
        loaderType = loaderType.lower()
        
        if loaderType not in cls._loaderRegistry:
            raise ValueError(
                f"Unknown loader type: {loaderType}. "
                f"Available: {list(cls._loaderRegistry.keys())}"
            )
            
        return cls._loaderRegistry[loaderType](config)
    
    @classmethod
    def getAutoLoader(cls, config: Optional[LoaderConfig] = None) -> AutoDetectLoader:
        """
        Get auto-detect loader instance.
        
        Args:
            config: Optional loader configuration
            
        Returns:
            AutoDetectLoader instance
        """
        return AutoDetectLoader(config)
    
    @classmethod
    def getAvailableLoaders(cls) -> List[str]:
        """Get list of available loader types."""
        return list(cls._loaderRegistry.keys())


class LoaderService:
    """
    Service class for data loading operations.
    
    Provides a high-level interface for loading data with support for:
    - Interactive CLI prompts
    - Batch loading
    - Automatic type detection
    - Configuration management
    
    Example:
        >>> service = LoaderService()
        >>> result = service.load("path/to/data.csv")
        >>> results = service.loadBatch(["file1.csv", "file2.arff"])
    """
    
    def __init__(self, config: Optional[LoaderConfig] = None):
        """
        Initialize loader service.
        
        Args:
            config: Optional default configuration
        """
        self.config = config or LoaderConfig()
        self._autoLoader = AutoDetectLoader(self.config)
        
    def load(
        self,
        source: Union[str, Path],
        loaderType: Optional[str] = None,
        **kwargs
    ) -> LoaderResult:
        """
        Load data from a file.
        
        Args:
            source: Path to file
            loaderType: Optional loader type override
            **kwargs: Additional loader arguments
            
        Returns:
            LoaderResult with data
        """
        if loaderType:
            loader = LoaderFactory.getLoader(loaderType, self.config)
            return loader.load(source, **kwargs)
        else:
            return self._autoLoader.load(source, **kwargs)
    
    def loadBatch(
        self,
        sources: List[Union[str, Path]],
        concat: bool = False,
        **kwargs
    ) -> Union[LoaderResult, List[LoaderResult]]:
        """
        Load data from multiple files.
        
        Args:
            sources: List of file paths
            concat: Whether to concatenate results
            **kwargs: Additional loader arguments
            
        Returns:
            Combined or list of LoaderResults
        """
        import pandas as pd
        import time
        
        results = []
        startTime = time.time()
        
        for source in sources:
            try:
                result = self.load(source, **kwargs)
                results.append(result)
            except Exception as e:
                print(f"Warning: Failed to load {source}: {e}")
                
        if concat and results:
            combinedData = pd.concat([r.data for r in results], ignore_index=True)
            
            return LoaderResult(
                data=combinedData,
                metadata={"sources": [str(s) for s in sources], "numFiles": len(results)},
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
    
    def loadDirectory(
        self,
        directory: Union[str, Path],
        pattern: str = "*",
        recursive: bool = False,
        **kwargs
    ) -> LoaderResult:
        """
        Load all files from a directory.
        
        Args:
            directory: Directory path
            pattern: Glob pattern for file matching
            recursive: Whether to search recursively
            **kwargs: Additional loader arguments
            
        Returns:
            Combined LoaderResult
        """
        return self._autoLoader.loadDirectory(
            directory,
            recursive=recursive,
            concat=True,
            **kwargs
        )
    
    def getFileInfo(self, source: Union[str, Path]) -> Dict[str, Any]:
        """
        Get information about a file.
        
        Args:
            source: Path to file
            
        Returns:
            File information dictionary
        """
        return self._autoLoader.getFileInfo(source)
    
    def interactiveLoad(self) -> Optional[LoaderResult]:
        """
        Interactive CLI for loading data.
        
        Returns:
            LoaderResult or None if cancelled
        """
        try:
            from rich.console import Console
            from rich.prompt import Prompt, Confirm
            from rich.table import Table
            
            console = Console()
            
            console.print("\n[bold blue]═══ Data Loader ═══[/bold blue]\n")
            
            # Get file path
            filePath = Prompt.ask("Enter file path")
            
            if not Path(filePath).exists():
                console.print(f"[red]File not found: {filePath}[/red]")
                return None
                
            # Show file info
            info = self.getFileInfo(filePath)
            
            table = Table(title="File Information")
            table.add_column("Property", style="cyan")
            table.add_column("Value", style="green")
            
            for key, value in info.items():
                table.add_row(str(key), str(value))
                
            console.print(table)
            
            # Ask for loader type
            loaderType = Prompt.ask(
                "Loader type",
                choices=["auto", "csv", "arff", "pcap"],
                default="auto"
            )
            
            if loaderType == "auto":
                loaderType = None
                
            # Load confirmation
            if Confirm.ask("Proceed with loading?"):
                console.print("[yellow]Loading data...[/yellow]")
                
                result = self.load(filePath, loaderType=loaderType)
                
                console.print(f"[green]✓ Loaded {result.numRows} rows, {result.numColumns} columns[/green]")
                console.print(f"[dim]Memory: {result.memoryUsage:.2f} MB, Time: {result.loadTime:.2f}s[/dim]")
                
                return result
                
        except ImportError:
            print("Interactive mode requires 'rich' library: pip install rich")
            
            # Fallback to basic input
            filePath = input("Enter file path: ")
            return self.load(filePath)
            
        return None
    
    def getSupportedFormats(self) -> Dict[str, List[str]]:
        """
        Get supported file formats by loader type.
        
        Returns:
            Dictionary of loader type to extensions
        """
        return {
            "csv": [".csv", ".txt", ".tsv"],
            "arff": [".arff"],
            "pcap": [".pcap", ".pcapng", ".cap"]
        }
