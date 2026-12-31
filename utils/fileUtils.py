"""
File Utilities Module
Provides file operations, path validation, and file management utilities
"""

import os
import json
import pickle
import shutil
import logging
from pathlib import Path
from typing import Any, Optional, Union, List
import pandas as pd

logger = logging.getLogger(__name__)


class FileUtils:
    """
    Enterprise-level file utilities
    """
    
    @staticmethod
    def ensureDir(dirPath: Union[str, Path]) -> Path:
        """
        Ensure directory exists, create if it doesn't
        
        Args:
            dirPath: Directory path
            
        Returns:
            Path object
        """
        path = Path(dirPath)
        path.mkdir(parents=True, exist_ok=True)
        logger.debug(f"Ensured directory exists: {path}")
        return path
    
    @staticmethod
    def fileExists(filePath: Union[str, Path]) -> bool:
        """
        Check if file exists
        
        Args:
            filePath: File path
            
        Returns:
            True if exists
        """
        return Path(filePath).exists()
    
    @staticmethod
    def deleteFile(filePath: Union[str, Path], silent: bool = False):
        """
        Delete file if it exists
        
        Args:
            filePath: File path
            silent: If True, don't raise error if file doesn't exist
        """
        path = Path(filePath)
        
        if path.exists():
            path.unlink()
            logger.info(f"Deleted file: {path}")
        elif not silent:
            raise FileNotFoundError(f"File not found: {path}")
    
    @staticmethod
    def deleteDir(dirPath: Union[str, Path], silent: bool = False):
        """
        Delete directory and all contents
        
        Args:
            dirPath: Directory path
            silent: If True, don't raise error if directory doesn't exist
        """
        path = Path(dirPath)
        
        if path.exists():
            shutil.rmtree(path)
            logger.info(f"Deleted directory: {path}")
        elif not silent:
            raise FileNotFoundError(f"Directory not found: {path}")
    
    @staticmethod
    def copyFile(srcPath: Union[str, Path], dstPath: Union[str, Path]):
        """
        Copy file from source to destination
        
        Args:
            srcPath: Source file path
            dstPath: Destination file path
        """
        src = Path(srcPath)
        dst = Path(dstPath)
        
        if not src.exists():
            raise FileNotFoundError(f"Source file not found: {src}")
        
        FileUtils.ensureDir(dst.parent)
        shutil.copy2(src, dst)
        logger.info(f"Copied file: {src} -> {dst}")
    
    @staticmethod
    def moveFile(srcPath: Union[str, Path], dstPath: Union[str, Path]):
        """
        Move file from source to destination
        
        Args:
            srcPath: Source file path
            dstPath: Destination file path
        """
        src = Path(srcPath)
        dst = Path(dstPath)
        
        if not src.exists():
            raise FileNotFoundError(f"Source file not found: {src}")
        
        FileUtils.ensureDir(dst.parent)
        shutil.move(str(src), str(dst))
        logger.info(f"Moved file: {src} -> {dst}")
    
    @staticmethod
    def getFileSize(filePath: Union[str, Path], unit: str = 'MB') -> float:
        """
        Get file size
        
        Args:
            filePath: File path
            unit: Size unit ('B', 'KB', 'MB', 'GB')
            
        Returns:
            File size in specified unit
        """
        path = Path(filePath)
        
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        
        sizeBytes = path.stat().st_size
        
        units = {
            'B': 1,
            'KB': 1024,
            'MB': 1024 ** 2,
            'GB': 1024 ** 3
        }
        
        if unit not in units:
            raise ValueError(f"Invalid unit: {unit}. Choose from {list(units.keys())}")
        
        return sizeBytes / units[unit]
    
    @staticmethod
    def listFiles(
        dirPath: Union[str, Path],
        pattern: str = "*",
        recursive: bool = False
    ) -> List[Path]:
        """
        List files in directory
        
        Args:
            dirPath: Directory path
            pattern: File pattern (e.g., "*.csv")
            recursive: If True, search recursively
            
        Returns:
            List of file paths
        """
        path = Path(dirPath)
        
        if not path.exists():
            raise FileNotFoundError(f"Directory not found: {path}")
        
        if recursive:
            files = list(path.rglob(pattern))
        else:
            files = list(path.glob(pattern))
        
        files = [f for f in files if f.is_file()]
        logger.debug(f"Found {len(files)} files matching '{pattern}' in {path}")
        
        return files
    
    @staticmethod
    def saveJson(data: Any, filePath: Union[str, Path], indent: int = 4):
        """
        Save data as JSON file
        
        Args:
            data: Data to save
            filePath: Output file path
            indent: JSON indentation
        """
        path = Path(filePath)
        FileUtils.ensureDir(path.parent)
        
        with open(path, 'w') as f:
            json.dump(data, f, indent=indent)
        
        logger.info(f"Saved JSON file: {path}")
    
    @staticmethod
    def loadJson(filePath: Union[str, Path]) -> Any:
        """
        Load JSON file
        
        Args:
            filePath: File path
            
        Returns:
            Loaded data
        """
        path = Path(filePath)
        
        if not path.exists():
            raise FileNotFoundError(f"JSON file not found: {path}")
        
        with open(path, 'r') as f:
            data = json.load(f)
        
        logger.debug(f"Loaded JSON file: {path}")
        return data
    
    @staticmethod
    def savePickle(data: Any, filePath: Union[str, Path]):
        """
        Save data as pickle file
        
        Args:
            data: Data to save
            filePath: Output file path
        """
        path = Path(filePath)
        FileUtils.ensureDir(path.parent)
        
        with open(path, 'wb') as f:
            pickle.dump(data, f)
        
        logger.info(f"Saved pickle file: {path}")
    
    @staticmethod
    def loadPickle(filePath: Union[str, Path]) -> Any:
        """
        Load pickle file
        
        Args:
            filePath: File path
            
        Returns:
            Loaded data
        """
        path = Path(filePath)
        
        if not path.exists():
            raise FileNotFoundError(f"Pickle file not found: {path}")
        
        with open(path, 'rb') as f:
            data = pickle.load(f)
        
        logger.debug(f"Loaded pickle file: {path}")
        return data
    
    @staticmethod
    def saveCsv(data: pd.DataFrame, filePath: Union[str, Path], **kwargs):
        """
        Save DataFrame as CSV
        
        Args:
            data: DataFrame to save
            filePath: Output file path
            **kwargs: Additional arguments for to_csv()
        """
        path = Path(filePath)
        FileUtils.ensureDir(path.parent)
        
        data.to_csv(path, **kwargs)
        logger.info(f"Saved CSV file: {path}")
    
    @staticmethod
    def loadCsv(filePath: Union[str, Path], **kwargs) -> pd.DataFrame:
        """
        Load CSV file
        
        Args:
            filePath: File path
            **kwargs: Additional arguments for read_csv()
            
        Returns:
            DataFrame
        """
        path = Path(filePath)
        
        if not path.exists():
            raise FileNotFoundError(f"CSV file not found: {path}")
        
        df = pd.read_csv(path, **kwargs)
        logger.debug(f"Loaded CSV file: {path} with shape {df.shape}")
        return df
