"""
Logger Setup Module
Configures centralized logging for the entire application
"""

import logging
import sys
from pathlib import Path
from typing import Optional
from logging.handlers import RotatingFileHandler
from datetime import datetime


class LoggerSetup:
    """
    Enterprise-level logging configuration
    """
    
    def __init__(self, logDir: Optional[Path] = None, logLevel: str = "INFO"):
        """
        Initialize logger setup
        
        Args:
            logDir: Directory for log files
            logLevel: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        """
        self.logDir = logDir or self._getDefaultLogDir()
        self.logLevel = getattr(logging, logLevel.upper())
        self._ensureLogDirectories()
        
    def _getDefaultLogDir(self) -> Path:
        """Get default log directory"""
        currentDir = Path(__file__).resolve().parent
        return currentDir.parent / "logs"
    
    def _ensureLogDirectories(self):
        """Create log directories if they don't exist"""
        subdirs = ["training", "inference", "api", "system"]
        
        self.logDir.mkdir(parents=True, exist_ok=True)
        
        for subdir in subdirs:
            (self.logDir / subdir).mkdir(exist_ok=True)
    
    def setupLogger(
        self,
        name: str,
        logFile: Optional[str] = None,
        logSubdir: Optional[str] = None,
        level: Optional[str] = None,
        format: Optional[str] = None,
        addConsoleHandler: bool = True
    ) -> logging.Logger:
        """
        Setup a logger with file and console handlers
        
        Args:
            name: Logger name
            logFile: Optional specific log file name
            logSubdir: Subdirectory within logs (e.g., 'training', 'inference')
            level: Logging level (overrides default)
            format: Custom log format
            addConsoleHandler: Whether to add console output
            
        Returns:
            Configured logger instance
        """
        logger = logging.getLogger(name)
        logger.setLevel(level or self.logLevel)
        logger.handlers.clear()  # Remove existing handlers
        
        # Define log format
        if format is None:
            format = (
                '%(asctime)s - %(name)s - %(levelname)s - '
                '%(filename)s:%(lineno)d - %(funcName)s() - %(message)s'
            )
        
        formatter = logging.Formatter(format, datefmt='%Y-%m-%d %H:%M:%S')
        
        # File handler with rotation
        if logFile:
            if logSubdir:
                logPath = self.logDir / logSubdir / logFile
            else:
                logPath = self.logDir / logFile
        else:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            logFileName = f"{name}_{timestamp}.log"
            
            if logSubdir:
                logPath = self.logDir / logSubdir / logFileName
            else:
                logPath = self.logDir / logFileName
        
        fileHandler = RotatingFileHandler(
            logPath,
            maxBytes=10 * 1024 * 1024,  # 10 MB
            backupCount=5,
            encoding='utf-8'
        )
        fileHandler.setLevel(level or self.logLevel)
        fileHandler.setFormatter(formatter)
        logger.addHandler(fileHandler)
        
        # Console handler
        if addConsoleHandler:
            consoleHandler = logging.StreamHandler(sys.stdout)
            consoleHandler.setLevel(level or self.logLevel)
            consoleHandler.setFormatter(formatter)
            logger.addHandler(consoleHandler)
        
        logger.info(f"Logger '{name}' initialized - Log file: {logPath}")
        
        return logger
    
    def getLogger(
        self,
        name: str,
        logSubdir: Optional[str] = None,
        level: Optional[str] = None
    ) -> logging.Logger:
        """
        Get or create a logger
        
        Args:
            name: Logger name
            logSubdir: Optional subdirectory for logs
            level: Optional logging level
            
        Returns:
            Logger instance
        """
        logger = logging.getLogger(name)
        
        if not logger.handlers:
            return self.setupLogger(name, logSubdir=logSubdir, level=level)
        
        return logger
    
    def setGlobalLogLevel(self, level: str):
        """
        Set log level for all existing loggers
        
        Args:
            level: New log level
        """
        self.logLevel = getattr(logging, level.upper())
        
        for logger in logging.Logger.manager.loggerDict.values():
            if isinstance(logger, logging.Logger):
                logger.setLevel(self.logLevel)
    
    @staticmethod
    def disableLibraryLoggers(libraries: list = None):
        """
        Disable or reduce verbosity of noisy library loggers
        
        Args:
            libraries: List of library names to silence
        """
        if libraries is None:
            libraries = [
                'matplotlib', 
                'PIL', 
                'urllib3', 
                'requests',
                'tensorflow',
                'torch'
            ]
        
        for lib in libraries:
            logging.getLogger(lib).setLevel(logging.WARNING)


# Singleton instance
_loggerSetupInstance: Optional[LoggerSetup] = None


def getLoggerSetup(logDir: Optional[Path] = None, logLevel: str = "INFO") -> LoggerSetup:
    """
    Get singleton instance of LoggerSetup
    
    Args:
        logDir: Optional log directory
        logLevel: Optional log level
        
    Returns:
        LoggerSetup instance
    """
    global _loggerSetupInstance
    
    if _loggerSetupInstance is None:
        _loggerSetupInstance = LoggerSetup(logDir, logLevel)
    
    return _loggerSetupInstance


def setupModuleLogger(moduleName: str, logSubdir: Optional[str] = None) -> logging.Logger:
    """
    Convenience function to setup logger for a module
    
    Args:
        moduleName: Name of the module
        logSubdir: Optional subdirectory within logs
        
    Returns:
        Configured logger
    """
    loggerSetup = getLoggerSetup()
    return loggerSetup.setupLogger(moduleName, logSubdir=logSubdir)
