"""
Configuration Loader Module
Handles loading and validation of YAML configuration files
"""

import yaml
import os
from pathlib import Path
from typing import Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


class ConfigLoader:
    """
    Enterprise-level configuration loader with validation and caching
    """
    
    def __init__(self, configBasePath: Optional[Path] = None):
        """
        Initialize the configuration loader
        
        Args:
            configBasePath: Base path for configuration files
        """
        self.configBasePath = configBasePath or self._getDefaultConfigPath()
        self._configCache: Dict[str, Dict[str, Any]] = {}
        
    def _getDefaultConfigPath(self) -> Path:
        """Get default configuration path"""
        currentDir = Path(__file__).resolve().parent
        return currentDir.parent / "configs"
    
    def loadConfig(self, configName: str, configType: str = "") -> Dict[str, Any]:
        """
        Load configuration from YAML file with caching
        
        Args:
            configName: Name of the configuration file (without .yaml extension)
            configType: Type/category of config (e.g., 'dataConfigs', 'modelConfigs')
            
        Returns:
            Configuration dictionary
        """
        cacheKey = f"{configType}/{configName}" if configType else configName
        
        # Check cache first
        if cacheKey in self._configCache:
            logger.debug(f"Loading config from cache: {cacheKey}")
            return self._configCache[cacheKey]
        
        # Construct file path
        if configType:
            configPath = self.configBasePath / configType / f"{configName}.yaml"
        else:
            configPath = self.configBasePath / f"{configName}.yaml"
        
        # Load from file
        config = self._loadYamlFile(configPath)
        
        # Cache and return
        self._configCache[cacheKey] = config
        logger.info(f"Loaded configuration: {cacheKey}")
        return config
    
    def _loadYamlFile(self, filePath: Path) -> Dict[str, Any]:
        """
        Load YAML file with error handling
        
        Args:
            filePath: Path to YAML file
            
        Returns:
            Parsed configuration dictionary
        """
        if not filePath.exists():
            raise FileNotFoundError(f"Configuration file not found: {filePath}")
        
        try:
            with open(filePath, 'r') as f:
                config = yaml.safe_load(f)
                
            if config is None:
                raise ValueError(f"Empty configuration file: {filePath}")
                
            return config
            
        except yaml.YAMLError as e:
            raise ValueError(f"Invalid YAML in {filePath}: {str(e)}")
        except Exception as e:
            raise RuntimeError(f"Error loading config {filePath}: {str(e)}")
    
    def getConfig(self, configType: str, configName: str, section: Optional[str] = None) -> Any:
        """
        Get specific configuration with optional section access
        
        Args:
            configType: Type of config (e.g., 'dataConfigs')
            configName: Name of config file
            section: Optional section within config
            
        Returns:
            Configuration value or dictionary
        """
        config = self.loadConfig(configName, configType)
        
        if section:
            if section not in config:
                raise KeyError(f"Section '{section}' not found in {configType}/{configName}")
            return config[section]
        
        return config
    
    def validateConfig(self, config: Dict[str, Any], requiredKeys: list) -> bool:
        """
        Validate that configuration contains required keys
        
        Args:
            config: Configuration dictionary
            requiredKeys: List of required key names
            
        Returns:
            True if valid, raises ValueError otherwise
        """
        missingKeys = [key for key in requiredKeys if key not in config]
        
        if missingKeys:
            raise ValueError(f"Missing required configuration keys: {missingKeys}")
        
        return True
    
    def clearCache(self):
        """Clear the configuration cache"""
        self._configCache.clear()
        logger.info("Configuration cache cleared")
    
    def reloadConfig(self, configName: str, configType: str = "") -> Dict[str, Any]:
        """
        Force reload of configuration from file
        
        Args:
            configName: Name of configuration
            configType: Type/category of config
            
        Returns:
            Reloaded configuration
        """
        cacheKey = f"{configType}/{configName}" if configType else configName
        
        if cacheKey in self._configCache:
            del self._configCache[cacheKey]
        
        return self.loadConfig(configName, configType)


# Singleton instance
_configLoaderInstance: Optional[ConfigLoader] = None


def getConfigLoader(configBasePath: Optional[Path] = None) -> ConfigLoader:
    """
    Get singleton instance of ConfigLoader
    
    Args:
        configBasePath: Optional base path for configs
        
    Returns:
        ConfigLoader instance
    """
    global _configLoaderInstance
    
    if _configLoaderInstance is None:
        _configLoaderInstance = ConfigLoader(configBasePath)
    
    return _configLoaderInstance
