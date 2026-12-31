"""
Path Utilities Module
Manages paths for data, models, configs, and outputs
"""

from pathlib import Path
from typing import Optional, Union
import logging

logger = logging.getLogger(__name__)


class PathUtils:
    """
    Enterprise-level path management
    """
    
    def __init__(self, projectRoot: Optional[Path] = None):
        """
        Initialize path utilities
        
        Args:
            projectRoot: Root directory of the project
        """
        self.projectRoot = projectRoot or self._getProjectRoot()
        self._initializePaths()
    
    def _getProjectRoot(self) -> Path:
        """Auto-detect project root"""
        currentFile = Path(__file__).resolve()
        # Go up from utils/ to encryptedTrafficIDS/
        return currentFile.parent.parent
    
    def _initializePaths(self):
        """Initialize all project paths"""
        # Data paths
        self.dataDir = self.projectRoot / "data"
        self.rawDataDir = self.dataDir / "raw"
        self.processedDataDir = self.dataDir / "processed"
        self.interimDataDir = self.dataDir / "interim"
        self.externalDataDir = self.dataDir / "external"
        
        # Model paths
        self.modelRegistryDir = self.projectRoot / "modelRegistry"
        self.savedModelsDir = self.modelRegistryDir / "savedModels"
        self.bestModelsDir = self.modelRegistryDir / "bestModels"
        self.checkpointsDir = self.modelRegistryDir / "checkpoints"
        self.exportedModelsDir = self.modelRegistryDir / "exportedModels"
        
        # Config paths
        self.configsDir = self.projectRoot / "configs"
        self.dataConfigsDir = self.configsDir / "dataConfigs"
        self.modelConfigsDir = self.configsDir / "modelConfigs"
        self.trainingConfigsDir = self.configsDir / "trainingConfigs"
        self.featureConfigsDir = self.configsDir / "featureConfigs"
        self.preprocessingConfigsDir = self.configsDir / "preprocessingConfigs"
        
        # Output paths
        self.outputsDir = self.projectRoot / "outputs"
        self.logsDir = self.projectRoot / "logs"
        self.reportsDir = self.outputsDir / "reports"
        self.visualizationsDir = self.outputsDir / "visualizations"
        
        # Evaluation paths
        self.evaluationDir = self.projectRoot / "evaluation"
        self.metricsDir = self.evaluationDir / "metrics"
        self.reportsEvalDir = self.evaluationDir / "reports"
        
        logger.debug("Path utilities initialized")
    
    def getRawDataPath(self, dataType: str, filename: str) -> Path:
        """
        Get path for raw data file
        
        Args:
            dataType: Type of data ('csv', 'arff', 'pcap', 'live')
            filename: Name of the file
            
        Returns:
            Full file path
        """
        return self.rawDataDir / dataType / filename
    
    def getProcessedDataPath(self, filename: str) -> Path:
        """
        Get path for processed data file
        
        Args:
            filename: Name of the file
            
        Returns:
            Full file path
        """
        return self.processedDataDir / filename
    
    def getModelPath(
        self,
        modelName: str,
        modelType: str = "savedModels",
        version: Optional[str] = None
    ) -> Path:
        """
        Get path for model file
        
        Args:
            modelName: Name of the model
            modelType: Type of model directory ('savedModels', 'bestModels', 'checkpoints')
            version: Optional version identifier
            
        Returns:
            Model file path
        """
        typeMapping = {
            'savedModels': self.savedModelsDir,
            'bestModels': self.bestModelsDir,
            'checkpoints': self.checkpointsDir,
            'exported': self.exportedModelsDir
        }
        
        baseDir = typeMapping.get(modelType, self.savedModelsDir)
        
        if version:
            return baseDir / version / modelName
        return baseDir / modelName
    
    def getConfigPath(self, configType: str, configName: str) -> Path:
        """
        Get path for configuration file
        
        Args:
            configType: Type of config ('data', 'model', 'training', etc.)
            configName: Name of the config file (without extension)
            
        Returns:
            Config file path
        """
        typeMapping = {
            'data': self.dataConfigsDir,
            'model': self.modelConfigsDir,
            'training': self.trainingConfigsDir,
            'feature': self.featureConfigsDir,
            'preprocessing': self.preprocessingConfigsDir
        }
        
        configDir = typeMapping.get(configType, self.configsDir)
        return configDir / f"{configName}.yaml"
    
    def getOutputPath(
        self,
        outputType: str,
        filename: str,
        subdir: Optional[str] = None
    ) -> Path:
        """
        Get path for output file
        
        Args:
            outputType: Type of output ('reports', 'visualizations', 'logs', 'metrics')
            filename: Name of the output file
            subdir: Optional subdirectory
            
        Returns:
            Output file path
        """
        typeMapping = {
            'reports': self.reportsDir,
            'visualizations': self.visualizationsDir,
            'logs': self.logsDir,
            'metrics': self.metricsDir
        }
        
        baseDir = typeMapping.get(outputType, self.outputsDir)
        
        if subdir:
            baseDir = baseDir / subdir
        
        return baseDir / filename
    
    def ensureAllDirectories(self):
        """Create all project directories if they don't exist"""
        directories = [
            # Data
            self.dataDir,
            self.rawDataDir,
            self.processedDataDir,
            self.interimDataDir,
            self.externalDataDir,
            # Raw data subdirectories
            self.rawDataDir / "csv",
            self.rawDataDir / "arff",
            self.rawDataDir / "pcap",
            self.rawDataDir / "live",
            # Models
            self.modelRegistryDir,
            self.savedModelsDir,
            self.bestModelsDir,
            self.checkpointsDir,
            self.exportedModelsDir,
            # Configs
            self.dataConfigsDir,
            self.modelConfigsDir,
            self.trainingConfigsDir,
            self.featureConfigsDir,
            self.preprocessingConfigsDir,
            # Outputs
            self.outputsDir,
            self.logsDir,
            self.reportsDir,
            self.visualizationsDir,
            # Logs subdirectories
            self.logsDir / "training",
            self.logsDir / "inference",
            self.logsDir / "api",
            self.logsDir / "system",
            # Evaluation
            self.evaluationDir,
            self.metricsDir,
            self.reportsEvalDir
        ]
        
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
        
        logger.info("All project directories ensured")
    
    def getRelativePath(self, absolutePath: Union[str, Path]) -> Path:
        """
        Get path relative to project root
        
        Args:
            absolutePath: Absolute path
            
        Returns:
            Relative path
        """
        return Path(absolutePath).relative_to(self.projectRoot)


# Singleton instance
_pathUtilsInstance: Optional[PathUtils] = None


def getPathUtils(projectRoot: Optional[Path] = None) -> PathUtils:
    """
    Get singleton instance of PathUtils
    
    Args:
        projectRoot: Optional project root path
        
    Returns:
        PathUtils instance
    """
    global _pathUtilsInstance
    
    if _pathUtilsInstance is None:
        _pathUtilsInstance = PathUtils(projectRoot)
        _pathUtilsInstance.ensureAllDirectories()
    
    return _pathUtilsInstance
