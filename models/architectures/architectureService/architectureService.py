"""
Architecture Service Module
============================
Factory, Pipeline, and CLI for model architecture management.
"""

from typing import Any, Dict, List, Optional, Tuple, Type, Union
import logging
from dataclasses import dataclass, field
from pathlib import Path

from ..baseModel import BaseModel, BaseTorchModel, ModelConfig, ModelInfo
from ..cnnModel import CNN1D, CNN2D, ResidualCNN, DilatedCNN, CNNConfig
from ..lstmModel import BiLSTM, StackedLSTM, GRUModel, LSTMWithAttention, LSTMConfig
from ..attentionModel import (
    MultiHeadAttention, TransformerEncoder, SelfAttentionClassifier, 
    CrossAttention, AttentionConfig
)
from ..hybridModel import (
    CNNBiLSTMAttention, CNNTransformer, ParallelHybrid, StackedHybrid, HybridConfig
)
from ..autoencoderModel import (
    VanillaAutoencoder, VariationalAutoencoder, ConvAutoencoder, 
    AnomalyAutoencoder, AutoencoderConfig
)


logger = logging.getLogger(__name__)


class ArchitectureFactory:
    """
    Factory for creating model architectures.
    
    Provides centralized access to all available architectures.
    """
    
    _registry: Dict[str, Tuple[Type[BaseModel], Type[ModelConfig]]] = {
        # CNN models
        "cnn1d": (CNN1D, CNNConfig),
        "cnn2d": (CNN2D, CNNConfig),
        "residual_cnn": (ResidualCNN, CNNConfig),
        "dilated_cnn": (DilatedCNN, CNNConfig),
        
        # LSTM models
        "bilstm": (BiLSTM, LSTMConfig),
        "stacked_lstm": (StackedLSTM, LSTMConfig),
        "gru": (GRUModel, LSTMConfig),
        "lstm_attention": (LSTMWithAttention, LSTMConfig),
        
        # Attention models
        "multi_head_attention": (MultiHeadAttention, AttentionConfig),
        "transformer": (TransformerEncoder, AttentionConfig),
        "self_attention": (SelfAttentionClassifier, AttentionConfig),
        "cross_attention": (CrossAttention, AttentionConfig),
        
        # Hybrid models
        "cnn_bilstm_attention": (CNNBiLSTMAttention, HybridConfig),
        "cnn_transformer": (CNNTransformer, HybridConfig),
        "parallel_hybrid": (ParallelHybrid, HybridConfig),
        "stacked_hybrid": (StackedHybrid, HybridConfig),
        
        # Autoencoder models
        "autoencoder": (VanillaAutoencoder, AutoencoderConfig),
        "vae": (VariationalAutoencoder, AutoencoderConfig),
        "conv_autoencoder": (ConvAutoencoder, AutoencoderConfig),
        "anomaly_autoencoder": (AnomalyAutoencoder, AutoencoderConfig),
    }
    
    @classmethod
    def create(
        cls,
        architectureName: str,
        config: Optional[ModelConfig] = None,
        **kwargs
    ) -> BaseModel:
        """
        Create a model architecture by name.
        
        Args:
            architectureName: Name of the architecture
            config: Optional configuration object
            **kwargs: Configuration parameters if config not provided
            
        Returns:
            Initialized model instance
        """
        architectureName = architectureName.lower().replace("-", "_")
        
        if architectureName not in cls._registry:
            available = ", ".join(cls._registry.keys())
            raise ValueError(
                f"Unknown architecture: {architectureName}. "
                f"Available: {available}"
            )
        
        modelClass, configClass = cls._registry[architectureName]
        
        if config is None:
            config = configClass(**kwargs)
            
        model = modelClass(config)
        logger.info(f"Created architecture: {architectureName}")
        
        return model
    
    @classmethod
    def register(
        cls,
        name: str,
        modelClass: Type[BaseModel],
        configClass: Type[ModelConfig]
    ) -> None:
        """
        Register a new architecture.
        
        Args:
            name: Architecture name
            modelClass: Model class
            configClass: Config class
        """
        cls._registry[name.lower()] = (modelClass, configClass)
        logger.info(f"Registered architecture: {name}")
    
    @classmethod
    def listArchitectures(cls) -> List[str]:
        """Get list of available architectures."""
        return list(cls._registry.keys())
    
    @classmethod
    def getArchitectureInfo(cls, name: str) -> Dict[str, Any]:
        """
        Get information about an architecture.
        
        Args:
            name: Architecture name
            
        Returns:
            Architecture information
        """
        name = name.lower().replace("-", "_")
        
        if name not in cls._registry:
            raise ValueError(f"Unknown architecture: {name}")
            
        modelClass, configClass = cls._registry[name]
        
        # Get category
        if "cnn" in name and "lstm" not in name and "transformer" not in name:
            category = "CNN"
        elif "lstm" in name or "gru" in name:
            category = "LSTM"
        elif "attention" in name or "transformer" in name:
            category = "Attention"
        elif "hybrid" in name or ("cnn" in name and "lstm" in name):
            category = "Hybrid"
        elif "autoencoder" in name or "vae" in name:
            category = "Autoencoder"
        else:
            category = "Other"
            
        return {
            "name": name,
            "category": category,
            "modelClass": modelClass.__name__,
            "configClass": configClass.__name__,
            "docstring": modelClass.__doc__ or "No description"
        }


@dataclass
class ArchitectureComparison:
    """Result of architecture comparison."""
    
    architectures: List[str]
    results: Dict[str, Dict[str, Any]]
    bestArchitecture: str
    bestMetric: str
    bestValue: float


class ModelBuilder:
    """
    Builder for constructing and configuring models.
    
    Provides fluent interface for model construction.
    """
    
    def __init__(self):
        """Initialize ModelBuilder."""
        self._architectureName: Optional[str] = None
        self._config: Optional[ModelConfig] = None
        self._inputDim: Optional[int] = None
        self._outputDim: Optional[int] = None
        self._hiddenDims: List[int] = []
        self._dropout: float = 0.3
        self._extraParams: Dict[str, Any] = {}
        
    def architecture(self, name: str) -> "ModelBuilder":
        """Set architecture name."""
        self._architectureName = name
        return self
    
    def input(self, dim: int) -> "ModelBuilder":
        """Set input dimension."""
        self._inputDim = dim
        return self
    
    def output(self, dim: int) -> "ModelBuilder":
        """Set output dimension."""
        self._outputDim = dim
        return self
    
    def hidden(self, dims: List[int]) -> "ModelBuilder":
        """Set hidden dimensions."""
        self._hiddenDims = dims
        return self
    
    def dropout(self, rate: float) -> "ModelBuilder":
        """Set dropout rate."""
        self._dropout = rate
        return self
    
    def config(self, config: ModelConfig) -> "ModelBuilder":
        """Set complete configuration."""
        self._config = config
        return self
    
    def param(self, key: str, value: Any) -> "ModelBuilder":
        """Set additional parameter."""
        self._extraParams[key] = value
        return self
    
    def build(self) -> BaseModel:
        """
        Build the model.
        
        Returns:
            Built model instance
        """
        if self._architectureName is None:
            raise ValueError("Architecture name not set")
            
        if self._config is None:
            params = {
                "inputDim": self._inputDim or 100,
                "outputDim": self._outputDim or 2,
                "hiddenDims": self._hiddenDims or [128, 64],
                "dropout": self._dropout,
                **self._extraParams
            }
            model = ArchitectureFactory.create(self._architectureName, **params)
        else:
            model = ArchitectureFactory.create(self._architectureName, self._config)
            
        return model.build()


class ArchitecturePipeline:
    """
    Pipeline for comparing multiple architectures.
    
    Enables systematic architecture selection.
    """
    
    def __init__(
        self,
        architectures: List[str],
        inputDim: int,
        outputDim: int
    ):
        """
        Initialize ArchitecturePipeline.
        
        Args:
            architectures: List of architecture names to compare
            inputDim: Input dimension
            outputDim: Output dimension
        """
        self.architectures = architectures
        self.inputDim = inputDim
        self.outputDim = outputDim
        self._models: Dict[str, BaseModel] = {}
        self._results: Dict[str, Dict[str, Any]] = {}
        
    def buildAll(self) -> "ArchitecturePipeline":
        """Build all architectures."""
        for name in self.architectures:
            try:
                model = ArchitectureFactory.create(
                    name,
                    inputDim=self.inputDim,
                    outputDim=self.outputDim
                )
                self._models[name] = model.build()
                logger.info(f"Built architecture: {name}")
            except Exception as e:
                logger.error(f"Failed to build {name}: {e}")
                
        return self
    
    def getModels(self) -> Dict[str, BaseModel]:
        """Get all built models."""
        return self._models
    
    def summary(self) -> Dict[str, Dict[str, Any]]:
        """
        Get summary of all architectures.
        
        Returns:
            Dictionary with architecture summaries
        """
        summaries = {}
        
        for name, model in self._models.items():
            info = model.getInfo()
            summaries[name] = {
                "name": info.name,
                "totalParams": info.totalParams,
                "trainableParams": info.trainableParams,
                "isBuilt": model._isBuilt
            }
            
        return summaries


class InteractiveCLI:
    """
    Interactive CLI for architecture exploration.
    """
    
    def __init__(self):
        """Initialize CLI."""
        self._currentModel: Optional[BaseModel] = None
        
    def run(self) -> None:
        """Run interactive CLI."""
        print("\n" + "=" * 60)
        print("Architecture Explorer CLI")
        print("=" * 60)
        
        while True:
            print("\nOptions:")
            print("1. List available architectures")
            print("2. Get architecture info")
            print("3. Build architecture")
            print("4. Compare architectures")
            print("5. Exit")
            
            choice = input("\nChoice: ").strip()
            
            if choice == "1":
                self._listArchitectures()
            elif choice == "2":
                self._getArchitectureInfo()
            elif choice == "3":
                self._buildArchitecture()
            elif choice == "4":
                self._compareArchitectures()
            elif choice == "5":
                print("Goodbye!")
                break
            else:
                print("Invalid choice")
                
    def _listArchitectures(self) -> None:
        """List all available architectures."""
        architectures = ArchitectureFactory.listArchitectures()
        
        print("\nAvailable Architectures:")
        print("-" * 40)
        
        categories = {}
        for arch in architectures:
            info = ArchitectureFactory.getArchitectureInfo(arch)
            cat = info["category"]
            if cat not in categories:
                categories[cat] = []
            categories[cat].append(arch)
            
        for cat, archs in categories.items():
            print(f"\n{cat}:")
            for arch in archs:
                print(f"  - {arch}")
                
    def _getArchitectureInfo(self) -> None:
        """Get info about specific architecture."""
        name = input("Architecture name: ").strip()
        
        try:
            info = ArchitectureFactory.getArchitectureInfo(name)
            print(f"\nArchitecture: {info['name']}")
            print(f"Category: {info['category']}")
            print(f"Model Class: {info['modelClass']}")
            print(f"Config Class: {info['configClass']}")
            print(f"Description: {info['docstring'][:200]}...")
        except ValueError as e:
            print(f"Error: {e}")
            
    def _buildArchitecture(self) -> None:
        """Build an architecture."""
        name = input("Architecture name: ").strip()
        inputDim = int(input("Input dimension: "))
        outputDim = int(input("Output dimension: "))
        
        try:
            model = (
                ModelBuilder()
                .architecture(name)
                .input(inputDim)
                .output(outputDim)
                .build()
            )
            
            self._currentModel = model
            info = model.getInfo()
            
            print(f"\nBuilt: {info.name}")
            print(f"Total parameters: {info.totalParams:,}")
            print(f"Trainable parameters: {info.trainableParams:,}")
        except Exception as e:
            print(f"Error: {e}")
            
    def _compareArchitectures(self) -> None:
        """Compare multiple architectures."""
        names = input("Architecture names (comma-separated): ").strip()
        architectures = [n.strip() for n in names.split(",")]
        inputDim = int(input("Input dimension: "))
        outputDim = int(input("Output dimension: "))
        
        pipeline = ArchitecturePipeline(architectures, inputDim, outputDim)
        pipeline.buildAll()
        
        summary = pipeline.summary()
        
        print("\nArchitecture Comparison:")
        print("-" * 60)
        print(f"{'Architecture':<25} {'Parameters':>15} {'Trainable':>15}")
        print("-" * 60)
        
        for name, info in summary.items():
            print(f"{name:<25} {info['totalParams']:>15,} {info['trainableParams']:>15,}")


class ArchitectureService:
    """
    High-level service for architecture management.
    
    Provides unified interface for all architecture operations.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize ArchitectureService.
        
        Args:
            config: Service configuration
        """
        self.config = config or {}
        self.factory = ArchitectureFactory
        self._cache: Dict[str, BaseModel] = {}
        
    def create(
        self,
        architectureName: str,
        inputDim: int,
        outputDim: int,
        **kwargs
    ) -> BaseModel:
        """
        Create a model architecture.
        
        Args:
            architectureName: Name of the architecture
            inputDim: Input dimension
            outputDim: Output dimension
            **kwargs: Additional parameters
            
        Returns:
            Built model instance
        """
        model = self.factory.create(
            architectureName,
            inputDim=inputDim,
            outputDim=outputDim,
            **kwargs
        )
        
        return model.build()
    
    def createFromConfig(
        self,
        architectureName: str,
        config: ModelConfig
    ) -> BaseModel:
        """
        Create model from configuration.
        
        Args:
            architectureName: Name of the architecture
            config: Model configuration
            
        Returns:
            Built model instance
        """
        model = self.factory.create(architectureName, config)
        return model.build()
    
    def builder(self) -> ModelBuilder:
        """Get a new ModelBuilder instance."""
        return ModelBuilder()
    
    def compare(
        self,
        architectures: List[str],
        inputDim: int,
        outputDim: int
    ) -> Dict[str, Dict[str, Any]]:
        """
        Compare multiple architectures.
        
        Args:
            architectures: List of architecture names
            inputDim: Input dimension
            outputDim: Output dimension
            
        Returns:
            Comparison results
        """
        pipeline = ArchitecturePipeline(architectures, inputDim, outputDim)
        pipeline.buildAll()
        return pipeline.summary()
    
    def listAvailable(self) -> List[str]:
        """Get list of available architectures."""
        return self.factory.listArchitectures()
    
    def getInfo(self, architectureName: str) -> Dict[str, Any]:
        """Get architecture information."""
        return self.factory.getArchitectureInfo(architectureName)
    
    def getRecommendation(
        self,
        dataType: str = "sequence",
        taskType: str = "classification",
        complexity: str = "medium"
    ) -> List[str]:
        """
        Get architecture recommendations.
        
        Args:
            dataType: "sequence", "tabular", "image"
            taskType: "classification", "detection", "reconstruction"
            complexity: "low", "medium", "high"
            
        Returns:
            List of recommended architecture names
        """
        recommendations = []
        
        if dataType == "sequence":
            if taskType == "classification":
                if complexity == "low":
                    recommendations = ["bilstm", "gru"]
                elif complexity == "medium":
                    recommendations = ["lstm_attention", "cnn_bilstm_attention"]
                else:
                    recommendations = ["transformer", "stacked_hybrid"]
            elif taskType == "detection":
                recommendations = ["anomaly_autoencoder", "vae"]
        elif dataType == "tabular":
            if taskType == "classification":
                recommendations = ["self_attention", "multi_head_attention"]
            elif taskType == "detection":
                recommendations = ["autoencoder", "anomaly_autoencoder"]
        else:
            recommendations = ["cnn1d", "residual_cnn"]
            
        return recommendations
    
    def cli(self) -> None:
        """Run interactive CLI."""
        cli = InteractiveCLI()
        cli.run()
