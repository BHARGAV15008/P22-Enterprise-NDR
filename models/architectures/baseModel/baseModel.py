"""
Base Model Architecture Module
===============================
Abstract base classes for model architectures.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
from dataclasses import dataclass, field


@dataclass
class ModelConfig:
    """Configuration for model architecture."""
    
    inputDim: int = 100
    outputDim: int = 2
    hiddenDims: List[int] = field(default_factory=lambda: [128, 64])
    dropout: float = 0.3
    batchNorm: bool = True
    activation: str = "relu"
    outputActivation: str = "softmax"
    useResidual: bool = False
    l2Regularization: float = 0.0001
    randomSeed: int = 42


@dataclass
class ModelInfo:
    """Information about a model."""
    
    name: str
    architecture: str
    totalParams: int
    trainableParams: int
    inputShape: Tuple
    outputShape: Tuple
    metadata: Dict[str, Any] = field(default_factory=dict)


class BaseModel(ABC):
    """
    Abstract base class for all model architectures.
    
    All deep learning models inherit from this class.
    """
    
    def __init__(self, config: Optional[ModelConfig] = None):
        """
        Initialize base model.
        
        Args:
            config: Model configuration
        """
        self.config = config or ModelConfig()
        self._model = None
        self._isBuilt = False
        
    @abstractmethod
    def build(self) -> "BaseModel":
        """
        Build the model architecture.
        
        Returns:
            Self for chaining
        """
        pass
    
    @abstractmethod
    def forward(self, x: Any) -> Any:
        """
        Forward pass.
        
        Args:
            x: Input tensor
            
        Returns:
            Output tensor
        """
        pass
    
    def getModel(self) -> Any:
        """Get the underlying model."""
        if not self._isBuilt:
            self.build()
        return self._model
    
    @abstractmethod
    def getModelInfo(self) -> ModelInfo:
        """
        Get model information.
        
        Returns:
            ModelInfo object
        """
        pass
    
    @abstractmethod
    def getName(self) -> str:
        """Get model name."""
        pass
    
    def summary(self) -> str:
        """Get model summary string."""
        info = self.getModelInfo()
        return (
            f"Model: {info.name}\n"
            f"Architecture: {info.architecture}\n"
            f"Total Parameters: {info.totalParams:,}\n"
            f"Trainable Parameters: {info.trainableParams:,}\n"
            f"Input Shape: {info.inputShape}\n"
            f"Output Shape: {info.outputShape}"
        )
    
    def save(self, path: str) -> None:
        """
        Save model weights.
        
        Args:
            path: Path to save weights
        """
        raise NotImplementedError("Subclass must implement save()")
    
    def load(self, path: str) -> "BaseModel":
        """
        Load model weights.
        
        Args:
            path: Path to load weights from
            
        Returns:
            Self for chaining
        """
        raise NotImplementedError("Subclass must implement load()")


class BaseTorchModel(BaseModel):
    """Base class for PyTorch models."""
    
    def __init__(self, config: Optional[ModelConfig] = None):
        super().__init__(config)
        self._device = None
        
    def to(self, device: str) -> "BaseTorchModel":
        """
        Move model to device.
        
        Args:
            device: Device string ("cpu", "cuda", "mps")
            
        Returns:
            Self for chaining
        """
        import torch
        
        self._device = torch.device(device)
        if self._model is not None:
            self._model.to(self._device)
        return self
    
    def train(self) -> "BaseTorchModel":
        """Set model to training mode."""
        if self._model is not None:
            self._model.train()
        return self
    
    def eval(self) -> "BaseTorchModel":
        """Set model to evaluation mode."""
        if self._model is not None:
            self._model.eval()
        return self
    
    def parameters(self):
        """Get model parameters."""
        if self._model is not None:
            return self._model.parameters()
        return []
    
    def getModelInfo(self) -> ModelInfo:
        """Get PyTorch model information."""
        if self._model is None:
            return ModelInfo(
                name=self.getName(),
                architecture="Not built",
                totalParams=0,
                trainableParams=0,
                inputShape=(self.config.inputDim,),
                outputShape=(self.config.outputDim,)
            )
            
        totalParams = sum(p.numel() for p in self._model.parameters())
        trainableParams = sum(p.numel() for p in self._model.parameters() if p.requires_grad)
        
        return ModelInfo(
            name=self.getName(),
            architecture=str(type(self._model).__name__),
            totalParams=totalParams,
            trainableParams=trainableParams,
            inputShape=(self.config.inputDim,),
            outputShape=(self.config.outputDim,)
        )
    
    def save(self, path: str) -> None:
        """Save PyTorch model."""
        import torch
        
        if self._model is not None:
            torch.save(self._model.state_dict(), path)
    
    def load(self, path: str) -> "BaseTorchModel":
        """Load PyTorch model."""
        import torch
        
        if self._model is not None:
            self._model.load_state_dict(torch.load(path, map_location=self._device))
        return self
