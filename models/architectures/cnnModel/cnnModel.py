"""
CNN Model Architecture Module
==============================
Convolutional Neural Network architectures for traffic classification.
"""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from dataclasses import dataclass, field

from ..baseModel import BaseTorchModel, ModelConfig, ModelInfo


@dataclass
class CNNConfig(ModelConfig):
    """Configuration for CNN architecture."""
    
    inputChannels: int = 1
    sequenceLength: int = 100
    convFilters: List[int] = field(default_factory=lambda: [32, 64, 128])
    kernelSizes: List[int] = field(default_factory=lambda: [3, 3, 3])
    poolSizes: List[int] = field(default_factory=lambda: [2, 2, 2])
    fcDims: List[int] = field(default_factory=lambda: [256, 128])
    useBatchNorm: bool = True
    useGlobalPooling: bool = True


class CNN1D(BaseTorchModel):
    """
    1D Convolutional Neural Network for sequence classification.
    
    Suitable for network traffic feature sequences.
    """
    
    def __init__(self, config: Optional[CNNConfig] = None):
        """
        Initialize 1D CNN.
        
        Args:
            config: CNN configuration
        """
        super().__init__(config or CNNConfig())
        
    def build(self) -> "CNN1D":
        """Build the 1D CNN architecture."""
        import torch
        import torch.nn as nn
        
        config = self.config
        layers = []
        
        inChannels = config.inputChannels
        
        # Convolutional blocks
        for i, (filters, kernel, pool) in enumerate(zip(
            config.convFilters,
            config.kernelSizes,
            config.poolSizes
        )):
            # Conv layer
            layers.append(nn.Conv1d(inChannels, filters, kernel, padding=kernel // 2))
            
            # Batch normalization
            if config.useBatchNorm:
                layers.append(nn.BatchNorm1d(filters))
                
            # Activation
            if config.activation == "relu":
                layers.append(nn.ReLU())
            elif config.activation == "leaky_relu":
                layers.append(nn.LeakyReLU(0.1))
            elif config.activation == "gelu":
                layers.append(nn.GELU())
            else:
                layers.append(nn.ReLU())
                
            # Pooling
            if pool > 1:
                layers.append(nn.MaxPool1d(pool))
                
            # Dropout
            if config.dropout > 0:
                layers.append(nn.Dropout(config.dropout))
                
            inChannels = filters
            
        # Global average pooling or flatten
        if config.useGlobalPooling:
            layers.append(nn.AdaptiveAvgPool1d(1))
            layers.append(nn.Flatten())
            flatDim = config.convFilters[-1]
        else:
            layers.append(nn.Flatten())
            # Calculate flatten dimension
            seqLen = config.sequenceLength
            for pool in config.poolSizes:
                seqLen = seqLen // pool
            flatDim = config.convFilters[-1] * max(1, seqLen)
            
        # Fully connected layers
        for fcDim in config.fcDims:
            layers.append(nn.Linear(flatDim, fcDim))
            
            if config.useBatchNorm:
                layers.append(nn.BatchNorm1d(fcDim))
                
            if config.activation == "relu":
                layers.append(nn.ReLU())
            elif config.activation == "leaky_relu":
                layers.append(nn.LeakyReLU(0.1))
            else:
                layers.append(nn.ReLU())
                
            if config.dropout > 0:
                layers.append(nn.Dropout(config.dropout))
                
            flatDim = fcDim
            
        # Output layer
        layers.append(nn.Linear(flatDim, config.outputDim))
        
        self._model = nn.Sequential(*layers)
        self._isBuilt = True
        
        return self
    
    def forward(self, x: Any) -> Any:
        """
        Forward pass.
        
        Args:
            x: Input tensor [batch, channels, sequence]
            
        Returns:
            Output tensor [batch, classes]
        """
        if self._model is None:
            self.build()
        return self._model(x)
    
    def getName(self) -> str:
        return "CNN1D"


class CNN2D(BaseTorchModel):
    """
    2D Convolutional Neural Network for image-like representations.
    
    Useful for traffic data reshaped as 2D matrices.
    """
    
    def __init__(self, config: Optional[CNNConfig] = None):
        """
        Initialize 2D CNN.
        
        Args:
            config: CNN configuration
        """
        super().__init__(config or CNNConfig())
        
    def build(self) -> "CNN2D":
        """Build the 2D CNN architecture."""
        import torch
        import torch.nn as nn
        
        config = self.config
        layers = []
        
        inChannels = config.inputChannels
        
        # Convolutional blocks
        for i, (filters, kernel, pool) in enumerate(zip(
            config.convFilters,
            config.kernelSizes,
            config.poolSizes
        )):
            layers.append(nn.Conv2d(inChannels, filters, kernel, padding=kernel // 2))
            
            if config.useBatchNorm:
                layers.append(nn.BatchNorm2d(filters))
                
            if config.activation == "relu":
                layers.append(nn.ReLU())
            else:
                layers.append(nn.ReLU())
                
            if pool > 1:
                layers.append(nn.MaxPool2d(pool))
                
            if config.dropout > 0:
                layers.append(nn.Dropout2d(config.dropout))
                
            inChannels = filters
            
        # Global pooling and flatten
        if config.useGlobalPooling:
            layers.append(nn.AdaptiveAvgPool2d(1))
            layers.append(nn.Flatten())
            flatDim = config.convFilters[-1]
        else:
            layers.append(nn.Flatten())
            flatDim = config.convFilters[-1] * 4  # Approximate
            
        # FC layers
        for fcDim in config.fcDims:
            layers.append(nn.Linear(flatDim, fcDim))
            layers.append(nn.ReLU())
            if config.dropout > 0:
                layers.append(nn.Dropout(config.dropout))
            flatDim = fcDim
            
        layers.append(nn.Linear(flatDim, config.outputDim))
        
        self._model = nn.Sequential(*layers)
        self._isBuilt = True
        
        return self
    
    def forward(self, x: Any) -> Any:
        """Forward pass for 2D CNN."""
        if self._model is None:
            self.build()
        return self._model(x)
    
    def getName(self) -> str:
        return "CNN2D"


class ResidualCNN(BaseTorchModel):
    """
    Residual CNN with skip connections.
    
    Enables training of deeper networks.
    """
    
    def __init__(self, config: Optional[CNNConfig] = None):
        """
        Initialize Residual CNN.
        
        Args:
            config: CNN configuration
        """
        super().__init__(config or CNNConfig())
        
    def build(self) -> "ResidualCNN":
        """Build the Residual CNN architecture."""
        import torch
        import torch.nn as nn
        
        config = self.config
        
        class ResidualBlock(nn.Module):
            """Residual block with skip connection."""
            
            def __init__(self, inChannels, outChannels, kernel=3, stride=1, downsample=None):
                super().__init__()
                self.conv1 = nn.Conv1d(inChannels, outChannels, kernel, stride, padding=kernel // 2)
                self.bn1 = nn.BatchNorm1d(outChannels)
                self.conv2 = nn.Conv1d(outChannels, outChannels, kernel, padding=kernel // 2)
                self.bn2 = nn.BatchNorm1d(outChannels)
                self.relu = nn.ReLU()
                self.downsample = downsample
                
            def forward(self, x):
                identity = x
                
                out = self.conv1(x)
                out = self.bn1(out)
                out = self.relu(out)
                
                out = self.conv2(out)
                out = self.bn2(out)
                
                if self.downsample is not None:
                    identity = self.downsample(x)
                    
                out += identity
                out = self.relu(out)
                
                return out
        
        class ResNet1D(nn.Module):
            """1D ResNet."""
            
            def __init__(self, config):
                super().__init__()
                
                # Initial conv
                self.conv1 = nn.Conv1d(config.inputChannels, 64, 7, stride=2, padding=3)
                self.bn1 = nn.BatchNorm1d(64)
                self.relu = nn.ReLU()
                self.maxpool = nn.MaxPool1d(3, stride=2, padding=1)
                
                # Residual layers
                self.layer1 = self._makeLayer(64, 64, 2)
                self.layer2 = self._makeLayer(64, 128, 2, stride=2)
                self.layer3 = self._makeLayer(128, 256, 2, stride=2)
                
                # Global pooling and FC
                self.avgpool = nn.AdaptiveAvgPool1d(1)
                self.fc = nn.Linear(256, config.outputDim)
                
            def _makeLayer(self, inChannels, outChannels, blocks, stride=1):
                downsample = None
                if stride != 1 or inChannels != outChannels:
                    downsample = nn.Sequential(
                        nn.Conv1d(inChannels, outChannels, 1, stride),
                        nn.BatchNorm1d(outChannels)
                    )
                    
                layers = [ResidualBlock(inChannels, outChannels, stride=stride, downsample=downsample)]
                
                for _ in range(1, blocks):
                    layers.append(ResidualBlock(outChannels, outChannels))
                    
                return nn.Sequential(*layers)
            
            def forward(self, x):
                x = self.conv1(x)
                x = self.bn1(x)
                x = self.relu(x)
                x = self.maxpool(x)
                
                x = self.layer1(x)
                x = self.layer2(x)
                x = self.layer3(x)
                
                x = self.avgpool(x)
                x = x.flatten(1)
                x = self.fc(x)
                
                return x
        
        self._model = ResNet1D(config)
        self._isBuilt = True
        
        return self
    
    def forward(self, x: Any) -> Any:
        """Forward pass for Residual CNN."""
        if self._model is None:
            self.build()
        return self._model(x)
    
    def getName(self) -> str:
        return "ResidualCNN"


class DilatedCNN(BaseTorchModel):
    """
    Dilated CNN for capturing long-range dependencies.
    
    Uses dilated convolutions to increase receptive field.
    """
    
    def __init__(self, config: Optional[CNNConfig] = None):
        """
        Initialize Dilated CNN.
        
        Args:
            config: CNN configuration
        """
        super().__init__(config or CNNConfig())
        
    def build(self) -> "DilatedCNN":
        """Build the Dilated CNN architecture."""
        import torch
        import torch.nn as nn
        
        config = self.config
        
        class DilatedBlock(nn.Module):
            """Dilated convolution block."""
            
            def __init__(self, inChannels, outChannels, kernel=3, dilation=1):
                super().__init__()
                padding = (kernel - 1) * dilation // 2
                self.conv = nn.Conv1d(inChannels, outChannels, kernel, 
                                      padding=padding, dilation=dilation)
                self.bn = nn.BatchNorm1d(outChannels)
                self.relu = nn.ReLU()
                
            def forward(self, x):
                return self.relu(self.bn(self.conv(x)))
        
        class DilatedCNNNet(nn.Module):
            """Dilated CNN network."""
            
            def __init__(self, config):
                super().__init__()
                
                layers = []
                inChannels = config.inputChannels
                
                # Dilated conv blocks with increasing dilation
                dilations = [1, 2, 4, 8, 16]
                for i, (filters, dilation) in enumerate(zip(config.convFilters, dilations)):
                    layers.append(DilatedBlock(inChannels, filters, dilation=dilation))
                    if config.dropout > 0:
                        layers.append(nn.Dropout(config.dropout))
                    inChannels = filters
                    
                    if i >= len(config.convFilters) - 1:
                        break
                        
                self.conv_layers = nn.Sequential(*layers)
                
                # Global pooling and output
                self.global_pool = nn.AdaptiveAvgPool1d(1)
                self.fc = nn.Linear(inChannels, config.outputDim)
                
            def forward(self, x):
                x = self.conv_layers(x)
                x = self.global_pool(x)
                x = x.flatten(1)
                x = self.fc(x)
                return x
        
        self._model = DilatedCNNNet(config)
        self._isBuilt = True
        
        return self
    
    def forward(self, x: Any) -> Any:
        """Forward pass for Dilated CNN."""
        if self._model is None:
            self.build()
        return self._model(x)
    
    def getName(self) -> str:
        return "DilatedCNN"
