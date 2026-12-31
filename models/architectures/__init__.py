"""
Model Architectures Package
============================
Deep learning architectures for encrypted traffic classification.

This package provides:
- CNN models for local feature extraction
- LSTM/GRU models for temporal dependencies
- Attention and Transformer models for global context
- Hybrid models combining CNN-BiLSTM-Attention
- Autoencoder models for anomaly detection
- Factory and service layer for architecture management

Usage:
    from encryptedTrafficIDS.models.architectures import (
        ArchitectureService,
        CNNBiLSTMAttention,
        HybridConfig
    )
    
    # Using service
    service = ArchitectureService()
    model = service.create("cnn_bilstm_attention", inputDim=100, outputDim=5)
    
    # Direct instantiation
    config = HybridConfig(inputDim=100, outputDim=5)
    model = CNNBiLSTMAttention(config).build()
"""

# Base model
from .baseModel import (
    ModelConfig,
    ModelInfo,
    BaseModel,
    BaseTorchModel
)

# CNN models
from .cnnModel import (
    CNNConfig,
    CNN1D,
    CNN2D,
    ResidualCNN,
    DilatedCNN
)

# LSTM models
from .lstmModel import (
    LSTMConfig,
    BiLSTM,
    StackedLSTM,
    GRUModel,
    LSTMWithAttention
)

# Attention models
from .attentionModel import (
    AttentionConfig,
    MultiHeadAttention,
    TransformerEncoder,
    SelfAttentionClassifier,
    CrossAttention
)

# Hybrid models
from .hybridModel import (
    HybridConfig,
    CNNBiLSTMAttention,
    CNNTransformer,
    ParallelHybrid,
    StackedHybrid
)

# Autoencoder models
from .autoencoderModel import (
    AutoencoderConfig,
    VanillaAutoencoder,
    VariationalAutoencoder,
    ConvAutoencoder,
    AnomalyAutoencoder
)

# Architecture service
from .architectureService import (
    ArchitectureFactory,
    ArchitectureComparison,
    ModelBuilder,
    ArchitecturePipeline,
    InteractiveCLI,
    ArchitectureService
)


__all__ = [
    # Base
    "ModelConfig",
    "ModelInfo",
    "BaseModel",
    "BaseTorchModel",
    
    # CNN
    "CNNConfig",
    "CNN1D",
    "CNN2D",
    "ResidualCNN",
    "DilatedCNN",
    
    # LSTM
    "LSTMConfig",
    "BiLSTM",
    "StackedLSTM",
    "GRUModel",
    "LSTMWithAttention",
    
    # Attention
    "AttentionConfig",
    "MultiHeadAttention",
    "TransformerEncoder",
    "SelfAttentionClassifier",
    "CrossAttention",
    
    # Hybrid
    "HybridConfig",
    "CNNBiLSTMAttention",
    "CNNTransformer",
    "ParallelHybrid",
    "StackedHybrid",
    
    # Autoencoder
    "AutoencoderConfig",
    "VanillaAutoencoder",
    "VariationalAutoencoder",
    "ConvAutoencoder",
    "AnomalyAutoencoder",
    
    # Service
    "ArchitectureFactory",
    "ArchitectureComparison",
    "ModelBuilder",
    "ArchitecturePipeline",
    "InteractiveCLI",
    "ArchitectureService"
]
