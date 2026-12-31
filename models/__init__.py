"""
Models Package
===============
Machine learning and deep learning models for encrypted traffic classification.

This package provides:

1. Deep Learning Architectures (models.architectures):
   - CNN models (CNN1D, CNN2D, ResidualCNN, DilatedCNN)
   - LSTM models (BiLSTM, StackedLSTM, GRU, LSTMWithAttention)
   - Attention models (MultiHeadAttention, Transformer, SelfAttention)
   - Hybrid models (CNNBiLSTMAttention, CNNTransformer, ParallelHybrid)
   - Autoencoder models (VAE, ConvAutoencoder, AnomalyAutoencoder)

2. Ensemble Models (models.ensemble):
   - Random Forest variants
   - Gradient Boosting variants
   - XGBoost, LightGBM, CatBoost
   - Voting and Stacking ensembles

Usage:
    from models import (
        ArchitectureService,
        EnsembleService,
        CNNBiLSTMAttention,
        XGBoostClassifier
    )
    
    # Deep learning
    arch_service = ArchitectureService()
    dl_model = arch_service.create("cnn_bilstm_attention", inputDim=100, outputDim=5)
    
    # Ensemble
    ensemble_service = EnsembleService()
    ml_model = ensemble_service.create("xgboost", nEstimators=100)
"""

# Deep Learning Architectures
from .architectures import (
    # Base
    ModelConfig,
    ModelInfo,
    BaseModel,
    BaseTorchModel,
    
    # CNN
    CNNConfig,
    CNN1D,
    CNN2D,
    ResidualCNN,
    DilatedCNN,
    
    # LSTM
    LSTMConfig,
    BiLSTM,
    StackedLSTM,
    GRUModel,
    LSTMWithAttention,
    
    # Attention
    AttentionConfig,
    MultiHeadAttention,
    TransformerEncoder,
    SelfAttentionClassifier,
    CrossAttention,
    
    # Hybrid
    HybridConfig,
    CNNBiLSTMAttention,
    CNNTransformer,
    ParallelHybrid,
    StackedHybrid,
    
    # Autoencoder
    AutoencoderConfig,
    VanillaAutoencoder,
    VariationalAutoencoder,
    ConvAutoencoder,
    AnomalyAutoencoder,
    
    # Architecture Service
    ArchitectureFactory,
    ArchitectureComparison,
    ModelBuilder,
    ArchitecturePipeline,
    ArchitectureService
)

# Ensemble Models
from .ensemble import (
    # Base
    EnsembleConfig,
    EnsembleResult,
    BaseEnsembleModel,
    
    # Random Forest
    RandomForestConfig,
    RandomForestClassifier,
    ExtraTreesClassifier,
    BalancedRandomForest,
    
    # Gradient Boosting
    GradientBoostingConfig,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    AdaBoostClassifier,
    
    # XGBoost
    XGBoostConfig,
    XGBoostClassifier,
    XGBoostRFClassifier,
    
    # LightGBM
    LightGBMConfig,
    LightGBMClassifier,
    LightGBMRFClassifier,
    
    # CatBoost
    CatBoostConfig,
    CatBoostClassifier,
    
    # Ensemble Service
    EnsembleFactory,
    EnsembleComparison,
    EnsembleBuilder,
    EnsemblePipeline,
    VotingEnsemble,
    StackingEnsemble,
    EnsembleService
)


__all__ = [
    # ========== Architectures ==========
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
    
    # Architecture Service
    "ArchitectureFactory",
    "ArchitectureComparison",
    "ModelBuilder",
    "ArchitecturePipeline",
    "ArchitectureService",
    
    # ========== Ensemble ==========
    # Base
    "EnsembleConfig",
    "EnsembleResult",
    "BaseEnsembleModel",
    
    # Random Forest
    "RandomForestConfig",
    "RandomForestClassifier",
    "ExtraTreesClassifier",
    "BalancedRandomForest",
    
    # Gradient Boosting
    "GradientBoostingConfig",
    "GradientBoostingClassifier",
    "HistGradientBoostingClassifier",
    "AdaBoostClassifier",
    
    # XGBoost
    "XGBoostConfig",
    "XGBoostClassifier",
    "XGBoostRFClassifier",
    
    # LightGBM
    "LightGBMConfig",
    "LightGBMClassifier",
    "LightGBMRFClassifier",
    
    # CatBoost
    "CatBoostConfig",
    "CatBoostClassifier",
    
    # Ensemble Service
    "EnsembleFactory",
    "EnsembleComparison",
    "EnsembleBuilder",
    "EnsemblePipeline",
    "VotingEnsemble",
    "StackingEnsemble",
    "EnsembleService"
]
