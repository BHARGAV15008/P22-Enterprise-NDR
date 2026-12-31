"""
Training Package
=================
Training infrastructure for machine learning models.

This package provides:
- Base trainer with callbacks and history
- PyTorch trainer for deep learning models
- Callbacks for monitoring and control
- Training service with factory and pipeline

Usage:
    from training import (
        TrainingService,
        PyTorchTrainer,
        TrainerConfig,
        EarlyStopping,
        ModelCheckpoint
    )
    
    # Using service
    service = TrainingService()
    history = service.quickTrain(
        model,
        trainData=(X_train, y_train),
        validationData=(X_val, y_val),
        epochs=100
    )
    
    # Using pipeline
    pipeline = service.pipeline(model)
    pipeline.withEarlyStopping(patience=10)
    pipeline.withTensorBoard()
    history = pipeline.train(trainData, validationData)
"""

# Base trainer
from .baseTrainer import (
    TrainerConfig,
    TrainingHistory,
    Callback,
    CallbackList,
    BaseTrainer
)

# Callbacks
from .callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    LearningRateScheduler,
    ProgressLogger,
    TensorBoardLogger,
    GradientClipping,
    MetricsHistory
)

# PyTorch trainer
from .pytorchTrainer import PyTorchTrainer

# Training service
from .trainingService import (
    TrainerFactory,
    CallbackFactory,
    TrainingPipeline,
    TrainingService
)


__all__ = [
    # Base
    "TrainerConfig",
    "TrainingHistory",
    "Callback",
    "CallbackList",
    "BaseTrainer",
    
    # Callbacks
    "EarlyStopping",
    "ModelCheckpoint",
    "LearningRateScheduler",
    "ProgressLogger",
    "TensorBoardLogger",
    "GradientClipping",
    "MetricsHistory",
    
    # PyTorch
    "PyTorchTrainer",
    
    # Service
    "TrainerFactory",
    "CallbackFactory",
    "TrainingPipeline",
    "TrainingService"
]
