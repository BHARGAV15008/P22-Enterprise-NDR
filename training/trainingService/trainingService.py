"""
Training Service Module
========================
Service layer for training management.
"""

from typing import Any, Dict, List, Optional, Tuple, Type, Union
import numpy as np
import logging
from dataclasses import dataclass, field
from pathlib import Path

from ..baseTrainer import BaseTrainer, TrainerConfig, TrainingHistory, Callback
from ..callbacks import (
    EarlyStopping, ModelCheckpoint, LearningRateScheduler,
    ProgressLogger, TensorBoardLogger, GradientClipping, MetricsHistory
)
from ..pytorchTrainer import PyTorchTrainer

logger = logging.getLogger(__name__)


class TrainerFactory:
    """
    Factory for creating trainers.
    
    Provides centralized access to different trainer types.
    """
    
    _registry: Dict[str, Type[BaseTrainer]] = {
        "pytorch": PyTorchTrainer,
    }
    
    @classmethod
    def create(
        cls,
        trainerType: str,
        model: Any,
        config: Optional[TrainerConfig] = None,
        **kwargs
    ) -> BaseTrainer:
        """
        Create a trainer by type.
        
        Args:
            trainerType: Type of trainer
            model: Model to train
            config: Optional configuration
            **kwargs: Additional arguments
            
        Returns:
            Trainer instance
        """
        trainerType = trainerType.lower()
        
        if trainerType not in cls._registry:
            available = ", ".join(cls._registry.keys())
            raise ValueError(f"Unknown trainer: {trainerType}. Available: {available}")
            
        trainerClass = cls._registry[trainerType]
        return trainerClass(model, config, **kwargs)
    
    @classmethod
    def register(cls, name: str, trainerClass: Type[BaseTrainer]) -> None:
        """Register a new trainer type."""
        cls._registry[name.lower()] = trainerClass
        
    @classmethod
    def listTrainers(cls) -> List[str]:
        """Get list of available trainers."""
        return list(cls._registry.keys())


class CallbackFactory:
    """
    Factory for creating callbacks.
    """
    
    _registry: Dict[str, Type[Callback]] = {
        "early_stopping": EarlyStopping,
        "checkpoint": ModelCheckpoint,
        "lr_scheduler": LearningRateScheduler,
        "progress": ProgressLogger,
        "tensorboard": TensorBoardLogger,
        "gradient_clip": GradientClipping,
        "metrics_history": MetricsHistory,
    }
    
    @classmethod
    def create(cls, callbackType: str, **kwargs) -> Callback:
        """
        Create a callback by type.
        
        Args:
            callbackType: Type of callback
            **kwargs: Callback parameters
            
        Returns:
            Callback instance
        """
        callbackType = callbackType.lower().replace("-", "_")
        
        if callbackType not in cls._registry:
            available = ", ".join(cls._registry.keys())
            raise ValueError(f"Unknown callback: {callbackType}. Available: {available}")
            
        callbackClass = cls._registry[callbackType]
        return callbackClass(**kwargs)
    
    @classmethod
    def listCallbacks(cls) -> List[str]:
        """Get list of available callbacks."""
        return list(cls._registry.keys())


class TrainingPipeline:
    """
    Training pipeline for orchestrating the training process.
    """
    
    def __init__(
        self,
        model: Any,
        config: Optional[TrainerConfig] = None,
        trainerType: str = "pytorch"
    ):
        """
        Initialize TrainingPipeline.
        
        Args:
            model: Model to train
            config: Training configuration
            trainerType: Type of trainer
        """
        self.model = model
        self.config = config or TrainerConfig()
        self.trainer = TrainerFactory.create(trainerType, model, config)
        self._callbacks: List[Callback] = []
        
    def addCallback(self, callback: Union[str, Callback], **kwargs) -> "TrainingPipeline":
        """
        Add a callback.
        
        Args:
            callback: Callback instance or type name
            **kwargs: Callback parameters
            
        Returns:
            Self
        """
        if isinstance(callback, str):
            callback = CallbackFactory.create(callback, **kwargs)
            
        self._callbacks.append(callback)
        self.trainer.addCallback(callback)
        return self
    
    def withEarlyStopping(
        self,
        patience: int = 10,
        monitor: str = "val_loss",
        mode: str = "min"
    ) -> "TrainingPipeline":
        """Add early stopping."""
        return self.addCallback(EarlyStopping(
            patience=patience,
            monitor=monitor,
            mode=mode
        ))
    
    def withCheckpointing(
        self,
        path: str = "checkpoints/model_{epoch:03d}.pt",
        saveBestOnly: bool = True
    ) -> "TrainingPipeline":
        """Add model checkpointing."""
        return self.addCallback(ModelCheckpoint(
            filepath=path,
            saveBestOnly=saveBestOnly
        ))
    
    def withLRScheduler(
        self,
        schedulerType: str = "cosine",
        **params
    ) -> "TrainingPipeline":
        """Add learning rate scheduler."""
        return self.addCallback(LearningRateScheduler(
            schedulerType=schedulerType,
            schedulerParams=params
        ))
    
    def withTensorBoard(
        self,
        logDir: str = "runs"
    ) -> "TrainingPipeline":
        """Add TensorBoard logging."""
        return self.addCallback(TensorBoardLogger(logDir=logDir))
    
    def withGradientClipping(
        self,
        maxNorm: float = 1.0
    ) -> "TrainingPipeline":
        """Add gradient clipping."""
        return self.addCallback(GradientClipping(maxNorm=maxNorm))
    
    def train(
        self,
        trainData: Tuple[np.ndarray, np.ndarray],
        validationData: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        **kwargs
    ) -> TrainingHistory:
        """
        Run training.
        
        Args:
            trainData: Training data (X, y)
            validationData: Validation data
            **kwargs: Additional arguments
            
        Returns:
            Training history
        """
        return self.trainer.fit(trainData, validationData, **kwargs)
    
    def evaluate(
        self,
        data: Tuple[np.ndarray, np.ndarray],
        **kwargs
    ) -> Dict[str, float]:
        """
        Evaluate model.
        
        Args:
            data: Evaluation data
            **kwargs: Additional arguments
            
        Returns:
            Evaluation metrics
        """
        return self.trainer.evaluate(data, **kwargs)
    
    def predict(self, X: np.ndarray, **kwargs) -> np.ndarray:
        """
        Make predictions.
        
        Args:
            X: Input data
            **kwargs: Additional arguments
            
        Returns:
            Predictions
        """
        return self.trainer.predict(X, **kwargs)


class TrainingService:
    """
    High-level service for training management.
    
    Provides unified interface for all training operations.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize TrainingService.
        
        Args:
            config: Service configuration
        """
        self.config = config or {}
        self.trainerFactory = TrainerFactory
        self.callbackFactory = CallbackFactory
        
    def createTrainer(
        self,
        model: Any,
        trainerType: str = "pytorch",
        config: Optional[TrainerConfig] = None,
        **kwargs
    ) -> BaseTrainer:
        """
        Create a trainer.
        
        Args:
            model: Model to train
            trainerType: Type of trainer
            config: Training configuration
            **kwargs: Additional arguments
            
        Returns:
            Trainer instance
        """
        return self.trainerFactory.create(trainerType, model, config, **kwargs)
    
    def pipeline(
        self,
        model: Any,
        config: Optional[TrainerConfig] = None,
        trainerType: str = "pytorch"
    ) -> TrainingPipeline:
        """
        Create a training pipeline.
        
        Args:
            model: Model to train
            config: Training configuration
            trainerType: Type of trainer
            
        Returns:
            TrainingPipeline instance
        """
        return TrainingPipeline(model, config, trainerType)
    
    def createCallback(self, callbackType: str, **kwargs) -> Callback:
        """
        Create a callback.
        
        Args:
            callbackType: Type of callback
            **kwargs: Callback parameters
            
        Returns:
            Callback instance
        """
        return self.callbackFactory.create(callbackType, **kwargs)
    
    def train(
        self,
        model: Any,
        trainData: Tuple[np.ndarray, np.ndarray],
        validationData: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        config: Optional[TrainerConfig] = None,
        callbacks: Optional[List[Callback]] = None,
        trainerType: str = "pytorch",
        **kwargs
    ) -> TrainingHistory:
        """
        Train a model.
        
        Args:
            model: Model to train
            trainData: Training data (X, y)
            validationData: Validation data
            config: Training configuration
            callbacks: List of callbacks
            trainerType: Type of trainer
            **kwargs: Additional arguments
            
        Returns:
            Training history
        """
        trainer = self.createTrainer(model, trainerType, config)
        
        if callbacks:
            for callback in callbacks:
                trainer.addCallback(callback)
                
        return trainer.fit(trainData, validationData, **kwargs)
    
    def quickTrain(
        self,
        model: Any,
        trainData: Tuple[np.ndarray, np.ndarray],
        validationData: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        epochs: int = 100,
        batchSize: int = 32,
        learningRate: float = 0.001,
        earlyStoppingPatience: int = 10,
        **kwargs
    ) -> TrainingHistory:
        """
        Quick train with sensible defaults.
        
        Args:
            model: Model to train
            trainData: Training data
            validationData: Validation data
            epochs: Number of epochs
            batchSize: Batch size
            learningRate: Learning rate
            earlyStoppingPatience: Early stopping patience
            **kwargs: Additional arguments
            
        Returns:
            Training history
        """
        config = TrainerConfig(
            epochs=epochs,
            batchSize=batchSize,
            learningRate=learningRate,
            earlyStoppingPatience=earlyStoppingPatience
        )
        
        return self.train(
            model,
            trainData,
            validationData,
            config=config,
            **kwargs
        )
    
    def getRecommendedConfig(
        self,
        modelType: str = "hybrid",
        dataSize: str = "medium",
        taskComplexity: str = "medium"
    ) -> TrainerConfig:
        """
        Get recommended training configuration.
        
        Args:
            modelType: Type of model
            dataSize: "small", "medium", "large"
            taskComplexity: "low", "medium", "high"
            
        Returns:
            Recommended TrainerConfig
        """
        # Base configuration
        config = TrainerConfig()
        
        # Adjust for data size
        if dataSize == "small":
            config.batchSize = 16
            config.epochs = 150
        elif dataSize == "large":
            config.batchSize = 64
            config.epochs = 50
            
        # Adjust for task complexity
        if taskComplexity == "high":
            config.learningRate = 0.0005
            config.earlyStoppingPatience = 15
        elif taskComplexity == "low":
            config.learningRate = 0.002
            config.earlyStoppingPatience = 5
            
        # Adjust for model type
        if modelType == "transformer":
            config.schedulerType = "warmup"
            config.schedulerParams = {"warmupEpochs": 10}
        elif modelType == "cnn":
            config.schedulerType = "step"
            
        return config
    
    def listTrainers(self) -> List[str]:
        """Get list of available trainers."""
        return self.trainerFactory.listTrainers()
    
    def listCallbacks(self) -> List[str]:
        """Get list of available callbacks."""
        return self.callbackFactory.listCallbacks()
