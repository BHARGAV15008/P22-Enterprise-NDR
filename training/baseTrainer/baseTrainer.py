"""
Base Trainer Module
====================
Base classes for model training.
"""

from typing import Any, Dict, List, Optional, Tuple, Callable, Union
import numpy as np
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from datetime import datetime
import json

logger = logging.getLogger(__name__)


@dataclass
class TrainerConfig:
    """Configuration for model training."""
    
    # Training parameters
    epochs: int = 100
    batchSize: int = 32
    learningRate: float = 0.001
    weightDecay: float = 1e-4
    
    # Optimizer
    optimizer: str = "adam"  # "adam", "sgd", "adamw", "rmsprop"
    momentum: float = 0.9
    schedulerType: Optional[str] = "cosine"  # "step", "cosine", "plateau", "warmup"
    schedulerParams: Dict[str, Any] = field(default_factory=dict)
    
    # Early stopping
    earlyStoppingPatience: int = 10
    earlyStoppingMinDelta: float = 1e-4
    earlyStoppingMetric: str = "val_loss"
    earlyStoppingMode: str = "min"  # "min" or "max"
    
    # Checkpointing
    checkpointDir: str = "checkpoints"
    saveEveryN: int = 5
    saveBestOnly: bool = True
    
    # Device
    device: str = "auto"  # "auto", "cpu", "cuda", "mps"
    mixedPrecision: bool = False
    
    # Logging
    logEveryN: int = 10
    tensorboard: bool = True
    tensorboardDir: str = "runs"
    
    # Validation
    validationSplit: float = 0.2
    validationFrequency: int = 1


@dataclass
class TrainingHistory:
    """Training history container."""
    
    epochs: List[int] = field(default_factory=list)
    trainLoss: List[float] = field(default_factory=list)
    valLoss: List[float] = field(default_factory=list)
    trainMetrics: Dict[str, List[float]] = field(default_factory=dict)
    valMetrics: Dict[str, List[float]] = field(default_factory=dict)
    learningRates: List[float] = field(default_factory=list)
    epochTimes: List[float] = field(default_factory=list)
    bestEpoch: int = 0
    bestMetric: float = float("inf")
    totalTime: float = 0.0
    
    def addEpoch(
        self,
        epoch: int,
        trainLoss: float,
        valLoss: Optional[float] = None,
        trainMetrics: Optional[Dict[str, float]] = None,
        valMetrics: Optional[Dict[str, float]] = None,
        lr: Optional[float] = None,
        epochTime: Optional[float] = None
    ) -> None:
        """Add epoch results."""
        self.epochs.append(epoch)
        self.trainLoss.append(trainLoss)
        
        if valLoss is not None:
            self.valLoss.append(valLoss)
            
        if trainMetrics:
            for key, value in trainMetrics.items():
                if key not in self.trainMetrics:
                    self.trainMetrics[key] = []
                self.trainMetrics[key].append(value)
                
        if valMetrics:
            for key, value in valMetrics.items():
                if key not in self.valMetrics:
                    self.valMetrics[key] = []
                self.valMetrics[key].append(value)
                
        if lr is not None:
            self.learningRates.append(lr)
            
        if epochTime is not None:
            self.epochTimes.append(epochTime)
            
    def toDict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "epochs": self.epochs,
            "trainLoss": self.trainLoss,
            "valLoss": self.valLoss,
            "trainMetrics": self.trainMetrics,
            "valMetrics": self.valMetrics,
            "learningRates": self.learningRates,
            "epochTimes": self.epochTimes,
            "bestEpoch": self.bestEpoch,
            "bestMetric": self.bestMetric,
            "totalTime": self.totalTime
        }
    
    def save(self, path: Union[str, Path]) -> None:
        """Save history to file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, "w") as f:
            json.dump(self.toDict(), f, indent=2)
            
    @classmethod
    def load(cls, path: Union[str, Path]) -> "TrainingHistory":
        """Load history from file."""
        with open(path, "r") as f:
            data = json.load(f)
            
        history = cls()
        for key, value in data.items():
            setattr(history, key, value)
        return history


class Callback(ABC):
    """Base callback class."""
    
    def __init__(self):
        self.trainer = None
        self.model = None
        
    def setTrainer(self, trainer: "BaseTrainer") -> None:
        """Set trainer reference."""
        self.trainer = trainer
        self.model = trainer.model
        
    def onTrainBegin(self, logs: Optional[Dict] = None) -> None:
        """Called at the beginning of training."""
        pass
    
    def onTrainEnd(self, logs: Optional[Dict] = None) -> None:
        """Called at the end of training."""
        pass
    
    def onEpochBegin(self, epoch: int, logs: Optional[Dict] = None) -> None:
        """Called at the beginning of an epoch."""
        pass
    
    def onEpochEnd(self, epoch: int, logs: Optional[Dict] = None) -> None:
        """Called at the end of an epoch."""
        pass
    
    def onBatchBegin(self, batch: int, logs: Optional[Dict] = None) -> None:
        """Called at the beginning of a batch."""
        pass
    
    def onBatchEnd(self, batch: int, logs: Optional[Dict] = None) -> None:
        """Called at the end of a batch."""
        pass


class CallbackList:
    """Container for managing multiple callbacks."""
    
    def __init__(self, callbacks: Optional[List[Callback]] = None):
        self.callbacks = callbacks or []
        
    def append(self, callback: Callback) -> None:
        """Add a callback."""
        self.callbacks.append(callback)
        
    def setTrainer(self, trainer: "BaseTrainer") -> None:
        """Set trainer for all callbacks."""
        for callback in self.callbacks:
            callback.setTrainer(trainer)
            
    def onTrainBegin(self, logs: Optional[Dict] = None) -> None:
        for callback in self.callbacks:
            callback.onTrainBegin(logs)
            
    def onTrainEnd(self, logs: Optional[Dict] = None) -> None:
        for callback in self.callbacks:
            callback.onTrainEnd(logs)
            
    def onEpochBegin(self, epoch: int, logs: Optional[Dict] = None) -> None:
        for callback in self.callbacks:
            callback.onEpochBegin(epoch, logs)
            
    def onEpochEnd(self, epoch: int, logs: Optional[Dict] = None) -> None:
        for callback in self.callbacks:
            callback.onEpochEnd(epoch, logs)
            
    def onBatchBegin(self, batch: int, logs: Optional[Dict] = None) -> None:
        for callback in self.callbacks:
            callback.onBatchBegin(batch, logs)
            
    def onBatchEnd(self, batch: int, logs: Optional[Dict] = None) -> None:
        for callback in self.callbacks:
            callback.onBatchEnd(batch, logs)


class BaseTrainer(ABC):
    """
    Abstract base class for model trainers.
    
    Provides common training interface and utilities.
    """
    
    def __init__(
        self,
        model: Any,
        config: Optional[TrainerConfig] = None
    ):
        """
        Initialize trainer.
        
        Args:
            model: Model to train
            config: Training configuration
        """
        self.model = model
        self.config = config or TrainerConfig()
        self.history = TrainingHistory()
        self.callbacks = CallbackList()
        self._stopTraining = False
        
    @abstractmethod
    def fit(
        self,
        trainData: Any,
        validationData: Optional[Any] = None,
        **kwargs
    ) -> TrainingHistory:
        """
        Train the model.
        
        Args:
            trainData: Training data
            validationData: Optional validation data
            **kwargs: Additional arguments
            
        Returns:
            Training history
        """
        pass
    
    @abstractmethod
    def evaluate(self, data: Any, **kwargs) -> Dict[str, float]:
        """
        Evaluate the model.
        
        Args:
            data: Evaluation data
            **kwargs: Additional arguments
            
        Returns:
            Evaluation metrics
        """
        pass
    
    @abstractmethod
    def predict(self, data: Any, **kwargs) -> Any:
        """
        Make predictions.
        
        Args:
            data: Input data
            **kwargs: Additional arguments
            
        Returns:
            Predictions
        """
        pass
    
    def addCallback(self, callback: Callback) -> "BaseTrainer":
        """Add a callback."""
        self.callbacks.append(callback)
        return self
    
    def stopTraining(self) -> None:
        """Stop training."""
        self._stopTraining = True
        logger.info("Training will stop after current epoch")
    
    def saveCheckpoint(
        self,
        path: Union[str, Path],
        epoch: int,
        metrics: Optional[Dict[str, float]] = None
    ) -> None:
        """
        Save training checkpoint.
        
        Args:
            path: Checkpoint path
            epoch: Current epoch
            metrics: Optional metrics
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        checkpoint = {
            "epoch": epoch,
            "model_state": self.model.state_dict() if hasattr(self.model, "state_dict") else None,
            "config": self.config,
            "history": self.history.toDict(),
            "metrics": metrics
        }
        
        import pickle
        with open(path, "wb") as f:
            pickle.dump(checkpoint, f)
            
        logger.info(f"Saved checkpoint to {path}")
    
    def loadCheckpoint(self, path: Union[str, Path]) -> Dict[str, Any]:
        """
        Load training checkpoint.
        
        Args:
            path: Checkpoint path
            
        Returns:
            Checkpoint data
        """
        import pickle
        with open(path, "rb") as f:
            checkpoint = pickle.load(f)
            
        if checkpoint.get("model_state") and hasattr(self.model, "load_state_dict"):
            self.model.load_state_dict(checkpoint["model_state"])
            
        logger.info(f"Loaded checkpoint from {path}")
        return checkpoint
    
    @abstractmethod
    def getName(self) -> str:
        """Get trainer name."""
        pass
