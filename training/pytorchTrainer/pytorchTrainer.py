"""
PyTorch Trainer Module
=======================
Deep learning trainer for PyTorch models.
"""

from typing import Any, Dict, List, Optional, Tuple, Callable, Union
import numpy as np
import logging
from pathlib import Path
import time

from ..baseTrainer import BaseTrainer, TrainerConfig, TrainingHistory, CallbackList
from ..callbacks import (
    EarlyStopping, ModelCheckpoint, LearningRateScheduler, 
    ProgressLogger, TensorBoardLogger, GradientClipping
)

logger = logging.getLogger(__name__)


class PyTorchTrainer(BaseTrainer):
    """
    PyTorch model trainer.
    
    Handles training loop, optimization, and evaluation for PyTorch models.
    """
    
    def __init__(
        self,
        model: Any,
        config: Optional[TrainerConfig] = None,
        criterion: Optional[Any] = None,
        optimizer: Optional[Any] = None
    ):
        """
        Initialize PyTorch trainer.
        
        Args:
            model: PyTorch model
            config: Training configuration
            criterion: Loss function
            optimizer: Optimizer
        """
        super().__init__(model, config)
        
        self._criterion = criterion
        self._optimizer = optimizer
        self._scheduler = None
        self._device = None
        self._scaler = None  # For mixed precision
        
    def _setupDevice(self) -> None:
        """Setup training device."""
        import torch
        
        if self.config.device == "auto":
            if torch.cuda.is_available():
                self._device = torch.device("cuda")
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self._device = torch.device("mps")
            else:
                self._device = torch.device("cpu")
        else:
            self._device = torch.device(self.config.device)
            
        self.model.to(self._device)
        logger.info(f"Using device: {self._device}")
        
    def _setupOptimizer(self) -> None:
        """Setup optimizer."""
        import torch.optim as optim
        
        if self._optimizer is not None:
            return
            
        params = self.model.parameters()
        
        if self.config.optimizer == "adam":
            self._optimizer = optim.Adam(
                params,
                lr=self.config.learningRate,
                weight_decay=self.config.weightDecay
            )
        elif self.config.optimizer == "adamw":
            self._optimizer = optim.AdamW(
                params,
                lr=self.config.learningRate,
                weight_decay=self.config.weightDecay
            )
        elif self.config.optimizer == "sgd":
            self._optimizer = optim.SGD(
                params,
                lr=self.config.learningRate,
                momentum=self.config.momentum,
                weight_decay=self.config.weightDecay
            )
        elif self.config.optimizer == "rmsprop":
            self._optimizer = optim.RMSprop(
                params,
                lr=self.config.learningRate,
                weight_decay=self.config.weightDecay
            )
        else:
            self._optimizer = optim.Adam(params, lr=self.config.learningRate)
            
    def _setupCriterion(self, numClasses: int = 2) -> None:
        """Setup loss function."""
        import torch.nn as nn
        
        if self._criterion is not None:
            return
            
        if numClasses == 1:
            self._criterion = nn.BCEWithLogitsLoss()
        else:
            self._criterion = nn.CrossEntropyLoss()
            
    def _setupMixedPrecision(self) -> None:
        """Setup mixed precision training."""
        if not self.config.mixedPrecision:
            return
            
        import torch
        
        if self._device.type == "cuda":
            self._scaler = torch.cuda.amp.GradScaler()
            logger.info("Using mixed precision training")
        else:
            logger.warning("Mixed precision only supported on CUDA")
            
    def _setupDefaultCallbacks(self) -> None:
        """Setup default callbacks based on config."""
        # Early stopping
        if self.config.earlyStoppingPatience > 0:
            self.addCallback(EarlyStopping(
                monitor=self.config.earlyStoppingMetric,
                patience=self.config.earlyStoppingPatience,
                minDelta=self.config.earlyStoppingMinDelta,
                mode=self.config.earlyStoppingMode
            ))
            
        # Model checkpoint
        if self.config.saveBestOnly or self.config.saveEveryN:
            checkpointPath = Path(self.config.checkpointDir) / "model_{epoch:03d}.pt"
            self.addCallback(ModelCheckpoint(
                filepath=str(checkpointPath),
                saveBestOnly=self.config.saveBestOnly,
                saveEveryN=self.config.saveEveryN
            ))
            
        # Learning rate scheduler
        if self.config.schedulerType:
            self.addCallback(LearningRateScheduler(
                schedulerType=self.config.schedulerType,
                schedulerParams=self.config.schedulerParams
            ))
            
        # Progress logger
        self.addCallback(ProgressLogger(
            updateFrequency=1
        ))
        
        # TensorBoard
        if self.config.tensorboard:
            self.addCallback(TensorBoardLogger(
                logDir=self.config.tensorboardDir
            ))
            
    def _createDataLoader(
        self,
        X: np.ndarray,
        y: np.ndarray,
        shuffle: bool = True
    ) -> Any:
        """Create PyTorch DataLoader."""
        import torch
        from torch.utils.data import TensorDataset, DataLoader
        
        X_tensor = torch.FloatTensor(X)
        y_tensor = torch.LongTensor(y)
        
        dataset = TensorDataset(X_tensor, y_tensor)
        
        return DataLoader(
            dataset,
            batch_size=self.config.batchSize,
            shuffle=shuffle,
            num_workers=0,
            pin_memory=self._device.type == "cuda"
        )
        
    def _trainEpoch(self, dataLoader: Any) -> Tuple[float, Dict[str, float]]:
        """Train for one epoch."""
        import torch
        
        self.model.train()
        
        totalLoss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (X_batch, y_batch) in enumerate(dataLoader):
            X_batch = X_batch.to(self._device)
            y_batch = y_batch.to(self._device)
            
            self.callbacks.onBatchBegin(batch_idx)
            
            self._optimizer.zero_grad()
            
            if self._scaler:
                with torch.cuda.amp.autocast():
                    outputs = self.model(X_batch)
                    loss = self._criterion(outputs, y_batch)
                    
                self._scaler.scale(loss).backward()
                self._scaler.step(self._optimizer)
                self._scaler.update()
            else:
                outputs = self.model(X_batch)
                loss = self._criterion(outputs, y_batch)
                loss.backward()
                self._optimizer.step()
                
            totalLoss += loss.item() * X_batch.size(0)
            
            # Calculate accuracy
            _, predicted = torch.max(outputs, 1)
            total += y_batch.size(0)
            correct += (predicted == y_batch).sum().item()
            
            self.callbacks.onBatchEnd(batch_idx, {"loss": loss.item()})
            
        avgLoss = totalLoss / total
        accuracy = correct / total
        
        return avgLoss, {"accuracy": accuracy}
    
    def _validateEpoch(self, dataLoader: Any) -> Tuple[float, Dict[str, float]]:
        """Validate for one epoch."""
        import torch
        
        self.model.eval()
        
        totalLoss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for X_batch, y_batch in dataLoader:
                X_batch = X_batch.to(self._device)
                y_batch = y_batch.to(self._device)
                
                outputs = self.model(X_batch)
                loss = self._criterion(outputs, y_batch)
                
                totalLoss += loss.item() * X_batch.size(0)
                
                _, predicted = torch.max(outputs, 1)
                total += y_batch.size(0)
                correct += (predicted == y_batch).sum().item()
                
        avgLoss = totalLoss / total
        accuracy = correct / total
        
        return avgLoss, {"accuracy": accuracy}
    
    def fit(
        self,
        trainData: Union[Tuple[np.ndarray, np.ndarray], Any],
        validationData: Optional[Union[Tuple[np.ndarray, np.ndarray], Any]] = None,
        numClasses: int = 2,
        **kwargs
    ) -> TrainingHistory:
        """
        Train the model.
        
        Args:
            trainData: Training data (X, y) or DataLoader
            validationData: Validation data
            numClasses: Number of classes
            **kwargs: Additional arguments
            
        Returns:
            Training history
        """
        # Setup
        self._setupDevice()
        self._setupOptimizer()
        self._setupCriterion(numClasses)
        self._setupMixedPrecision()
        self._setupDefaultCallbacks()
        
        self.callbacks.setTrainer(self)
        
        # Create data loaders
        if isinstance(trainData, tuple):
            X_train, y_train = trainData
            trainLoader = self._createDataLoader(X_train, y_train, shuffle=True)
        else:
            trainLoader = trainData
            
        valLoader = None
        if validationData is not None:
            if isinstance(validationData, tuple):
                X_val, y_val = validationData
                valLoader = self._createDataLoader(X_val, y_val, shuffle=False)
            else:
                valLoader = validationData
                
        # Training loop
        self.callbacks.onTrainBegin()
        startTime = time.time()
        
        for epoch in range(self.config.epochs):
            if self._stopTraining:
                break
                
            epochStartTime = time.time()
            self.callbacks.onEpochBegin(epoch)
            
            # Train
            trainLoss, trainMetrics = self._trainEpoch(trainLoader)
            
            # Validate
            valLoss = None
            valMetrics = {}
            if valLoader is not None and (epoch + 1) % self.config.validationFrequency == 0:
                valLoss, valMetrics = self._validateEpoch(valLoader)
                
            epochTime = time.time() - epochStartTime
            
            # Get current learning rate
            lr = self._optimizer.param_groups[0]["lr"]
            
            # Record history
            self.history.addEpoch(
                epoch=epoch,
                trainLoss=trainLoss,
                valLoss=valLoss,
                trainMetrics=trainMetrics,
                valMetrics=valMetrics,
                lr=lr,
                epochTime=epochTime
            )
            
            # Prepare logs for callbacks
            logs = {
                "train_loss": trainLoss,
                "val_loss": valLoss,
                "lr": lr,
                **{f"train_{k}": v for k, v in trainMetrics.items()},
                **{f"val_{k}": v for k, v in valMetrics.items()}
            }
            
            self.callbacks.onEpochEnd(epoch, logs)
            
        self.history.totalTime = time.time() - startTime
        self.callbacks.onTrainEnd()
        
        return self.history
    
    def evaluate(
        self,
        data: Union[Tuple[np.ndarray, np.ndarray], Any],
        **kwargs
    ) -> Dict[str, float]:
        """
        Evaluate the model.
        
        Args:
            data: Evaluation data
            **kwargs: Additional arguments
            
        Returns:
            Evaluation metrics
        """
        import torch
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        
        if self._device is None:
            self._setupDevice()
            
        # Create data loader
        if isinstance(data, tuple):
            X, y = data
            dataLoader = self._createDataLoader(X, y, shuffle=False)
        else:
            dataLoader = data
            
        self.model.eval()
        
        allPredictions = []
        allLabels = []
        totalLoss = 0.0
        total = 0
        
        with torch.no_grad():
            for X_batch, y_batch in dataLoader:
                X_batch = X_batch.to(self._device)
                y_batch = y_batch.to(self._device)
                
                outputs = self.model(X_batch)
                loss = self._criterion(outputs, y_batch)
                
                totalLoss += loss.item() * X_batch.size(0)
                total += y_batch.size(0)
                
                _, predicted = torch.max(outputs, 1)
                allPredictions.extend(predicted.cpu().numpy())
                allLabels.extend(y_batch.cpu().numpy())
                
        allPredictions = np.array(allPredictions)
        allLabels = np.array(allLabels)
        
        return {
            "loss": totalLoss / total,
            "accuracy": accuracy_score(allLabels, allPredictions),
            "precision": precision_score(allLabels, allPredictions, average="weighted", zero_division=0),
            "recall": recall_score(allLabels, allPredictions, average="weighted", zero_division=0),
            "f1": f1_score(allLabels, allPredictions, average="weighted", zero_division=0)
        }
    
    def predict(
        self,
        data: Union[np.ndarray, Any],
        returnProbas: bool = False,
        **kwargs
    ) -> np.ndarray:
        """
        Make predictions.
        
        Args:
            data: Input data
            returnProbas: Return probabilities
            **kwargs: Additional arguments
            
        Returns:
            Predictions
        """
        import torch
        import torch.nn.functional as F
        
        if self._device is None:
            self._setupDevice()
            
        self.model.eval()
        
        # Handle numpy array
        if isinstance(data, np.ndarray):
            X_tensor = torch.FloatTensor(data).to(self._device)
            
            with torch.no_grad():
                outputs = self.model(X_tensor)
                
                if returnProbas:
                    probas = F.softmax(outputs, dim=1)
                    return probas.cpu().numpy()
                else:
                    _, predicted = torch.max(outputs, 1)
                    return predicted.cpu().numpy()
        else:
            # Handle DataLoader
            allOutputs = []
            
            with torch.no_grad():
                for batch in data:
                    if isinstance(batch, tuple):
                        X_batch = batch[0].to(self._device)
                    else:
                        X_batch = batch.to(self._device)
                        
                    outputs = self.model(X_batch)
                    
                    if returnProbas:
                        outputs = F.softmax(outputs, dim=1)
                        
                    allOutputs.append(outputs.cpu())
                    
            allOutputs = torch.cat(allOutputs, dim=0)
            
            if returnProbas:
                return allOutputs.numpy()
            else:
                _, predicted = torch.max(allOutputs, 1)
                return predicted.numpy()
    
    def getName(self) -> str:
        return "PyTorchTrainer"
