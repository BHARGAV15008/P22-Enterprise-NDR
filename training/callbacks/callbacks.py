"""
Callbacks Module
=================
Training callbacks for monitoring and control.
"""

from typing import Any, Dict, List, Optional, Callable, Union
import numpy as np
import logging
from pathlib import Path
from datetime import datetime
import json
import time

from ..baseTrainer import Callback

logger = logging.getLogger(__name__)


class EarlyStopping(Callback):
    """
    Early stopping callback.
    
    Stops training when monitored metric stops improving.
    """
    
    def __init__(
        self,
        monitor: str = "val_loss",
        patience: int = 10,
        minDelta: float = 1e-4,
        mode: str = "min",
        restoreBestWeights: bool = True,
        verbose: bool = True
    ):
        """
        Initialize EarlyStopping.
        
        Args:
            monitor: Metric to monitor
            patience: Number of epochs with no improvement
            minDelta: Minimum change to qualify as improvement
            mode: "min" or "max"
            restoreBestWeights: Whether to restore best weights
            verbose: Whether to print messages
        """
        super().__init__()
        self.monitor = monitor
        self.patience = patience
        self.minDelta = minDelta
        self.mode = mode
        self.restoreBestWeights = restoreBestWeights
        self.verbose = verbose
        
        self._counter = 0
        self._bestScore = None
        self._bestWeights = None
        self._bestEpoch = 0
        
    def _isBetter(self, current: float) -> bool:
        """Check if current value is better."""
        if self._bestScore is None:
            return True
            
        if self.mode == "min":
            return current < (self._bestScore - self.minDelta)
        else:
            return current > (self._bestScore + self.minDelta)
            
    def onEpochEnd(self, epoch: int, logs: Optional[Dict] = None) -> None:
        """Called at the end of an epoch."""
        logs = logs or {}
        current = logs.get(self.monitor)
        
        if current is None:
            return
            
        if self._isBetter(current):
            self._bestScore = current
            self._counter = 0
            self._bestEpoch = epoch
            
            if self.restoreBestWeights and hasattr(self.model, "state_dict"):
                import copy
                self._bestWeights = copy.deepcopy(self.model.state_dict())
        else:
            self._counter += 1
            
            if self._counter >= self.patience:
                if self.verbose:
                    logger.info(
                        f"Early stopping at epoch {epoch}. "
                        f"Best {self.monitor}: {self._bestScore:.6f} at epoch {self._bestEpoch}"
                    )
                    
                if self.restoreBestWeights and self._bestWeights is not None:
                    self.model.load_state_dict(self._bestWeights)
                    logger.info(f"Restored best weights from epoch {self._bestEpoch}")
                    
                self.trainer.stopTraining()


class ModelCheckpoint(Callback):
    """
    Model checkpoint callback.
    
    Saves model at specified intervals or when metric improves.
    """
    
    def __init__(
        self,
        filepath: str = "checkpoints/model_{epoch:03d}.pt",
        monitor: str = "val_loss",
        mode: str = "min",
        saveBestOnly: bool = True,
        saveWeightsOnly: bool = False,
        saveEveryN: Optional[int] = None,
        verbose: bool = True
    ):
        """
        Initialize ModelCheckpoint.
        
        Args:
            filepath: Checkpoint path pattern
            monitor: Metric to monitor
            mode: "min" or "max"
            saveBestOnly: Only save when metric improves
            saveWeightsOnly: Only save model weights
            saveEveryN: Save every N epochs
            verbose: Whether to print messages
        """
        super().__init__()
        self.filepath = filepath
        self.monitor = monitor
        self.mode = mode
        self.saveBestOnly = saveBestOnly
        self.saveWeightsOnly = saveWeightsOnly
        self.saveEveryN = saveEveryN
        self.verbose = verbose
        
        self._bestScore = None
        
    def _isBetter(self, current: float) -> bool:
        """Check if current value is better."""
        if self._bestScore is None:
            return True
            
        if self.mode == "min":
            return current < self._bestScore
        else:
            return current > self._bestScore
            
    def onEpochEnd(self, epoch: int, logs: Optional[Dict] = None) -> None:
        """Called at the end of an epoch."""
        logs = logs or {}
        
        shouldSave = False
        
        # Check periodic saving
        if self.saveEveryN and (epoch + 1) % self.saveEveryN == 0:
            shouldSave = True
            
        # Check metric-based saving
        if self.saveBestOnly:
            current = logs.get(self.monitor)
            if current is not None and self._isBetter(current):
                self._bestScore = current
                shouldSave = True
        elif not self.saveEveryN:
            shouldSave = True
            
        if shouldSave:
            filepath = self.filepath.format(epoch=epoch, **logs)
            path = Path(filepath)
            path.parent.mkdir(parents=True, exist_ok=True)
            
            if self.saveWeightsOnly and hasattr(self.model, "state_dict"):
                import torch
                torch.save(self.model.state_dict(), path)
            else:
                self.trainer.saveCheckpoint(path, epoch, logs)
                
            if self.verbose:
                logger.info(f"Saved checkpoint to {filepath}")


class LearningRateScheduler(Callback):
    """
    Learning rate scheduler callback.
    
    Adjusts learning rate during training.
    """
    
    def __init__(
        self,
        scheduler: Any = None,
        schedulerType: str = "step",
        schedulerParams: Optional[Dict[str, Any]] = None,
        verbose: bool = True
    ):
        """
        Initialize LearningRateScheduler.
        
        Args:
            scheduler: Pre-built scheduler
            schedulerType: Type of scheduler
            schedulerParams: Scheduler parameters
            verbose: Whether to print messages
        """
        super().__init__()
        self._scheduler = scheduler
        self.schedulerType = schedulerType
        self.schedulerParams = schedulerParams or {}
        self.verbose = verbose
        
    def onTrainBegin(self, logs: Optional[Dict] = None) -> None:
        """Build scheduler if not provided."""
        if self._scheduler is None and hasattr(self.trainer, "_optimizer"):
            self._scheduler = self._buildScheduler(self.trainer._optimizer)
            
    def _buildScheduler(self, optimizer: Any) -> Any:
        """Build learning rate scheduler."""
        import torch.optim.lr_scheduler as lr_scheduler
        
        params = self.schedulerParams
        
        if self.schedulerType == "step":
            return lr_scheduler.StepLR(
                optimizer,
                step_size=params.get("stepSize", 10),
                gamma=params.get("gamma", 0.1)
            )
        elif self.schedulerType == "cosine":
            return lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=params.get("T_max", 100),
                eta_min=params.get("eta_min", 1e-6)
            )
        elif self.schedulerType == "plateau":
            return lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode=params.get("mode", "min"),
                factor=params.get("factor", 0.1),
                patience=params.get("patience", 10),
                min_lr=params.get("min_lr", 1e-6)
            )
        elif self.schedulerType == "warmup":
            # Linear warmup + cosine decay
            warmupEpochs = params.get("warmupEpochs", 5)
            totalEpochs = params.get("totalEpochs", 100)
            
            def lr_lambda(epoch):
                if epoch < warmupEpochs:
                    return epoch / warmupEpochs
                else:
                    progress = (epoch - warmupEpochs) / (totalEpochs - warmupEpochs)
                    return 0.5 * (1 + np.cos(np.pi * progress))
                    
            return lr_scheduler.LambdaLR(optimizer, lr_lambda)
        else:
            return lr_scheduler.StepLR(optimizer, step_size=10)
            
    def onEpochEnd(self, epoch: int, logs: Optional[Dict] = None) -> None:
        """Step the scheduler."""
        if self._scheduler is None:
            return
            
        logs = logs or {}
        
        if self.schedulerType == "plateau":
            metric = logs.get("val_loss")
            if metric is not None:
                self._scheduler.step(metric)
        else:
            self._scheduler.step()
            
        if self.verbose:
            lr = self._scheduler.get_last_lr()[0]
            logger.debug(f"Learning rate: {lr:.2e}")


class ProgressLogger(Callback):
    """
    Progress logging callback.
    
    Logs training progress to console and file.
    """
    
    def __init__(
        self,
        logFile: Optional[str] = None,
        metrics: Optional[List[str]] = None,
        updateFrequency: int = 1
    ):
        """
        Initialize ProgressLogger.
        
        Args:
            logFile: Optional log file path
            metrics: Metrics to log
            updateFrequency: How often to log (epochs)
        """
        super().__init__()
        self.logFile = logFile
        self.metrics = metrics or ["loss", "accuracy"]
        self.updateFrequency = updateFrequency
        
        self._epochStartTime = None
        self._trainStartTime = None
        
    def onTrainBegin(self, logs: Optional[Dict] = None) -> None:
        """Called at the beginning of training."""
        self._trainStartTime = time.time()
        logger.info("Training started")
        
    def onTrainEnd(self, logs: Optional[Dict] = None) -> None:
        """Called at the end of training."""
        totalTime = time.time() - self._trainStartTime
        logger.info(f"Training completed in {totalTime:.2f} seconds")
        
    def onEpochBegin(self, epoch: int, logs: Optional[Dict] = None) -> None:
        """Called at the beginning of an epoch."""
        self._epochStartTime = time.time()
        
    def onEpochEnd(self, epoch: int, logs: Optional[Dict] = None) -> None:
        """Called at the end of an epoch."""
        if (epoch + 1) % self.updateFrequency != 0:
            return
            
        logs = logs or {}
        epochTime = time.time() - self._epochStartTime
        
        # Build log message
        parts = [f"Epoch {epoch + 1}"]
        
        for metric in self.metrics:
            trainVal = logs.get(f"train_{metric}")
            valVal = logs.get(f"val_{metric}")
            
            if trainVal is not None:
                parts.append(f"train_{metric}={trainVal:.4f}")
            if valVal is not None:
                parts.append(f"val_{metric}={valVal:.4f}")
                
        parts.append(f"time={epochTime:.2f}s")
        
        message = " | ".join(parts)
        logger.info(message)
        
        # Write to file
        if self.logFile:
            with open(self.logFile, "a") as f:
                f.write(message + "\n")


class TensorBoardLogger(Callback):
    """
    TensorBoard logging callback.
    
    Logs metrics to TensorBoard for visualization.
    """
    
    def __init__(
        self,
        logDir: str = "runs",
        comment: str = "",
        flushSecs: int = 120
    ):
        """
        Initialize TensorBoardLogger.
        
        Args:
            logDir: TensorBoard log directory
            comment: Run comment
            flushSecs: Flush interval in seconds
        """
        super().__init__()
        self.logDir = logDir
        self.comment = comment
        self.flushSecs = flushSecs
        self._writer = None
        
    def onTrainBegin(self, logs: Optional[Dict] = None) -> None:
        """Initialize TensorBoard writer."""
        try:
            from torch.utils.tensorboard import SummaryWriter
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            runName = f"{timestamp}_{self.comment}" if self.comment else timestamp
            
            self._writer = SummaryWriter(
                log_dir=Path(self.logDir) / runName,
                flush_secs=self.flushSecs
            )
            logger.info(f"TensorBoard logging to {self.logDir}/{runName}")
        except ImportError:
            logger.warning("TensorBoard not installed. Skipping TensorBoard logging.")
            
    def onEpochEnd(self, epoch: int, logs: Optional[Dict] = None) -> None:
        """Log metrics to TensorBoard."""
        if self._writer is None:
            return
            
        logs = logs or {}
        
        for key, value in logs.items():
            if isinstance(value, (int, float)):
                self._writer.add_scalar(key, value, epoch)
                
    def onTrainEnd(self, logs: Optional[Dict] = None) -> None:
        """Close TensorBoard writer."""
        if self._writer is not None:
            self._writer.close()


class GradientClipping(Callback):
    """
    Gradient clipping callback.
    
    Clips gradients to prevent exploding gradients.
    """
    
    def __init__(
        self,
        maxNorm: float = 1.0,
        normType: float = 2.0
    ):
        """
        Initialize GradientClipping.
        
        Args:
            maxNorm: Maximum gradient norm
            normType: Type of norm (1, 2, or inf)
        """
        super().__init__()
        self.maxNorm = maxNorm
        self.normType = normType
        
    def onBatchEnd(self, batch: int, logs: Optional[Dict] = None) -> None:
        """Clip gradients after backward pass."""
        import torch.nn.utils as utils
        
        if hasattr(self.model, "parameters"):
            utils.clip_grad_norm_(
                self.model.parameters(),
                self.maxNorm,
                norm_type=self.normType
            )


class MetricsHistory(Callback):
    """
    Metrics history callback.
    
    Records detailed metrics history during training.
    """
    
    def __init__(self, savePath: Optional[str] = None):
        """
        Initialize MetricsHistory.
        
        Args:
            savePath: Optional path to save metrics
        """
        super().__init__()
        self.savePath = savePath
        self.batchHistory: List[Dict[str, Any]] = []
        self.epochHistory: List[Dict[str, Any]] = []
        
    def onBatchEnd(self, batch: int, logs: Optional[Dict] = None) -> None:
        """Record batch metrics."""
        logs = logs or {}
        self.batchHistory.append({
            "batch": batch,
            **logs
        })
        
    def onEpochEnd(self, epoch: int, logs: Optional[Dict] = None) -> None:
        """Record epoch metrics."""
        logs = logs or {}
        self.epochHistory.append({
            "epoch": epoch,
            **logs
        })
        
    def onTrainEnd(self, logs: Optional[Dict] = None) -> None:
        """Save metrics history."""
        if self.savePath:
            path = Path(self.savePath)
            path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(path, "w") as f:
                json.dump({
                    "batch_history": self.batchHistory,
                    "epoch_history": self.epochHistory
                }, f, indent=2)
