"""
LSTM Model Architecture Module
===============================
Long Short-Term Memory architectures for sequence classification.
"""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from dataclasses import dataclass, field

from ..baseModel import BaseTorchModel, ModelConfig, ModelInfo


@dataclass
class LSTMConfig(ModelConfig):
    """Configuration for LSTM architecture."""
    
    inputSize: int = 100
    hiddenSize: int = 128
    numLayers: int = 2
    bidirectional: bool = True
    outputMethod: str = "last"  # "last", "mean", "max", "attention"
    usePeephole: bool = False
    returnSequence: bool = False


class BiLSTM(BaseTorchModel):
    """
    Bidirectional LSTM for sequence classification.
    
    Processes sequences in both directions for better context.
    """
    
    def __init__(self, config: Optional[LSTMConfig] = None):
        """
        Initialize BiLSTM.
        
        Args:
            config: LSTM configuration
        """
        super().__init__(config or LSTMConfig())
        
    def build(self) -> "BiLSTM":
        """Build the BiLSTM architecture."""
        import torch
        import torch.nn as nn
        
        config = self.config
        
        class BiLSTMNet(nn.Module):
            """BiLSTM network."""
            
            def __init__(self, config):
                super().__init__()
                
                self.config = config
                self.hidden_size = config.hiddenSize
                self.num_directions = 2 if config.bidirectional else 1
                
                # LSTM layer
                self.lstm = nn.LSTM(
                    input_size=config.inputSize,
                    hidden_size=config.hiddenSize,
                    num_layers=config.numLayers,
                    batch_first=True,
                    bidirectional=config.bidirectional,
                    dropout=config.dropout if config.numLayers > 1 else 0
                )
                
                # Calculate output dimension
                lstmOutputDim = config.hiddenSize * self.num_directions
                
                # FC layers
                self.fc1 = nn.Linear(lstmOutputDim, config.hiddenDims[0] if config.hiddenDims else 64)
                self.bn1 = nn.BatchNorm1d(config.hiddenDims[0] if config.hiddenDims else 64)
                self.dropout = nn.Dropout(config.dropout)
                self.fc2 = nn.Linear(config.hiddenDims[0] if config.hiddenDims else 64, config.outputDim)
                self.relu = nn.ReLU()
                
            def forward(self, x):
                # x: [batch, seq_len, features]
                
                # LSTM forward
                lstm_out, (h_n, c_n) = self.lstm(x)
                # lstm_out: [batch, seq_len, hidden_size * num_directions]
                
                # Output aggregation
                if self.config.outputMethod == "last":
                    # Use last hidden state
                    if self.config.bidirectional:
                        # Concatenate forward and backward last states
                        out = torch.cat([h_n[-2], h_n[-1]], dim=1)
                    else:
                        out = h_n[-1]
                elif self.config.outputMethod == "mean":
                    out = lstm_out.mean(dim=1)
                elif self.config.outputMethod == "max":
                    out = lstm_out.max(dim=1)[0]
                else:
                    out = lstm_out[:, -1, :]
                    
                # FC layers
                out = self.fc1(out)
                out = self.bn1(out)
                out = self.relu(out)
                out = self.dropout(out)
                out = self.fc2(out)
                
                return out
        
        self._model = BiLSTMNet(config)
        self._isBuilt = True
        
        # Make torch available in forward
        import torch
        self._torch = torch
        
        return self
    
    def forward(self, x: Any) -> Any:
        """
        Forward pass.
        
        Args:
            x: Input tensor [batch, seq_len, features]
            
        Returns:
            Output tensor [batch, classes]
        """
        if self._model is None:
            self.build()
        return self._model(x)
    
    def getName(self) -> str:
        return "BiLSTM"


class StackedLSTM(BaseTorchModel):
    """
    Stacked LSTM with multiple layers.
    
    Deeper LSTM for complex sequence patterns.
    """
    
    def __init__(self, config: Optional[LSTMConfig] = None):
        """
        Initialize Stacked LSTM.
        
        Args:
            config: LSTM configuration
        """
        super().__init__(config or LSTMConfig())
        
    def build(self) -> "StackedLSTM":
        """Build the Stacked LSTM architecture."""
        import torch
        import torch.nn as nn
        
        config = self.config
        
        class StackedLSTMNet(nn.Module):
            """Stacked LSTM network."""
            
            def __init__(self, config):
                super().__init__()
                
                self.config = config
                
                # Multiple LSTM layers with different sizes
                layerSizes = [config.inputSize] + list(config.hiddenDims) + [config.hiddenSize]
                
                self.lstm_layers = nn.ModuleList()
                self.dropout_layers = nn.ModuleList()
                
                for i in range(len(layerSizes) - 1):
                    self.lstm_layers.append(
                        nn.LSTM(
                            input_size=layerSizes[i],
                            hidden_size=layerSizes[i + 1],
                            batch_first=True,
                            bidirectional=config.bidirectional
                        )
                    )
                    self.dropout_layers.append(nn.Dropout(config.dropout))
                    
                # Output dimension
                finalDim = layerSizes[-1] * (2 if config.bidirectional else 1)
                
                self.fc = nn.Linear(finalDim, config.outputDim)
                
            def forward(self, x):
                for lstm, dropout in zip(self.lstm_layers, self.dropout_layers):
                    x, _ = lstm(x)
                    x = dropout(x)
                    
                # Take last output
                out = x[:, -1, :]
                out = self.fc(out)
                
                return out
        
        self._model = StackedLSTMNet(config)
        self._isBuilt = True
        
        return self
    
    def forward(self, x: Any) -> Any:
        """Forward pass for Stacked LSTM."""
        if self._model is None:
            self.build()
        return self._model(x)
    
    def getName(self) -> str:
        return "StackedLSTM"


class GRUModel(BaseTorchModel):
    """
    GRU (Gated Recurrent Unit) model.
    
    Simpler alternative to LSTM with fewer parameters.
    """
    
    def __init__(self, config: Optional[LSTMConfig] = None):
        """
        Initialize GRU model.
        
        Args:
            config: LSTM configuration (reused for GRU)
        """
        super().__init__(config or LSTMConfig())
        
    def build(self) -> "GRUModel":
        """Build the GRU architecture."""
        import torch
        import torch.nn as nn
        
        config = self.config
        
        class GRUNet(nn.Module):
            """GRU network."""
            
            def __init__(self, config):
                super().__init__()
                
                self.config = config
                
                self.gru = nn.GRU(
                    input_size=config.inputSize,
                    hidden_size=config.hiddenSize,
                    num_layers=config.numLayers,
                    batch_first=True,
                    bidirectional=config.bidirectional,
                    dropout=config.dropout if config.numLayers > 1 else 0
                )
                
                gruOutputDim = config.hiddenSize * (2 if config.bidirectional else 1)
                
                self.fc1 = nn.Linear(gruOutputDim, 64)
                self.bn1 = nn.BatchNorm1d(64)
                self.dropout = nn.Dropout(config.dropout)
                self.fc2 = nn.Linear(64, config.outputDim)
                self.relu = nn.ReLU()
                
            def forward(self, x):
                gru_out, h_n = self.gru(x)
                
                # Use last output
                out = gru_out[:, -1, :]
                
                out = self.fc1(out)
                out = self.bn1(out)
                out = self.relu(out)
                out = self.dropout(out)
                out = self.fc2(out)
                
                return out
        
        self._model = GRUNet(config)
        self._isBuilt = True
        
        return self
    
    def forward(self, x: Any) -> Any:
        """Forward pass for GRU."""
        if self._model is None:
            self.build()
        return self._model(x)
    
    def getName(self) -> str:
        return "GRUModel"


class LSTMWithAttention(BaseTorchModel):
    """
    LSTM with self-attention mechanism.
    
    Adds attention to focus on important time steps.
    """
    
    def __init__(self, config: Optional[LSTMConfig] = None):
        """
        Initialize LSTM with Attention.
        
        Args:
            config: LSTM configuration
        """
        super().__init__(config or LSTMConfig())
        
    def build(self) -> "LSTMWithAttention":
        """Build the LSTM with Attention architecture."""
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        
        config = self.config
        
        class SelfAttention(nn.Module):
            """Self-attention layer."""
            
            def __init__(self, hidden_dim):
                super().__init__()
                self.attention = nn.Linear(hidden_dim, 1)
                
            def forward(self, lstm_output):
                # lstm_output: [batch, seq_len, hidden_dim]
                attention_weights = F.softmax(self.attention(lstm_output), dim=1)
                # attention_weights: [batch, seq_len, 1]
                
                context = (lstm_output * attention_weights).sum(dim=1)
                # context: [batch, hidden_dim]
                
                return context, attention_weights
        
        class LSTMAttentionNet(nn.Module):
            """LSTM with Attention network."""
            
            def __init__(self, config):
                super().__init__()
                
                self.lstm = nn.LSTM(
                    input_size=config.inputSize,
                    hidden_size=config.hiddenSize,
                    num_layers=config.numLayers,
                    batch_first=True,
                    bidirectional=config.bidirectional,
                    dropout=config.dropout if config.numLayers > 1 else 0
                )
                
                hidden_dim = config.hiddenSize * (2 if config.bidirectional else 1)
                self.attention = SelfAttention(hidden_dim)
                
                self.fc1 = nn.Linear(hidden_dim, 64)
                self.bn1 = nn.BatchNorm1d(64)
                self.dropout = nn.Dropout(config.dropout)
                self.fc2 = nn.Linear(64, config.outputDim)
                self.relu = nn.ReLU()
                
            def forward(self, x):
                lstm_out, _ = self.lstm(x)
                context, _ = self.attention(lstm_out)
                
                out = self.fc1(context)
                out = self.bn1(out)
                out = self.relu(out)
                out = self.dropout(out)
                out = self.fc2(out)
                
                return out
        
        self._model = LSTMAttentionNet(config)
        self._isBuilt = True
        
        return self
    
    def forward(self, x: Any) -> Any:
        """Forward pass for LSTM with Attention."""
        if self._model is None:
            self.build()
        return self._model(x)
    
    def getName(self) -> str:
        return "LSTMWithAttention"
