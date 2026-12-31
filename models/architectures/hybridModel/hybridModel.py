"""
Hybrid Model Architecture Module
=================================
Combined CNN-BiLSTM-Attention architectures for classification.
"""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import math
from dataclasses import dataclass, field

from ..baseModel import BaseTorchModel, ModelConfig, ModelInfo


@dataclass
class HybridConfig(ModelConfig):
    """Configuration for Hybrid CNN-BiLSTM-Attention architecture."""
    
    # CNN config
    convFilters: List[int] = field(default_factory=lambda: [32, 64, 128])
    kernelSizes: List[int] = field(default_factory=lambda: [3, 3, 3])
    poolSizes: List[int] = field(default_factory=lambda: [2, 2, 2])
    
    # LSTM config
    lstmHiddenSize: int = 128
    lstmNumLayers: int = 2
    bidirectional: bool = True
    
    # Attention config
    embedDim: int = 128
    numHeads: int = 8
    useAttention: bool = True


class CNNBiLSTMAttention(BaseTorchModel):
    """
    Hybrid CNN-BiLSTM-Attention Model.
    
    Combines:
    - CNN for local feature extraction
    - BiLSTM for temporal dependencies
    - Attention for feature weighting
    """
    
    def __init__(self, config: Optional[HybridConfig] = None):
        """
        Initialize CNN-BiLSTM-Attention model.
        
        Args:
            config: Hybrid model configuration
        """
        super().__init__(config or HybridConfig())
        
    def build(self) -> "CNNBiLSTMAttention":
        """Build the CNN-BiLSTM-Attention architecture."""
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        
        config = self.config
        
        class CNNBiLSTMAttentionNet(nn.Module):
            """Combined CNN-BiLSTM-Attention network."""
            
            def __init__(self, config):
                super().__init__()
                
                self.config = config
                
                # CNN layers
                self.conv_layers = nn.ModuleList()
                self.pool_layers = nn.ModuleList()
                self.bn_layers = nn.ModuleList()
                
                in_channels = config.inputDim
                for i, (filters, kernel, pool) in enumerate(zip(
                    config.convFilters, config.kernelSizes, config.poolSizes
                )):
                    self.conv_layers.append(nn.Conv1d(
                        in_channels, filters, kernel, padding=kernel // 2
                    ))
                    self.pool_layers.append(nn.MaxPool1d(pool))
                    self.bn_layers.append(nn.BatchNorm1d(filters))
                    in_channels = filters
                    
                cnn_out_dim = config.convFilters[-1]
                
                # BiLSTM layer
                self.lstm = nn.LSTM(
                    input_size=cnn_out_dim,
                    hidden_size=config.lstmHiddenSize,
                    num_layers=config.lstmNumLayers,
                    batch_first=True,
                    bidirectional=config.bidirectional,
                    dropout=config.dropout if config.lstmNumLayers > 1 else 0
                )
                
                lstm_out_dim = config.lstmHiddenSize * (2 if config.bidirectional else 1)
                
                # Attention layer
                if config.useAttention:
                    self.attention = nn.Linear(lstm_out_dim, 1)
                else:
                    self.attention = None
                    
                # Classification layers
                self.fc1 = nn.Linear(lstm_out_dim, 128)
                self.bn_fc1 = nn.BatchNorm1d(128)
                self.fc2 = nn.Linear(128, 64)
                self.bn_fc2 = nn.BatchNorm1d(64)
                self.fc3 = nn.Linear(64, config.outputDim)
                
                self.dropout = nn.Dropout(config.dropout)
                self.relu = nn.ReLU()
                
            def forward(self, x):
                # x: [batch, seq_len, features]
                
                # Permute for CNN: [batch, features, seq_len]
                x = x.permute(0, 2, 1)
                
                # CNN layers
                for conv, pool, bn in zip(self.conv_layers, self.pool_layers, self.bn_layers):
                    x = conv(x)
                    x = bn(x)
                    x = F.relu(x)
                    x = pool(x)
                    x = self.dropout(x)
                    
                # Permute for LSTM: [batch, seq_len, features]
                x = x.permute(0, 2, 1)
                
                # LSTM
                lstm_out, _ = self.lstm(x)
                
                # Attention
                if self.attention is not None:
                    attention_scores = self.attention(lstm_out)  # [batch, seq_len, 1]
                    attention_weights = F.softmax(attention_scores, dim=1)
                    context = (lstm_out * attention_weights).sum(dim=1)  # [batch, features]
                else:
                    context = lstm_out[:, -1, :]  # Last hidden state
                    
                # Classification
                out = self.fc1(context)
                out = self.bn_fc1(out)
                out = self.relu(out)
                out = self.dropout(out)
                
                out = self.fc2(out)
                out = self.bn_fc2(out)
                out = self.relu(out)
                out = self.dropout(out)
                
                out = self.fc3(out)
                
                return out
        
        self._model = CNNBiLSTMAttentionNet(config)
        self._isBuilt = True
        
        return self
    
    def forward(self, x: Any) -> Any:
        """Forward pass for CNN-BiLSTM-Attention."""
        if self._model is None:
            self.build()
        return self._model(x)
    
    def getName(self) -> str:
        return "CNNBiLSTMAttention"


class CNNTransformer(BaseTorchModel):
    """
    Hybrid CNN-Transformer Model.
    
    Combines:
    - CNN for local feature extraction
    - Transformer for global dependencies
    """
    
    def __init__(self, config: Optional[HybridConfig] = None):
        """
        Initialize CNN-Transformer model.
        
        Args:
            config: Hybrid model configuration
        """
        super().__init__(config or HybridConfig())
        
    def build(self) -> "CNNTransformer":
        """Build the CNN-Transformer architecture."""
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        
        config = self.config
        
        class CNNTransformerNet(nn.Module):
            """Combined CNN-Transformer network."""
            
            def __init__(self, config):
                super().__init__()
                
                self.config = config
                
                # CNN layers
                self.conv_layers = nn.ModuleList()
                self.pool_layers = nn.ModuleList()
                
                in_channels = config.inputDim
                for filters, kernel, pool in zip(
                    config.convFilters, config.kernelSizes, config.poolSizes
                ):
                    self.conv_layers.append(nn.Conv1d(
                        in_channels, filters, kernel, padding=kernel // 2
                    ))
                    self.pool_layers.append(nn.MaxPool1d(pool))
                    in_channels = filters
                    
                cnn_out_dim = config.convFilters[-1]
                
                # Project to transformer dimension
                self.proj = nn.Linear(cnn_out_dim, config.embedDim)
                
                # Transformer encoder
                encoder_layer = nn.TransformerEncoderLayer(
                    d_model=config.embedDim,
                    nhead=config.numHeads,
                    dim_feedforward=config.embedDim * 4,
                    dropout=config.dropout,
                    batch_first=True
                )
                
                self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
                
                # Classification layers
                self.fc1 = nn.Linear(config.embedDim, 64)
                self.fc2 = nn.Linear(64, config.outputDim)
                
                self.layer_norm = nn.LayerNorm(config.embedDim)
                self.dropout = nn.Dropout(config.dropout)
                self.relu = nn.ReLU()
                
            def forward(self, x):
                # x: [batch, seq_len, features]
                
                # Permute for CNN
                x = x.permute(0, 2, 1)
                
                # CNN layers
                for conv, pool in zip(self.conv_layers, self.pool_layers):
                    x = F.relu(conv(x))
                    x = pool(x)
                    x = self.dropout(x)
                    
                # Permute for Transformer
                x = x.permute(0, 2, 1)
                
                # Project to transformer dim
                x = self.proj(x)
                x = self.layer_norm(x)
                
                # Transformer
                x = self.transformer(x)
                
                # Pool and classify
                pooled = x.mean(dim=1)
                out = self.fc1(pooled)
                out = self.relu(out)
                out = self.dropout(out)
                out = self.fc2(out)
                
                return out
        
        self._model = CNNTransformerNet(config)
        self._isBuilt = True
        
        return self
    
    def forward(self, x: Any) -> Any:
        """Forward pass for CNN-Transformer."""
        if self._model is None:
            self.build()
        return self._model(x)
    
    def getName(self) -> str:
        return "CNNTransformer"


class ParallelHybrid(BaseTorchModel):
    """
    Parallel Hybrid Model.
    
    Runs CNN and LSTM branches in parallel and concatenates outputs.
    """
    
    def __init__(self, config: Optional[HybridConfig] = None):
        """
        Initialize Parallel Hybrid model.
        
        Args:
            config: Hybrid model configuration
        """
        super().__init__(config or HybridConfig())
        
    def build(self) -> "ParallelHybrid":
        """Build the Parallel Hybrid architecture."""
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        
        config = self.config
        
        class ParallelHybridNet(nn.Module):
            """Parallel CNN-LSTM network."""
            
            def __init__(self, config):
                super().__init__()
                
                # CNN branch
                self.cnn_conv1 = nn.Conv1d(config.inputDim, 64, 3, padding=1)
                self.cnn_conv2 = nn.Conv1d(64, 128, 3, padding=1)
                self.cnn_pool = nn.AdaptiveMaxPool1d(1)
                self.cnn_bn1 = nn.BatchNorm1d(64)
                self.cnn_bn2 = nn.BatchNorm1d(128)
                
                # LSTM branch
                self.lstm = nn.LSTM(
                    input_size=config.inputDim,
                    hidden_size=config.lstmHiddenSize,
                    num_layers=config.lstmNumLayers,
                    batch_first=True,
                    bidirectional=config.bidirectional,
                    dropout=config.dropout if config.lstmNumLayers > 1 else 0
                )
                
                lstm_out_dim = config.lstmHiddenSize * (2 if config.bidirectional else 1)
                
                # Fusion layers
                combined_dim = 128 + lstm_out_dim
                self.fc1 = nn.Linear(combined_dim, 128)
                self.bn1 = nn.BatchNorm1d(128)
                self.fc2 = nn.Linear(128, 64)
                self.bn2 = nn.BatchNorm1d(64)
                self.fc3 = nn.Linear(64, config.outputDim)
                
                self.dropout = nn.Dropout(config.dropout)
                self.relu = nn.ReLU()
                
            def forward(self, x):
                # CNN branch
                cnn_out = x.permute(0, 2, 1)
                cnn_out = self.cnn_conv1(cnn_out)
                cnn_out = self.cnn_bn1(cnn_out)
                cnn_out = F.relu(cnn_out)
                cnn_out = self.dropout(cnn_out)
                
                cnn_out = self.cnn_conv2(cnn_out)
                cnn_out = self.cnn_bn2(cnn_out)
                cnn_out = F.relu(cnn_out)
                cnn_out = self.cnn_pool(cnn_out).squeeze(-1)
                
                # LSTM branch
                lstm_out, _ = self.lstm(x)
                lstm_out = lstm_out[:, -1, :]
                
                # Concatenate
                combined = torch.cat([cnn_out, lstm_out], dim=1)
                
                # Classification
                out = self.fc1(combined)
                out = self.bn1(out)
                out = self.relu(out)
                out = self.dropout(out)
                
                out = self.fc2(out)
                out = self.bn2(out)
                out = self.relu(out)
                out = self.dropout(out)
                
                out = self.fc3(out)
                
                return out
        
        self._model = ParallelHybridNet(config)
        self._isBuilt = True
        
        return self
    
    def forward(self, x: Any) -> Any:
        """Forward pass for Parallel Hybrid."""
        if self._model is None:
            self.build()
        return self._model(x)
    
    def getName(self) -> str:
        return "ParallelHybrid"


class StackedHybrid(BaseTorchModel):
    """
    Stacked Hybrid Model.
    
    Stacks multiple hybrid blocks for deeper feature extraction.
    """
    
    def __init__(self, config: Optional[HybridConfig] = None):
        """
        Initialize Stacked Hybrid model.
        
        Args:
            config: Hybrid model configuration
        """
        super().__init__(config or HybridConfig())
        
    def build(self) -> "StackedHybrid":
        """Build the Stacked Hybrid architecture."""
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        
        config = self.config
        
        class HybridBlock(nn.Module):
            """Single CNN-LSTM block."""
            
            def __init__(self, in_dim, out_dim, hidden_dim, dropout):
                super().__init__()
                
                self.conv = nn.Conv1d(in_dim, out_dim, 3, padding=1)
                self.bn = nn.BatchNorm1d(out_dim)
                self.lstm = nn.LSTM(out_dim, hidden_dim, batch_first=True, bidirectional=True)
                self.proj = nn.Linear(hidden_dim * 2, out_dim)
                self.dropout = nn.Dropout(dropout)
                
            def forward(self, x):
                # CNN
                x_cnn = x.permute(0, 2, 1)
                x_cnn = self.conv(x_cnn)
                x_cnn = self.bn(x_cnn)
                x_cnn = F.relu(x_cnn)
                x_cnn = x_cnn.permute(0, 2, 1)
                
                # LSTM
                lstm_out, _ = self.lstm(x_cnn)
                lstm_out = self.proj(lstm_out)
                lstm_out = self.dropout(lstm_out)
                
                return lstm_out
        
        class StackedHybridNet(nn.Module):
            """Stacked hybrid blocks network."""
            
            def __init__(self, config):
                super().__init__()
                
                self.blocks = nn.ModuleList([
                    HybridBlock(config.inputDim, 64, 32, config.dropout),
                    HybridBlock(64, 128, 64, config.dropout),
                    HybridBlock(128, 256, 128, config.dropout)
                ])
                
                # Attention
                self.attention = nn.Linear(256, 1)
                
                # Classification
                self.fc1 = nn.Linear(256, 64)
                self.fc2 = nn.Linear(64, config.outputDim)
                
                self.dropout = nn.Dropout(config.dropout)
                self.relu = nn.ReLU()
                
            def forward(self, x):
                # Stacked blocks
                for block in self.blocks:
                    x = block(x)
                    
                # Attention pooling
                attn_scores = self.attention(x)
                attn_weights = F.softmax(attn_scores, dim=1)
                context = (x * attn_weights).sum(dim=1)
                
                # Classification
                out = self.fc1(context)
                out = self.relu(out)
                out = self.dropout(out)
                out = self.fc2(out)
                
                return out
        
        self._model = StackedHybridNet(config)
        self._isBuilt = True
        
        return self
    
    def forward(self, x: Any) -> Any:
        """Forward pass for Stacked Hybrid."""
        if self._model is None:
            self.build()
        return self._model(x)
    
    def getName(self) -> str:
        return "StackedHybrid"
