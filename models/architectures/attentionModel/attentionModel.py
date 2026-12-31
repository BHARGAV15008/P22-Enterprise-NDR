"""
Attention Model Architecture Module
====================================
Attention and Transformer architectures for classification.
"""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import math
from dataclasses import dataclass, field

from ..baseModel import BaseTorchModel, ModelConfig, ModelInfo


@dataclass
class AttentionConfig(ModelConfig):
    """Configuration for Attention/Transformer architecture."""
    
    embedDim: int = 128
    numHeads: int = 8
    numLayers: int = 4
    ffnDim: int = 512
    maxSeqLen: int = 100
    usePositionalEncoding: bool = True
    preNorm: bool = True
    poolingMethod: str = "cls"  # "cls", "mean", "max"


class MultiHeadAttention(BaseTorchModel):
    """
    Multi-Head Attention mechanism.
    
    Learns multiple attention patterns in parallel.
    """
    
    def __init__(self, config: Optional[AttentionConfig] = None):
        """
        Initialize Multi-Head Attention.
        
        Args:
            config: Attention configuration
        """
        super().__init__(config or AttentionConfig())
        
    def build(self) -> "MultiHeadAttention":
        """Build the Multi-Head Attention architecture."""
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        
        config = self.config
        
        class MultiHeadAttentionNet(nn.Module):
            """Multi-Head Attention network."""
            
            def __init__(self, config):
                super().__init__()
                
                self.embed_dim = config.embedDim
                self.num_heads = config.numHeads
                self.head_dim = config.embedDim // config.numHeads
                
                assert self.head_dim * config.numHeads == config.embedDim, \
                    "embedDim must be divisible by numHeads"
                
                # Input projection
                self.input_proj = nn.Linear(config.inputDim, config.embedDim)
                
                # Q, K, V projections
                self.q_proj = nn.Linear(config.embedDim, config.embedDim)
                self.k_proj = nn.Linear(config.embedDim, config.embedDim)
                self.v_proj = nn.Linear(config.embedDim, config.embedDim)
                self.out_proj = nn.Linear(config.embedDim, config.embedDim)
                
                # Output layers
                self.layer_norm = nn.LayerNorm(config.embedDim)
                self.fc1 = nn.Linear(config.embedDim, 64)
                self.fc2 = nn.Linear(64, config.outputDim)
                self.dropout = nn.Dropout(config.dropout)
                self.relu = nn.ReLU()
                
            def forward(self, x):
                # x: [batch, seq_len, features]
                batch_size, seq_len, _ = x.shape
                
                # Project to embedding dimension
                x = self.input_proj(x)
                
                # Compute Q, K, V
                Q = self.q_proj(x)
                K = self.k_proj(x)
                V = self.v_proj(x)
                
                # Reshape for multi-head attention
                Q = Q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
                K = K.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
                V = V.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
                
                # Scaled dot-product attention
                scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
                attention_weights = F.softmax(scores, dim=-1)
                attention_weights = self.dropout(attention_weights)
                
                # Apply attention to values
                context = torch.matmul(attention_weights, V)
                
                # Reshape back
                context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.embed_dim)
                
                # Output projection
                output = self.out_proj(context)
                output = self.layer_norm(output + x)  # Residual
                
                # Pool over sequence
                pooled = output.mean(dim=1)
                
                # Classification layers
                out = self.fc1(pooled)
                out = self.relu(out)
                out = self.dropout(out)
                out = self.fc2(out)
                
                return out
        
        self._model = MultiHeadAttentionNet(config)
        self._isBuilt = True
        
        return self
    
    def forward(self, x: Any) -> Any:
        """Forward pass for Multi-Head Attention."""
        if self._model is None:
            self.build()
        return self._model(x)
    
    def getName(self) -> str:
        return "MultiHeadAttention"


class TransformerEncoder(BaseTorchModel):
    """
    Transformer Encoder for sequence classification.
    
    Uses stacked self-attention layers.
    """
    
    def __init__(self, config: Optional[AttentionConfig] = None):
        """
        Initialize Transformer Encoder.
        
        Args:
            config: Attention configuration
        """
        super().__init__(config or AttentionConfig())
        
    def build(self) -> "TransformerEncoder":
        """Build the Transformer Encoder architecture."""
        import torch
        import torch.nn as nn
        
        config = self.config
        
        class PositionalEncoding(nn.Module):
            """Positional encoding for transformer."""
            
            def __init__(self, d_model, max_len=5000):
                super().__init__()
                
                pe = torch.zeros(max_len, d_model)
                position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
                div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
                
                pe[:, 0::2] = torch.sin(position * div_term)
                pe[:, 1::2] = torch.cos(position * div_term)
                pe = pe.unsqueeze(0)
                
                self.register_buffer('pe', pe)
                
            def forward(self, x):
                return x + self.pe[:, :x.size(1)]
        
        class TransformerEncoderNet(nn.Module):
            """Transformer Encoder network."""
            
            def __init__(self, config):
                super().__init__()
                
                self.config = config
                
                # Input embedding
                self.input_embed = nn.Linear(config.inputDim, config.embedDim)
                
                # Positional encoding
                if config.usePositionalEncoding:
                    self.pos_encoder = PositionalEncoding(config.embedDim, config.maxSeqLen)
                else:
                    self.pos_encoder = None
                    
                # CLS token
                if config.poolingMethod == "cls":
                    self.cls_token = nn.Parameter(torch.zeros(1, 1, config.embedDim))
                    
                # Transformer encoder layers
                encoder_layer = nn.TransformerEncoderLayer(
                    d_model=config.embedDim,
                    nhead=config.numHeads,
                    dim_feedforward=config.ffnDim,
                    dropout=config.dropout,
                    batch_first=True,
                    norm_first=config.preNorm
                )
                
                self.transformer_encoder = nn.TransformerEncoder(
                    encoder_layer,
                    num_layers=config.numLayers
                )
                
                # Output layers
                self.layer_norm = nn.LayerNorm(config.embedDim)
                self.fc1 = nn.Linear(config.embedDim, 64)
                self.fc2 = nn.Linear(64, config.outputDim)
                self.dropout = nn.Dropout(config.dropout)
                self.relu = nn.ReLU()
                
            def forward(self, x):
                batch_size = x.shape[0]
                
                # Input embedding
                x = self.input_embed(x)
                
                # Add CLS token
                if self.config.poolingMethod == "cls":
                    cls_tokens = self.cls_token.expand(batch_size, -1, -1)
                    x = torch.cat([cls_tokens, x], dim=1)
                    
                # Add positional encoding
                if self.pos_encoder is not None:
                    x = self.pos_encoder(x)
                    
                # Apply dropout
                x = self.dropout(x)
                
                # Transformer encoder
                x = self.transformer_encoder(x)
                x = self.layer_norm(x)
                
                # Pooling
                if self.config.poolingMethod == "cls":
                    pooled = x[:, 0]
                elif self.config.poolingMethod == "mean":
                    pooled = x.mean(dim=1)
                elif self.config.poolingMethod == "max":
                    pooled = x.max(dim=1)[0]
                else:
                    pooled = x[:, 0]
                    
                # Classification
                out = self.fc1(pooled)
                out = self.relu(out)
                out = self.dropout(out)
                out = self.fc2(out)
                
                return out
        
        self._model = TransformerEncoderNet(config)
        self._isBuilt = True
        
        return self
    
    def forward(self, x: Any) -> Any:
        """Forward pass for Transformer Encoder."""
        if self._model is None:
            self.build()
        return self._model(x)
    
    def getName(self) -> str:
        return "TransformerEncoder"


class SelfAttentionClassifier(BaseTorchModel):
    """
    Simple Self-Attention classifier.
    
    Single attention layer with classification head.
    """
    
    def __init__(self, config: Optional[AttentionConfig] = None):
        """
        Initialize Self-Attention Classifier.
        
        Args:
            config: Attention configuration
        """
        super().__init__(config or AttentionConfig())
        
    def build(self) -> "SelfAttentionClassifier":
        """Build the Self-Attention architecture."""
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        
        config = self.config
        
        class SelfAttentionNet(nn.Module):
            """Self-Attention classifier network."""
            
            def __init__(self, config):
                super().__init__()
                
                # Attention layer
                self.attention = nn.Linear(config.inputDim, 1)
                
                # Classification layers
                self.fc1 = nn.Linear(config.inputDim, 128)
                self.bn1 = nn.BatchNorm1d(128)
                self.fc2 = nn.Linear(128, 64)
                self.bn2 = nn.BatchNorm1d(64)
                self.fc3 = nn.Linear(64, config.outputDim)
                
                self.dropout = nn.Dropout(config.dropout)
                self.relu = nn.ReLU()
                
            def forward(self, x):
                # x: [batch, seq_len, features]
                
                # Compute attention weights
                attention_scores = self.attention(x)  # [batch, seq_len, 1]
                attention_weights = F.softmax(attention_scores, dim=1)
                
                # Apply attention
                context = (x * attention_weights).sum(dim=1)  # [batch, features]
                
                # Classification
                out = self.fc1(context)
                out = self.bn1(out)
                out = self.relu(out)
                out = self.dropout(out)
                
                out = self.fc2(out)
                out = self.bn2(out)
                out = self.relu(out)
                out = self.dropout(out)
                
                out = self.fc3(out)
                
                return out
        
        self._model = SelfAttentionNet(config)
        self._isBuilt = True
        
        return self
    
    def forward(self, x: Any) -> Any:
        """Forward pass for Self-Attention Classifier."""
        if self._model is None:
            self.build()
        return self._model(x)
    
    def getName(self) -> str:
        return "SelfAttentionClassifier"


class CrossAttention(BaseTorchModel):
    """
    Cross-Attention mechanism.
    
    Attends between two different sequences.
    """
    
    def __init__(self, config: Optional[AttentionConfig] = None):
        """
        Initialize Cross-Attention.
        
        Args:
            config: Attention configuration
        """
        super().__init__(config or AttentionConfig())
        
    def build(self) -> "CrossAttention":
        """Build the Cross-Attention architecture."""
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        
        config = self.config
        
        class CrossAttentionNet(nn.Module):
            """Cross-Attention network."""
            
            def __init__(self, config):
                super().__init__()
                
                self.embed_dim = config.embedDim
                self.num_heads = config.numHeads
                
                # Query projection (from sequence 1)
                self.q_proj = nn.Linear(config.inputDim, config.embedDim)
                # Key, Value projection (from sequence 2)
                self.k_proj = nn.Linear(config.inputDim, config.embedDim)
                self.v_proj = nn.Linear(config.inputDim, config.embedDim)
                
                self.out_proj = nn.Linear(config.embedDim, config.embedDim)
                
                # Multi-head attention
                self.mha = nn.MultiheadAttention(
                    embed_dim=config.embedDim,
                    num_heads=config.numHeads,
                    dropout=config.dropout,
                    batch_first=True
                )
                
                # Classification
                self.fc1 = nn.Linear(config.embedDim, 64)
                self.fc2 = nn.Linear(64, config.outputDim)
                self.layer_norm = nn.LayerNorm(config.embedDim)
                self.dropout = nn.Dropout(config.dropout)
                self.relu = nn.ReLU()
                
            def forward(self, x):
                # For single input, split into query and key-value
                mid = x.shape[1] // 2
                query = x[:, :mid, :]
                key_value = x[:, mid:, :]
                
                # Project
                Q = self.q_proj(query)
                K = self.k_proj(key_value)
                V = self.v_proj(key_value)
                
                # Cross-attention
                attn_output, _ = self.mha(Q, K, V)
                attn_output = self.layer_norm(attn_output)
                
                # Pool
                pooled = attn_output.mean(dim=1)
                
                # Classify
                out = self.fc1(pooled)
                out = self.relu(out)
                out = self.dropout(out)
                out = self.fc2(out)
                
                return out
        
        self._model = CrossAttentionNet(config)
        self._isBuilt = True
        
        return self
    
    def forward(self, x: Any) -> Any:
        """Forward pass for Cross-Attention."""
        if self._model is None:
            self.build()
        return self._model(x)
    
    def getName(self) -> str:
        return "CrossAttention"
