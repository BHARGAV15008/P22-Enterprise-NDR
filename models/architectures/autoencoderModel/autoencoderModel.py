"""
Autoencoder Model Architecture Module
======================================
Autoencoder architectures for anomaly detection and unsupervised learning.
"""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from dataclasses import dataclass, field

from ..baseModel import BaseTorchModel, ModelConfig, ModelInfo


@dataclass
class AutoencoderConfig(ModelConfig):
    """Configuration for Autoencoder architecture."""
    
    encoderDims: List[int] = field(default_factory=lambda: [256, 128, 64])
    decoderDims: List[int] = field(default_factory=lambda: [64, 128, 256])
    latentDim: int = 32
    isVariational: bool = False
    reconstructionLoss: str = "mse"  # "mse", "bce"
    useClassifier: bool = True


class VanillaAutoencoder(BaseTorchModel):
    """
    Vanilla Autoencoder.
    
    Standard encoder-decoder architecture for reconstruction.
    """
    
    def __init__(self, config: Optional[AutoencoderConfig] = None):
        """
        Initialize Vanilla Autoencoder.
        
        Args:
            config: Autoencoder configuration
        """
        super().__init__(config or AutoencoderConfig())
        
    def build(self) -> "VanillaAutoencoder":
        """Build the Autoencoder architecture."""
        import torch
        import torch.nn as nn
        
        config = self.config
        
        class AutoencoderNet(nn.Module):
            """Vanilla Autoencoder network."""
            
            def __init__(self, config):
                super().__init__()
                
                # Encoder
                encoder_layers = []
                in_dim = config.inputDim
                for dim in config.encoderDims:
                    encoder_layers.extend([
                        nn.Linear(in_dim, dim),
                        nn.BatchNorm1d(dim),
                        nn.ReLU(),
                        nn.Dropout(config.dropout)
                    ])
                    in_dim = dim
                    
                encoder_layers.append(nn.Linear(in_dim, config.latentDim))
                self.encoder = nn.Sequential(*encoder_layers)
                
                # Decoder
                decoder_layers = []
                in_dim = config.latentDim
                for dim in config.decoderDims:
                    decoder_layers.extend([
                        nn.Linear(in_dim, dim),
                        nn.BatchNorm1d(dim),
                        nn.ReLU(),
                        nn.Dropout(config.dropout)
                    ])
                    in_dim = dim
                    
                decoder_layers.append(nn.Linear(in_dim, config.inputDim))
                self.decoder = nn.Sequential(*decoder_layers)
                
                # Classifier (optional)
                if config.useClassifier:
                    self.classifier = nn.Sequential(
                        nn.Linear(config.latentDim, 64),
                        nn.ReLU(),
                        nn.Dropout(config.dropout),
                        nn.Linear(64, config.outputDim)
                    )
                else:
                    self.classifier = None
                    
            def encode(self, x):
                return self.encoder(x)
            
            def decode(self, z):
                return self.decoder(z)
            
            def forward(self, x, return_reconstruction=False):
                # Flatten if sequence
                original_shape = x.shape
                if len(x.shape) == 3:
                    x = x.view(x.size(0), -1)
                    
                # Encode
                z = self.encode(x)
                
                # Decode
                x_reconstructed = self.decode(z)
                
                if return_reconstruction:
                    return x_reconstructed, z
                    
                # Classify
                if self.classifier is not None:
                    return self.classifier(z)
                else:
                    return x_reconstructed
        
        self._model = AutoencoderNet(config)
        self._isBuilt = True
        
        return self
    
    def forward(self, x: Any, return_reconstruction: bool = False) -> Any:
        """Forward pass for Autoencoder."""
        if self._model is None:
            self.build()
        return self._model(x, return_reconstruction)
    
    def getEncoder(self):
        """Get the encoder part of the autoencoder."""
        return self._model.encoder if self._model else None
    
    def getDecoder(self):
        """Get the decoder part of the autoencoder."""
        return self._model.decoder if self._model else None
    
    def getName(self) -> str:
        return "VanillaAutoencoder"


class VariationalAutoencoder(BaseTorchModel):
    """
    Variational Autoencoder (VAE).
    
    Probabilistic autoencoder with latent space regularization.
    """
    
    def __init__(self, config: Optional[AutoencoderConfig] = None):
        """
        Initialize Variational Autoencoder.
        
        Args:
            config: Autoencoder configuration
        """
        config = config or AutoencoderConfig()
        config.isVariational = True
        super().__init__(config)
        
    def build(self) -> "VariationalAutoencoder":
        """Build the VAE architecture."""
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        
        config = self.config
        
        class VAENet(nn.Module):
            """Variational Autoencoder network."""
            
            def __init__(self, config):
                super().__init__()
                
                self.config = config
                
                # Encoder
                encoder_layers = []
                in_dim = config.inputDim
                for dim in config.encoderDims:
                    encoder_layers.extend([
                        nn.Linear(in_dim, dim),
                        nn.BatchNorm1d(dim),
                        nn.ReLU(),
                        nn.Dropout(config.dropout)
                    ])
                    in_dim = dim
                    
                self.encoder = nn.Sequential(*encoder_layers)
                
                # Latent space
                self.fc_mu = nn.Linear(in_dim, config.latentDim)
                self.fc_logvar = nn.Linear(in_dim, config.latentDim)
                
                # Decoder
                decoder_layers = [nn.Linear(config.latentDim, config.decoderDims[0])]
                for i in range(len(config.decoderDims) - 1):
                    decoder_layers.extend([
                        nn.BatchNorm1d(config.decoderDims[i]),
                        nn.ReLU(),
                        nn.Dropout(config.dropout),
                        nn.Linear(config.decoderDims[i], config.decoderDims[i + 1])
                    ])
                    
                decoder_layers.extend([
                    nn.BatchNorm1d(config.decoderDims[-1]),
                    nn.ReLU(),
                    nn.Linear(config.decoderDims[-1], config.inputDim)
                ])
                
                self.decoder = nn.Sequential(*decoder_layers)
                
                # Classifier
                if config.useClassifier:
                    self.classifier = nn.Sequential(
                        nn.Linear(config.latentDim, 64),
                        nn.ReLU(),
                        nn.Dropout(config.dropout),
                        nn.Linear(64, config.outputDim)
                    )
                else:
                    self.classifier = None
                    
            def encode(self, x):
                h = self.encoder(x)
                mu = self.fc_mu(h)
                logvar = self.fc_logvar(h)
                return mu, logvar
            
            def reparameterize(self, mu, logvar):
                std = torch.exp(0.5 * logvar)
                eps = torch.randn_like(std)
                return mu + eps * std
            
            def decode(self, z):
                return self.decoder(z)
            
            def forward(self, x, return_all=False):
                # Flatten if sequence
                if len(x.shape) == 3:
                    x = x.view(x.size(0), -1)
                    
                # Encode
                mu, logvar = self.encode(x)
                z = self.reparameterize(mu, logvar)
                
                # Decode
                x_reconstructed = self.decode(z)
                
                if return_all:
                    return x_reconstructed, mu, logvar, z
                    
                # Classify
                if self.classifier is not None:
                    return self.classifier(z)
                else:
                    return x_reconstructed, mu, logvar
        
        self._model = VAENet(config)
        self._isBuilt = True
        
        return self
    
    def forward(self, x: Any, return_all: bool = False) -> Any:
        """Forward pass for VAE."""
        if self._model is None:
            self.build()
        return self._model(x, return_all)
    
    def vaeLoss(self, x_reconstructed: Any, x: Any, mu: Any, logvar: Any) -> Any:
        """
        Compute VAE loss.
        
        Args:
            x_reconstructed: Reconstructed input
            x: Original input
            mu: Latent mean
            logvar: Latent log variance
            
        Returns:
            Total loss
        """
        import torch.nn.functional as F
        
        # Reconstruction loss
        recon_loss = F.mse_loss(x_reconstructed, x, reduction='sum')
        
        # KL divergence
        kl_loss = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum()
        
        return recon_loss + kl_loss
    
    def getName(self) -> str:
        return "VariationalAutoencoder"


class ConvAutoencoder(BaseTorchModel):
    """
    Convolutional Autoencoder.
    
    Uses 1D convolutions for sequence data.
    """
    
    def __init__(self, config: Optional[AutoencoderConfig] = None):
        """
        Initialize Convolutional Autoencoder.
        
        Args:
            config: Autoencoder configuration
        """
        super().__init__(config or AutoencoderConfig())
        
    def build(self) -> "ConvAutoencoder":
        """Build the Convolutional Autoencoder architecture."""
        import torch
        import torch.nn as nn
        
        config = self.config
        
        class ConvAENet(nn.Module):
            """Convolutional Autoencoder network."""
            
            def __init__(self, config):
                super().__init__()
                
                # Encoder
                self.encoder = nn.Sequential(
                    nn.Conv1d(config.inputDim, 64, 3, stride=2, padding=1),
                    nn.BatchNorm1d(64),
                    nn.ReLU(),
                    nn.Conv1d(64, 128, 3, stride=2, padding=1),
                    nn.BatchNorm1d(128),
                    nn.ReLU(),
                    nn.Conv1d(128, 256, 3, stride=2, padding=1),
                    nn.BatchNorm1d(256),
                    nn.ReLU()
                )
                
                self.flatten = nn.Flatten()
                
                # Decoder
                self.decoder = nn.Sequential(
                    nn.ConvTranspose1d(256, 128, 3, stride=2, padding=1, output_padding=1),
                    nn.BatchNorm1d(128),
                    nn.ReLU(),
                    nn.ConvTranspose1d(128, 64, 3, stride=2, padding=1, output_padding=1),
                    nn.BatchNorm1d(64),
                    nn.ReLU(),
                    nn.ConvTranspose1d(64, config.inputDim, 3, stride=2, padding=1, output_padding=1)
                )
                
                # Classifier
                if config.useClassifier:
                    self.global_pool = nn.AdaptiveAvgPool1d(1)
                    self.classifier = nn.Sequential(
                        nn.Linear(256, 64),
                        nn.ReLU(),
                        nn.Dropout(config.dropout),
                        nn.Linear(64, config.outputDim)
                    )
                else:
                    self.global_pool = None
                    self.classifier = None
                    
            def encode(self, x):
                # x: [batch, seq_len, features]
                x = x.permute(0, 2, 1)  # [batch, features, seq_len]
                return self.encoder(x)
            
            def decode(self, z):
                x = self.decoder(z)
                return x.permute(0, 2, 1)  # [batch, seq_len, features]
            
            def forward(self, x, return_reconstruction=False):
                z = self.encode(x)
                x_reconstructed = self.decode(z)
                
                if return_reconstruction:
                    return x_reconstructed, z
                    
                if self.classifier is not None:
                    pooled = self.global_pool(z).squeeze(-1)
                    return self.classifier(pooled)
                else:
                    return x_reconstructed
        
        self._model = ConvAENet(config)
        self._isBuilt = True
        
        return self
    
    def forward(self, x: Any, return_reconstruction: bool = False) -> Any:
        """Forward pass for Convolutional Autoencoder."""
        if self._model is None:
            self.build()
        return self._model(x, return_reconstruction)
    
    def getName(self) -> str:
        return "ConvAutoencoder"


class AnomalyAutoencoder(BaseTorchModel):
    """
    Autoencoder for Anomaly Detection.
    
    Uses reconstruction error as anomaly score.
    """
    
    def __init__(self, config: Optional[AutoencoderConfig] = None):
        """
        Initialize Anomaly Autoencoder.
        
        Args:
            config: Autoencoder configuration
        """
        config = config or AutoencoderConfig()
        config.useClassifier = False
        super().__init__(config)
        self._threshold = None
        
    def build(self) -> "AnomalyAutoencoder":
        """Build the Anomaly Autoencoder architecture."""
        import torch
        import torch.nn as nn
        
        config = self.config
        
        class AnomalyAENet(nn.Module):
            """Anomaly detection autoencoder network."""
            
            def __init__(self, config):
                super().__init__()
                
                # Deep encoder
                self.encoder = nn.Sequential(
                    nn.Linear(config.inputDim, 256),
                    nn.BatchNorm1d(256),
                    nn.ReLU(),
                    nn.Dropout(config.dropout),
                    nn.Linear(256, 128),
                    nn.BatchNorm1d(128),
                    nn.ReLU(),
                    nn.Dropout(config.dropout),
                    nn.Linear(128, 64),
                    nn.BatchNorm1d(64),
                    nn.ReLU(),
                    nn.Linear(64, config.latentDim)
                )
                
                # Deep decoder
                self.decoder = nn.Sequential(
                    nn.Linear(config.latentDim, 64),
                    nn.BatchNorm1d(64),
                    nn.ReLU(),
                    nn.Dropout(config.dropout),
                    nn.Linear(64, 128),
                    nn.BatchNorm1d(128),
                    nn.ReLU(),
                    nn.Dropout(config.dropout),
                    nn.Linear(128, 256),
                    nn.BatchNorm1d(256),
                    nn.ReLU(),
                    nn.Linear(256, config.inputDim)
                )
                
            def encode(self, x):
                return self.encoder(x)
            
            def decode(self, z):
                return self.decoder(z)
            
            def forward(self, x):
                # Flatten if sequence
                original_shape = x.shape
                if len(x.shape) == 3:
                    x = x.view(x.size(0), -1)
                    
                z = self.encode(x)
                x_reconstructed = self.decode(z)
                return x_reconstructed
            
            def reconstructionError(self, x, x_reconstructed):
                """Compute reconstruction error."""
                if len(x.shape) == 3:
                    x = x.view(x.size(0), -1)
                return ((x - x_reconstructed) ** 2).mean(dim=1)
        
        self._model = AnomalyAENet(config)
        self._isBuilt = True
        
        return self
    
    def forward(self, x: Any) -> Any:
        """Forward pass for Anomaly Autoencoder."""
        if self._model is None:
            self.build()
        return self._model(x)
    
    def getAnomalyScores(self, x: Any) -> Any:
        """
        Compute anomaly scores based on reconstruction error.
        
        Args:
            x: Input data
            
        Returns:
            Reconstruction error per sample
        """
        if self._model is None:
            self.build()
            
        x_reconstructed = self._model(x)
        if len(x.shape) == 3:
            x_flat = x.view(x.size(0), -1)
        else:
            x_flat = x
        return self._model.reconstructionError(x_flat, x_reconstructed)
    
    def fitThreshold(self, x: Any, percentile: float = 95.0) -> float:
        """
        Fit anomaly threshold using training data.
        
        Args:
            x: Normal training data
            percentile: Percentile for threshold
            
        Returns:
            Threshold value
        """
        scores = self.getAnomalyScores(x)
        self._threshold = np.percentile(scores.detach().cpu().numpy(), percentile)
        return self._threshold
    
    def predict(self, x: Any) -> Any:
        """
        Predict if samples are anomalies.
        
        Args:
            x: Input data
            
        Returns:
            Binary predictions (1 = anomaly)
        """
        if self._threshold is None:
            raise ValueError("Call fitThreshold first")
            
        scores = self.getAnomalyScores(x)
        return (scores > self._threshold).long()
    
    def getName(self) -> str:
        return "AnomalyAutoencoder"
