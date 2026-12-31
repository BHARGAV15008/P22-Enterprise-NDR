"""
CNN Model Package
==================
CNN architectures for traffic classification.
"""

from .cnnModel import (
    CNNConfig,
    CNN1D,
    CNN2D,
    ResidualCNN,
    DilatedCNN
)

__all__ = [
    "CNNConfig",
    "CNN1D",
    "CNN2D",
    "ResidualCNN",
    "DilatedCNN"
]
