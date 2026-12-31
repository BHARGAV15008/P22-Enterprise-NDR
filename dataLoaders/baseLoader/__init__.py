"""
Base Loader Package
===================
Provides abstract base classes for data loading.
"""

from .baseLoader import BaseLoader, LoaderConfig, LoaderResult

__all__ = [
    "BaseLoader",
    "LoaderConfig", 
    "LoaderResult"
]
