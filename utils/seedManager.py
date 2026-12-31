"""
Seed Manager Module
Manages random seeds for reproducibility across all libraries
"""

import random
import numpy as np
import torch
import logging
from typing import Optional

logger = logging.getLogger(__name__)


class SeedManager:
    """
    Enterprise-level seed management for reproducibility
    """
    
    def __init__(self, seed: int = 42):
        """
        Initialize seed manager
        
        Args:
            seed: Random seed value
        """
        self.seed = seed
        self.setSeed(seed)
    
    def setSeed(self, seed: int):
        """
        Set seed for all random number generators
        
        Args:
            seed: Seed value
        """
        self.seed = seed
        
        # Python random
        random.seed(seed)
        logger.debug(f"Set Python random seed: {seed}")
        
        # NumPy
        np.random.seed(seed)
        logger.debug(f"Set NumPy seed: {seed}")
        
        # PyTorch
        torch.manual_seed(seed)
        logger.debug(f"Set PyTorch CPU seed: {seed}")
        
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            logger.debug(f"Set PyTorch CUDA seed: {seed}")
        
        logger.info(f"All random seeds set to: {seed}")
    
    def setDeterministic(self, enabled: bool = True):
        """
        Enable/disable deterministic behavior in PyTorch
        Note: This may impact performance
        
        Args:
            enabled: Whether to enable deterministic mode
        """
        if enabled:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            logger.info("Deterministic mode enabled (may reduce performance)")
        else:
            torch.backends.cudnn.deterministic = False
            torch.backends.cudnn.benchmark = True
            logger.info("Deterministic mode disabled (performance optimized)")
    
    def getSeed(self) -> int:
        """
        Get current seed value
        
        Returns:
            Current seed
        """
        return self.seed
    
    def resetSeed(self):
        """Reset seed to initial value"""
        self.setSeed(self.seed)
        logger.info(f"Seed reset to: {self.seed}")
    
    def setLibrarySeeds(self, **kwargs):
        """
        Set seeds for specific libraries
        
        Args:
            **kwargs: Library-specific seed values
                - pythonSeed: Python random seed
                - numpySeed: NumPy seed
                - torchSeed: PyTorch seed
        """
        if 'pythonSeed' in kwargs:
            random.seed(kwargs['pythonSeed'])
            logger.debug(f"Set Python seed: {kwargs['pythonSeed']}")
        
        if 'numpySeed' in kwargs:
            np.random.seed(kwargs['numpySeed'])
            logger.debug(f"Set NumPy seed: {kwargs['numpySeed']}")
        
        if 'torchSeed' in kwargs:
            torch.manual_seed(kwargs['torchSeed'])
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(kwargs['torchSeed'])
            logger.debug(f"Set PyTorch seed: {kwargs['torchSeed']}")


# Singleton instance
_seedManagerInstance: Optional[SeedManager] = None


def getSeedManager(seed: int = 42) -> SeedManager:
    """
    Get singleton instance of SeedManager
    
    Args:
        seed: Initial seed value
        
    Returns:
        SeedManager instance
    """
    global _seedManagerInstance
    
    if _seedManagerInstance is None:
        _seedManagerInstance = SeedManager(seed)
    
    return _seedManagerInstance


def seedEverything(seed: int = 42, deterministic: bool = False):
    """
    Convenience function to seed everything
    
    Args:
        seed: Seed value
        deterministic: Whether to enable deterministic mode
    """
    manager = getSeedManager(seed)
    manager.setSeed(seed)
    manager.setDeterministic(deterministic)
