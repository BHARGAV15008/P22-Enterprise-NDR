"""
Visualization Module
=====================
Visualization utilities for model evaluation.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import logging
from pathlib import Path
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class VisualizationConfig:
    """Configuration for visualizations."""
    
    figsize: Tuple[int, int] = (10, 8)
    dpi: int = 100
    style: str = "seaborn-v0_8-whitegrid"
    colormap: str = "viridis"
    fontScale: float = 1.2
    saveFig: bool = True
    showFig: bool = True
    outputDir: str = "outputs/visualizations"
    fileFormat: str = "png"
    
    # Colors
    primaryColor: str = "#2196F3"
    secondaryColor: str = "#FF9800"
    positiveColor: str = "#4CAF50"
    negativeColor: str = "#F44336"


class BaseVisualizer(ABC):
    """
    Abstract base class for visualizers.
    """
    
    def __init__(self, config: Optional[VisualizationConfig] = None):
        """
        Initialize visualizer.
        
        Args:
            config: Visualization configuration
        """
        self.config = config or VisualizationConfig()
        self._setupStyle()
        
    def _setupStyle(self) -> None:
        """Setup matplotlib style."""
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns
            
            plt.style.use(self.config.style)
            sns.set_context("notebook", font_scale=self.config.fontScale)
        except Exception as e:
            logger.warning(f"Could not set style: {e}")
            
    def _saveFigure(
        self,
        fig,
        filename: str,
        subdir: Optional[str] = None
    ) -> Optional[str]:
        """
        Save figure to file.
        
        Args:
            fig: Matplotlib figure
            filename: Output filename
            subdir: Optional subdirectory
            
        Returns:
            Path to saved figure
        """
        if not self.config.saveFig:
            return None
            
        outputDir = Path(self.config.outputDir)
        if subdir:
            outputDir = outputDir / subdir
        outputDir.mkdir(parents=True, exist_ok=True)
        
        filepath = outputDir / f"{filename}.{self.config.fileFormat}"
        fig.savefig(filepath, dpi=self.config.dpi, bbox_inches="tight")
        logger.info(f"Saved figure to {filepath}")
        
        return str(filepath)
    
    @abstractmethod
    def plot(self, *args, **kwargs):
        """Create visualization."""
        pass
    
    @abstractmethod
    def getName(self) -> str:
        """Get visualizer name."""
        pass
