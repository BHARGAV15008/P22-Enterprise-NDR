"""
Metrics Visualization Module
=============================
Visualizations for model performance metrics.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import logging

from encryptedTrafficIDS.evaluation.visualization.baseVisualization import (
    VisualizationConfig, BaseVisualizer
)

logger = logging.getLogger(__name__)


class MetricsBarVisualizer(BaseVisualizer):
    """
    Metrics Bar Chart Visualizer.
    
    Creates bar charts for metrics comparison.
    """
    
    def plot(
        self,
        metrics: Dict[str, float],
        title: str = "Model Performance Metrics",
        filename: str = "metrics_bar"
    ):
        """
        Plot metrics as bar chart.
        
        Args:
            metrics: Dictionary of metric name -> value
            title: Plot title
            filename: Output filename
            
        Returns:
            Matplotlib figure
        """
        import matplotlib.pyplot as plt
        
        fig, ax = plt.subplots(figsize=self.config.figsize)
        
        names = list(metrics.keys())
        values = list(metrics.values())
        
        # Color bars based on value
        colors = [
            self.config.positiveColor if v >= 0.8 else
            self.config.secondaryColor if v >= 0.6 else
            self.config.negativeColor
            for v in values
        ]
        
        bars = ax.bar(names, values, color=colors, edgecolor="white", linewidth=1.5)
        
        # Add value labels
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{value:.3f}",
                ha="center", va="bottom",
                fontsize=10, fontweight="bold"
            )
            
        ax.set_ylim(0, 1.1)
        ax.set_xlabel("Metric", fontsize=12)
        ax.set_ylabel("Score", fontsize=12)
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.tick_params(axis="x", rotation=45)
        ax.grid(True, alpha=0.3, axis="y")
        
        # Add threshold lines
        ax.axhline(y=0.8, color="green", linestyle="--", alpha=0.5, label="Good (0.8)")
        ax.axhline(y=0.6, color="orange", linestyle="--", alpha=0.5, label="Fair (0.6)")
        ax.legend(loc="lower right")
        
        plt.tight_layout()
        
        self._saveFigure(fig, filename, "metrics")
        
        if self.config.showFig:
            plt.show()
        else:
            plt.close()
            
        return fig
    
    def plotComparison(
        self,
        modelsMetrics: Dict[str, Dict[str, float]],
        title: str = "Model Comparison",
        filename: str = "model_comparison"
    ):
        """
        Plot grouped bar chart comparing multiple models.
        
        Args:
            modelsMetrics: Dictionary of model_name -> {metric: value}
            title: Plot title
            filename: Output filename
            
        Returns:
            Matplotlib figure
        """
        import matplotlib.pyplot as plt
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        modelNames = list(modelsMetrics.keys())
        metricNames = list(modelsMetrics[modelNames[0]].keys())
        nModels = len(modelNames)
        nMetrics = len(metricNames)
        
        x = np.arange(nMetrics)
        width = 0.8 / nModels
        
        colors = plt.cm.get_cmap(self.config.colormap)(np.linspace(0, 1, nModels))
        
        for i, model in enumerate(modelNames):
            values = [modelsMetrics[model].get(m, 0) for m in metricNames]
            offset = (i - nModels / 2 + 0.5) * width
            bars = ax.bar(x + offset, values, width, label=model, color=colors[i])
            
        ax.set_ylabel("Score", fontsize=12)
        ax.set_xlabel("Metric", fontsize=12)
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(metricNames, rotation=45, ha="right")
        ax.legend(loc="upper right", bbox_to_anchor=(1.15, 1))
        ax.set_ylim(0, 1.1)
        ax.grid(True, alpha=0.3, axis="y")
        
        plt.tight_layout()
        
        self._saveFigure(fig, filename, "metrics")
        
        if self.config.showFig:
            plt.show()
        else:
            plt.close()
            
        return fig
    
    def getName(self) -> str:
        return "MetricsBarVisualizer"


class MetricsRadarVisualizer(BaseVisualizer):
    """
    Radar Chart Visualizer.
    
    Creates radar/spider charts for multi-metric comparison.
    """
    
    def plot(
        self,
        metrics: Dict[str, float],
        title: str = "Model Performance",
        filename: str = "metrics_radar"
    ):
        """
        Plot metrics as radar chart.
        
        Args:
            metrics: Dictionary of metric name -> value
            title: Plot title
            filename: Output filename
            
        Returns:
            Matplotlib figure
        """
        import matplotlib.pyplot as plt
        
        categories = list(metrics.keys())
        values = list(metrics.values())
        
        # Close the polygon
        values += values[:1]
        
        # Calculate angles
        N = len(categories)
        angles = [n / float(N) * 2 * np.pi for n in range(N)]
        angles += angles[:1]
        
        fig, ax = plt.subplots(figsize=self.config.figsize, subplot_kw=dict(polar=True))
        
        # Plot
        ax.plot(angles, values, "o-", linewidth=2, color=self.config.primaryColor)
        ax.fill(angles, values, alpha=0.25, color=self.config.primaryColor)
        
        # Labels
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories, fontsize=10)
        ax.set_ylim(0, 1)
        ax.set_title(title, fontsize=14, fontweight="bold", y=1.1)
        
        plt.tight_layout()
        
        self._saveFigure(fig, filename, "metrics")
        
        if self.config.showFig:
            plt.show()
        else:
            plt.close()
            
        return fig
    
    def plotComparison(
        self,
        modelsMetrics: Dict[str, Dict[str, float]],
        title: str = "Model Comparison",
        filename: str = "radar_comparison"
    ):
        """
        Plot multiple models on same radar chart.
        
        Args:
            modelsMetrics: Dictionary of model_name -> {metric: value}
            title: Plot title
            filename: Output filename
            
        Returns:
            Matplotlib figure
        """
        import matplotlib.pyplot as plt
        
        modelNames = list(modelsMetrics.keys())
        categories = list(modelsMetrics[modelNames[0]].keys())
        
        N = len(categories)
        angles = [n / float(N) * 2 * np.pi for n in range(N)]
        angles += angles[:1]
        
        fig, ax = plt.subplots(figsize=self.config.figsize, subplot_kw=dict(polar=True))
        
        colors = plt.cm.get_cmap(self.config.colormap)(np.linspace(0, 1, len(modelNames)))
        
        for idx, model in enumerate(modelNames):
            values = [modelsMetrics[model].get(m, 0) for m in categories]
            values += values[:1]
            
            ax.plot(angles, values, "o-", linewidth=2, color=colors[idx], label=model)
            ax.fill(angles, values, alpha=0.1, color=colors[idx])
            
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories, fontsize=10)
        ax.set_ylim(0, 1)
        ax.set_title(title, fontsize=14, fontweight="bold", y=1.1)
        ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1))
        
        plt.tight_layout()
        
        self._saveFigure(fig, filename, "metrics")
        
        if self.config.showFig:
            plt.show()
        else:
            plt.close()
            
        return fig
    
    def getName(self) -> str:
        return "MetricsRadarVisualizer"


class MetricsHeatmapVisualizer(BaseVisualizer):
    """
    Metrics Heatmap Visualizer.
    
    Creates heatmaps for model-metric comparison.
    """
    
    def plot(
        self,
        modelsMetrics: Dict[str, Dict[str, float]],
        title: str = "Model Performance Heatmap",
        filename: str = "metrics_heatmap"
    ):
        """
        Plot metrics heatmap.
        
        Args:
            modelsMetrics: Dictionary of model_name -> {metric: value}
            title: Plot title
            filename: Output filename
            
        Returns:
            Matplotlib figure
        """
        import matplotlib.pyplot as plt
        import seaborn as sns
        import pandas as pd
        
        # Create DataFrame
        df = pd.DataFrame(modelsMetrics).T
        
        fig, ax = plt.subplots(figsize=self.config.figsize)
        
        sns.heatmap(
            df,
            annot=True,
            fmt=".3f",
            cmap=self.config.colormap,
            ax=ax,
            cbar=True,
            linewidths=0.5,
            vmin=0, vmax=1
        )
        
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.set_xlabel("Metric", fontsize=12)
        ax.set_ylabel("Model", fontsize=12)
        
        plt.tight_layout()
        
        self._saveFigure(fig, filename, "metrics")
        
        if self.config.showFig:
            plt.show()
        else:
            plt.close()
            
        return fig
    
    def plotCrossValidation(
        self,
        cvScores: Dict[str, List[float]],
        title: str = "Cross-Validation Scores",
        filename: str = "cv_scores_heatmap"
    ):
        """
        Plot cross-validation scores heatmap.
        
        Args:
            cvScores: Dictionary of metric -> list of fold scores
            title: Plot title
            filename: Output filename
            
        Returns:
            Matplotlib figure
        """
        import matplotlib.pyplot as plt
        import seaborn as sns
        import pandas as pd
        
        # Create DataFrame
        df = pd.DataFrame(cvScores)
        df.index = [f"Fold {i+1}" for i in range(len(df))]
        
        fig, ax = plt.subplots(figsize=self.config.figsize)
        
        sns.heatmap(
            df,
            annot=True,
            fmt=".3f",
            cmap=self.config.colormap,
            ax=ax,
            cbar=True,
            linewidths=0.5
        )
        
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.set_xlabel("Metric", fontsize=12)
        ax.set_ylabel("Fold", fontsize=12)
        
        plt.tight_layout()
        
        self._saveFigure(fig, filename, "metrics")
        
        if self.config.showFig:
            plt.show()
        else:
            plt.close()
            
        return fig
    
    def getName(self) -> str:
        return "MetricsHeatmapVisualizer"


class PerClassMetricsVisualizer(BaseVisualizer):
    """
    Per-Class Metrics Visualizer.
    
    Visualizes metrics broken down by class.
    """
    
    def plot(
        self,
        perClassMetrics: Dict[str, Dict[str, float]],
        title: str = "Per-Class Performance",
        filename: str = "per_class_metrics"
    ):
        """
        Plot per-class metrics.
        
        Args:
            perClassMetrics: Dictionary of class -> {metric: value}
            title: Plot title
            filename: Output filename
            
        Returns:
            Matplotlib figure
        """
        import matplotlib.pyplot as plt
        import pandas as pd
        
        df = pd.DataFrame(perClassMetrics).T
        
        fig, axes = plt.subplots(1, len(df.columns), figsize=(4 * len(df.columns), 6))
        
        if len(df.columns) == 1:
            axes = [axes]
            
        colors = plt.cm.get_cmap(self.config.colormap)(np.linspace(0, 1, len(df)))
        
        for idx, metric in enumerate(df.columns):
            ax = axes[idx]
            bars = ax.barh(df.index, df[metric], color=colors)
            
            ax.set_xlim(0, 1)
            ax.set_xlabel(metric.capitalize(), fontsize=12)
            ax.set_title(metric.capitalize(), fontsize=12, fontweight="bold")
            ax.grid(True, alpha=0.3, axis="x")
            
            # Add value labels
            for bar, value in zip(bars, df[metric]):
                ax.text(
                    value + 0.02, bar.get_y() + bar.get_height() / 2,
                    f"{value:.3f}",
                    va="center", fontsize=9
                )
                
        fig.suptitle(title, fontsize=14, fontweight="bold")
        plt.tight_layout()
        
        self._saveFigure(fig, filename, "metrics")
        
        if self.config.showFig:
            plt.show()
        else:
            plt.close()
            
        return fig
    
    def getName(self) -> str:
        return "PerClassMetricsVisualizer"
