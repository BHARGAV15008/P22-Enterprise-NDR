"""
Feature Visualization Module
==============================
Visualizations for feature analysis.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import logging

from encryptedTrafficIDS.evaluation.visualization.baseVisualization import (
    VisualizationConfig, BaseVisualizer
)

logger = logging.getLogger(__name__)


class FeatureImportanceVisualizer(BaseVisualizer):
    """
    Feature Importance Visualizer.
    
    Creates visualizations for feature importance analysis.
    """
    
    def plot(
        self,
        featureNames: List[str],
        importances: np.ndarray,
        title: str = "Feature Importance",
        topN: int = 20,
        filename: str = "feature_importance"
    ):
        """
        Plot feature importance as horizontal bar chart.
        
        Args:
            featureNames: List of feature names
            importances: Importance values
            title: Plot title
            topN: Number of top features to show
            filename: Output filename
            
        Returns:
            Matplotlib figure
        """
        import matplotlib.pyplot as plt
        
        # Sort by importance
        indices = np.argsort(importances)[::-1][:topN]
        topNames = [featureNames[i] for i in indices]
        topImportances = importances[indices]
        
        fig, ax = plt.subplots(figsize=self.config.figsize)
        
        # Horizontal bar chart
        y_pos = np.arange(len(topNames))
        colors = plt.cm.get_cmap(self.config.colormap)(
            np.linspace(0.3, 0.9, len(topNames))[::-1]
        )
        
        bars = ax.barh(y_pos, topImportances, color=colors, edgecolor="white")
        
        ax.set_yticks(y_pos)
        ax.set_yticklabels(topNames)
        ax.invert_yaxis()  # Top feature at top
        ax.set_xlabel("Importance Score", fontsize=12)
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.grid(True, alpha=0.3, axis="x")
        
        # Add value labels
        for bar, value in zip(bars, topImportances):
            ax.text(
                value + 0.001, bar.get_y() + bar.get_height() / 2,
                f"{value:.4f}",
                va="center", fontsize=9
            )
            
        plt.tight_layout()
        
        self._saveFigure(fig, filename, "features")
        
        if self.config.showFig:
            plt.show()
        else:
            plt.close()
            
        return fig
    
    def plotComparison(
        self,
        modelsImportances: Dict[str, Dict[str, float]],
        title: str = "Feature Importance Comparison",
        topN: int = 10,
        filename: str = "feature_importance_comparison"
    ):
        """
        Compare feature importances across models.
        
        Args:
            modelsImportances: Dictionary of model -> {feature: importance}
            title: Plot title
            topN: Number of features to show
            filename: Output filename
            
        Returns:
            Matplotlib figure
        """
        import matplotlib.pyplot as plt
        import pandas as pd
        
        # Get union of top features across all models
        allFeatures = set()
        for model, importances in modelsImportances.items():
            topFeatures = sorted(importances.items(), key=lambda x: x[1], reverse=True)[:topN]
            allFeatures.update([f for f, _ in topFeatures])
            
        features = list(allFeatures)
        
        # Create comparison matrix
        data = {}
        for model, importances in modelsImportances.items():
            data[model] = [importances.get(f, 0) for f in features]
            
        df = pd.DataFrame(data, index=features)
        
        fig, ax = plt.subplots(figsize=(12, max(8, len(features) * 0.4)))
        
        # Grouped horizontal bar chart
        nModels = len(modelsImportances)
        height = 0.8 / nModels
        
        colors = plt.cm.get_cmap(self.config.colormap)(np.linspace(0, 1, nModels))
        
        for i, model in enumerate(df.columns):
            y_pos = np.arange(len(features)) + (i - nModels / 2 + 0.5) * height
            ax.barh(y_pos, df[model], height, label=model, color=colors[i])
            
        ax.set_yticks(np.arange(len(features)))
        ax.set_yticklabels(features)
        ax.invert_yaxis()
        ax.set_xlabel("Importance Score", fontsize=12)
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.legend(loc="lower right")
        ax.grid(True, alpha=0.3, axis="x")
        
        plt.tight_layout()
        
        self._saveFigure(fig, filename, "features")
        
        if self.config.showFig:
            plt.show()
        else:
            plt.close()
            
        return fig
    
    def getName(self) -> str:
        return "FeatureImportanceVisualizer"


class FeatureDistributionVisualizer(BaseVisualizer):
    """
    Feature Distribution Visualizer.
    
    Creates distribution plots for features.
    """
    
    def plotDistributions(
        self,
        features: np.ndarray,
        featureNames: List[str],
        labels: Optional[np.ndarray] = None,
        nCols: int = 3,
        filename: str = "feature_distributions"
    ):
        """
        Plot distribution of multiple features.
        
        Args:
            features: Feature matrix
            featureNames: Feature names
            labels: Optional class labels for grouping
            nCols: Number of columns in grid
            filename: Output filename
            
        Returns:
            Matplotlib figure
        """
        import matplotlib.pyplot as plt
        import seaborn as sns
        
        nFeatures = len(featureNames)
        nRows = (nFeatures + nCols - 1) // nCols
        
        fig, axes = plt.subplots(nRows, nCols, figsize=(5 * nCols, 4 * nRows))
        axes = axes.flatten() if nFeatures > 1 else [axes]
        
        for idx, name in enumerate(featureNames):
            ax = axes[idx]
            
            if labels is not None:
                for label in np.unique(labels):
                    mask = labels == label
                    sns.histplot(
                        features[mask, idx],
                        ax=ax, label=f"Class {label}",
                        alpha=0.5, kde=True
                    )
                ax.legend()
            else:
                sns.histplot(features[:, idx], ax=ax, kde=True)
                
            ax.set_xlabel(name)
            ax.set_title(f"Distribution: {name}")
            
        # Hide unused axes
        for idx in range(nFeatures, len(axes)):
            axes[idx].set_visible(False)
            
        plt.tight_layout()
        
        self._saveFigure(fig, filename, "features")
        
        if self.config.showFig:
            plt.show()
        else:
            plt.close()
            
        return fig
    
    def plotCorrelation(
        self,
        features: np.ndarray,
        featureNames: List[str],
        method: str = "pearson",
        title: str = "Feature Correlation Matrix",
        filename: str = "feature_correlation"
    ):
        """
        Plot feature correlation matrix.
        
        Args:
            features: Feature matrix
            featureNames: Feature names
            method: Correlation method
            title: Plot title
            filename: Output filename
            
        Returns:
            Matplotlib figure
        """
        import matplotlib.pyplot as plt
        import seaborn as sns
        import pandas as pd
        
        df = pd.DataFrame(features, columns=featureNames)
        corr = df.corr(method=method)
        
        fig, ax = plt.subplots(figsize=self.config.figsize)
        
        # Mask upper triangle
        mask = np.triu(np.ones_like(corr, dtype=bool))
        
        sns.heatmap(
            corr,
            mask=mask,
            annot=len(featureNames) <= 15,
            fmt=".2f",
            cmap="RdBu_r",
            center=0,
            ax=ax,
            cbar=True,
            linewidths=0.5
        )
        
        ax.set_title(title, fontsize=14, fontweight="bold")
        
        plt.tight_layout()
        
        self._saveFigure(fig, filename, "features")
        
        if self.config.showFig:
            plt.show()
        else:
            plt.close()
            
        return fig
    
    def getName(self) -> str:
        return "FeatureDistributionVisualizer"


class DimensionalityReductionVisualizer(BaseVisualizer):
    """
    Dimensionality Reduction Visualizer.
    
    Visualizes high-dimensional data in 2D/3D.
    """
    
    def plotPCA(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        nComponents: int = 2,
        title: str = "PCA Visualization",
        filename: str = "pca_plot"
    ):
        """
        Plot PCA visualization.
        
        Args:
            features: Feature matrix
            labels: Class labels
            nComponents: Number of components (2 or 3)
            title: Plot title
            filename: Output filename
            
        Returns:
            Matplotlib figure
        """
        from sklearn.decomposition import PCA
        import matplotlib.pyplot as plt
        
        pca = PCA(n_components=nComponents)
        transformed = pca.fit_transform(features)
        
        fig = plt.figure(figsize=self.config.figsize)
        
        if nComponents == 3:
            ax = fig.add_subplot(111, projection="3d")
            scatter = ax.scatter(
                transformed[:, 0],
                transformed[:, 1],
                transformed[:, 2],
                c=labels,
                cmap=self.config.colormap,
                alpha=0.6
            )
            ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
            ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
            ax.set_zlabel(f"PC3 ({pca.explained_variance_ratio_[2]:.1%})")
        else:
            ax = fig.add_subplot(111)
            scatter = ax.scatter(
                transformed[:, 0],
                transformed[:, 1],
                c=labels,
                cmap=self.config.colormap,
                alpha=0.6
            )
            ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
            ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
            
        plt.colorbar(scatter, label="Class")
        ax.set_title(title, fontsize=14, fontweight="bold")
        
        plt.tight_layout()
        
        self._saveFigure(fig, filename, "features")
        
        if self.config.showFig:
            plt.show()
        else:
            plt.close()
            
        return fig
    
    def plotTSNE(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        perplexity: int = 30,
        title: str = "t-SNE Visualization",
        filename: str = "tsne_plot"
    ):
        """
        Plot t-SNE visualization.
        
        Args:
            features: Feature matrix
            labels: Class labels
            perplexity: t-SNE perplexity parameter
            title: Plot title
            filename: Output filename
            
        Returns:
            Matplotlib figure
        """
        from sklearn.manifold import TSNE
        import matplotlib.pyplot as plt
        
        tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42)
        transformed = tsne.fit_transform(features)
        
        fig, ax = plt.subplots(figsize=self.config.figsize)
        
        scatter = ax.scatter(
            transformed[:, 0],
            transformed[:, 1],
            c=labels,
            cmap=self.config.colormap,
            alpha=0.6
        )
        
        plt.colorbar(scatter, label="Class")
        ax.set_xlabel("t-SNE 1")
        ax.set_ylabel("t-SNE 2")
        ax.set_title(title, fontsize=14, fontweight="bold")
        
        plt.tight_layout()
        
        self._saveFigure(fig, filename, "features")
        
        if self.config.showFig:
            plt.show()
        else:
            plt.close()
            
        return fig
    
    def plotUMAP(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        nNeighbors: int = 15,
        minDist: float = 0.1,
        title: str = "UMAP Visualization",
        filename: str = "umap_plot"
    ):
        """
        Plot UMAP visualization.
        
        Args:
            features: Feature matrix
            labels: Class labels
            nNeighbors: UMAP n_neighbors parameter
            minDist: UMAP min_dist parameter
            title: Plot title
            filename: Output filename
            
        Returns:
            Matplotlib figure
        """
        try:
            import umap
        except ImportError:
            logger.warning("UMAP not installed. Install with: pip install umap-learn")
            return None
            
        import matplotlib.pyplot as plt
        
        reducer = umap.UMAP(n_neighbors=nNeighbors, min_dist=minDist, random_state=42)
        transformed = reducer.fit_transform(features)
        
        fig, ax = plt.subplots(figsize=self.config.figsize)
        
        scatter = ax.scatter(
            transformed[:, 0],
            transformed[:, 1],
            c=labels,
            cmap=self.config.colormap,
            alpha=0.6
        )
        
        plt.colorbar(scatter, label="Class")
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")
        ax.set_title(title, fontsize=14, fontweight="bold")
        
        plt.tight_layout()
        
        self._saveFigure(fig, filename, "features")
        
        if self.config.showFig:
            plt.show()
        else:
            plt.close()
            
        return fig
    
    def getName(self) -> str:
        return "DimensionalityReductionVisualizer"
