"""
Confusion Matrix Visualization
===============================
Visualizations for confusion matrices.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import logging

from encryptedTrafficIDS.evaluation.visualization.baseVisualization import (
    VisualizationConfig, BaseVisualizer
)

logger = logging.getLogger(__name__)


class ConfusionMatrixVisualizer(BaseVisualizer):
    """
    Confusion Matrix Visualizer.
    
    Creates detailed confusion matrix heatmaps.
    """
    
    def plot(
        self,
        confusionMatrix: np.ndarray,
        labels: Optional[List[str]] = None,
        normalize: bool = False,
        title: str = "Confusion Matrix",
        filename: str = "confusion_matrix"
    ):
        """
        Plot confusion matrix.
        
        Args:
            confusionMatrix: Confusion matrix array
            labels: Class labels
            normalize: Whether to normalize values
            title: Plot title
            filename: Output filename
            
        Returns:
            Matplotlib figure
        """
        import matplotlib.pyplot as plt
        import seaborn as sns
        
        fig, ax = plt.subplots(figsize=self.config.figsize)
        
        if normalize:
            confusionMatrix = confusionMatrix.astype(float) / confusionMatrix.sum(axis=1, keepdims=True)
            fmt = ".2f"
        else:
            fmt = "d"
            
        # Create heatmap
        sns.heatmap(
            confusionMatrix,
            annot=True,
            fmt=fmt,
            cmap=self.config.colormap,
            xticklabels=labels or range(len(confusionMatrix)),
            yticklabels=labels or range(len(confusionMatrix)),
            ax=ax,
            cbar=True,
            square=True,
            linewidths=0.5
        )
        
        ax.set_xlabel("Predicted Label", fontsize=12)
        ax.set_ylabel("True Label", fontsize=12)
        ax.set_title(title, fontsize=14, fontweight="bold")
        
        plt.tight_layout()
        
        self._saveFigure(fig, filename, "confusion_matrix")
        
        if self.config.showFig:
            plt.show()
        else:
            plt.close()
            
        return fig
    
    def plotMultiple(
        self,
        confusionMatrices: Dict[str, np.ndarray],
        labels: Optional[List[str]] = None,
        normalize: bool = False,
        filename: str = "confusion_matrices_comparison"
    ):
        """
        Plot multiple confusion matrices for comparison.
        
        Args:
            confusionMatrices: Dictionary of name -> confusion matrix
            labels: Class labels
            normalize: Whether to normalize
            filename: Output filename
            
        Returns:
            Matplotlib figure
        """
        import matplotlib.pyplot as plt
        import seaborn as sns
        
        nMatrices = len(confusionMatrices)
        nCols = min(3, nMatrices)
        nRows = (nMatrices + nCols - 1) // nCols
        
        fig, axes = plt.subplots(
            nRows, nCols,
            figsize=(6 * nCols, 5 * nRows)
        )
        
        if nMatrices == 1:
            axes = [axes]
        else:
            axes = axes.flatten() if nMatrices > 1 else [axes]
            
        for idx, (name, cm) in enumerate(confusionMatrices.items()):
            ax = axes[idx]
            
            if normalize:
                cm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
                fmt = ".2f"
            else:
                fmt = "d"
                
            sns.heatmap(
                cm,
                annot=True,
                fmt=fmt,
                cmap=self.config.colormap,
                xticklabels=labels or range(len(cm)),
                yticklabels=labels or range(len(cm)),
                ax=ax,
                cbar=True,
                square=True,
                linewidths=0.5
            )
            
            ax.set_xlabel("Predicted")
            ax.set_ylabel("True")
            ax.set_title(name, fontsize=12, fontweight="bold")
            
        # Hide unused axes
        for idx in range(nMatrices, len(axes)):
            axes[idx].set_visible(False)
            
        plt.tight_layout()
        
        self._saveFigure(fig, filename, "confusion_matrix")
        
        if self.config.showFig:
            plt.show()
        else:
            plt.close()
            
        return fig
    
    def plotNormalized(
        self,
        confusionMatrix: np.ndarray,
        labels: Optional[List[str]] = None,
        filename: str = "confusion_matrix_normalized"
    ):
        """
        Plot both raw and normalized confusion matrices side by side.
        
        Args:
            confusionMatrix: Confusion matrix array
            labels: Class labels
            filename: Output filename
            
        Returns:
            Matplotlib figure
        """
        import matplotlib.pyplot as plt
        import seaborn as sns
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # Raw counts
        sns.heatmap(
            confusionMatrix,
            annot=True,
            fmt="d",
            cmap=self.config.colormap,
            xticklabels=labels or range(len(confusionMatrix)),
            yticklabels=labels or range(len(confusionMatrix)),
            ax=ax1,
            cbar=True,
            square=True,
            linewidths=0.5
        )
        ax1.set_xlabel("Predicted Label")
        ax1.set_ylabel("True Label")
        ax1.set_title("Confusion Matrix (Counts)", fontweight="bold")
        
        # Normalized
        cmNorm = confusionMatrix.astype(float) / confusionMatrix.sum(axis=1, keepdims=True)
        sns.heatmap(
            cmNorm,
            annot=True,
            fmt=".2%",
            cmap=self.config.colormap,
            xticklabels=labels or range(len(confusionMatrix)),
            yticklabels=labels or range(len(confusionMatrix)),
            ax=ax2,
            cbar=True,
            square=True,
            linewidths=0.5
        )
        ax2.set_xlabel("Predicted Label")
        ax2.set_ylabel("True Label")
        ax2.set_title("Confusion Matrix (Normalized)", fontweight="bold")
        
        plt.tight_layout()
        
        self._saveFigure(fig, filename, "confusion_matrix")
        
        if self.config.showFig:
            plt.show()
        else:
            plt.close()
            
        return fig
    
    def getName(self) -> str:
        return "ConfusionMatrixVisualizer"


class BinaryConfusionVisualizer(BaseVisualizer):
    """
    Binary Confusion Visualizer.
    
    Specialized visualization for binary classification.
    """
    
    def plot(
        self,
        tp: int,
        tn: int,
        fp: int,
        fn: int,
        labels: List[str] = None,
        title: str = "Binary Confusion Matrix",
        filename: str = "binary_confusion"
    ):
        """
        Plot binary confusion matrix with detailed annotations.
        
        Args:
            tp: True positives
            tn: True negatives
            fp: False positives
            fn: False negatives
            labels: Class labels [negative, positive]
            title: Plot title
            filename: Output filename
            
        Returns:
            Matplotlib figure
        """
        import matplotlib.pyplot as plt
        import matplotlib.patches as patches
        
        labels = labels or ["Negative", "Positive"]
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Create matrix
        total = tp + tn + fp + fn
        
        # Draw cells
        cellColors = [
            [self.config.positiveColor, self.config.negativeColor],
            [self.config.negativeColor, self.config.positiveColor]
        ]
        
        for i in range(2):
            for j in range(2):
                rect = patches.Rectangle(
                    (j, 1 - i - 1),
                    1, 1,
                    linewidth=2,
                    edgecolor="white",
                    facecolor=cellColors[i][j],
                    alpha=0.7
                )
                ax.add_patch(rect)
                
        # Add values
        values = [[tn, fp], [fn, tp]]
        valueLabels = [
            ["True Neg\n(TN)", "False Pos\n(FP)"],
            ["False Neg\n(FN)", "True Pos\n(TP)"]
        ]
        
        for i in range(2):
            for j in range(2):
                ax.text(
                    j + 0.5, 0.5 - i,
                    f"{valueLabels[i][j]}\n\n{values[i][j]}\n({100*values[i][j]/total:.1f}%)",
                    ha="center", va="center",
                    fontsize=12, fontweight="bold"
                )
                
        # Labels
        ax.set_xlim(0, 2)
        ax.set_ylim(-1, 1)
        
        ax.set_xticks([0.5, 1.5])
        ax.set_xticklabels(labels, fontsize=12)
        ax.set_yticks([-0.5, 0.5])
        ax.set_yticklabels([labels[1], labels[0]], fontsize=12)
        
        ax.set_xlabel("Predicted Label", fontsize=14)
        ax.set_ylabel("True Label", fontsize=14)
        ax.set_title(title, fontsize=16, fontweight="bold")
        
        # Metrics annotation
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        accuracy = (tp + tn) / total
        
        metricsText = (
            f"Accuracy: {accuracy:.3f}\n"
            f"Precision: {precision:.3f}\n"
            f"Recall: {recall:.3f}\n"
            f"F1 Score: {f1:.3f}"
        )
        
        ax.text(
            2.3, 0, metricsText,
            fontsize=11, va="center",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5)
        )
        
        ax.set_aspect("equal")
        plt.tight_layout()
        
        self._saveFigure(fig, filename, "confusion_matrix")
        
        if self.config.showFig:
            plt.show()
        else:
            plt.close()
            
        return fig
    
    def getName(self) -> str:
        return "BinaryConfusionVisualizer"
