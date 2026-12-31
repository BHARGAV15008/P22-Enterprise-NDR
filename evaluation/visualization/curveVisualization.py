"""
Curve Visualization Module
===========================
Visualizations for ROC, PR, and other curves.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import logging

from encryptedTrafficIDS.evaluation.visualization.baseVisualization import (
    VisualizationConfig, BaseVisualizer
)

logger = logging.getLogger(__name__)


class ROCCurveVisualizer(BaseVisualizer):
    """
    ROC Curve Visualizer.
    
    Creates ROC curve plots with AUC annotation.
    """
    
    def plot(
        self,
        fpr: np.ndarray,
        tpr: np.ndarray,
        auc: float,
        title: str = "ROC Curve",
        filename: str = "roc_curve"
    ):
        """
        Plot single ROC curve.
        
        Args:
            fpr: False positive rates
            tpr: True positive rates
            auc: Area under curve
            title: Plot title
            filename: Output filename
            
        Returns:
            Matplotlib figure
        """
        import matplotlib.pyplot as plt
        
        fig, ax = plt.subplots(figsize=self.config.figsize)
        
        # ROC curve
        ax.plot(
            fpr, tpr,
            color=self.config.primaryColor,
            lw=2,
            label=f"ROC (AUC = {auc:.3f})"
        )
        
        # Diagonal (random classifier)
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random (AUC = 0.5)")
        
        # Optimal point (Youden's J)
        optimalIdx = np.argmax(tpr - fpr)
        ax.scatter(
            fpr[optimalIdx], tpr[optimalIdx],
            marker="o", s=100,
            color=self.config.secondaryColor,
            zorder=5,
            label=f"Optimal (J={tpr[optimalIdx]-fpr[optimalIdx]:.3f})"
        )
        
        ax.set_xlim([-0.02, 1.02])
        ax.set_ylim([-0.02, 1.02])
        ax.set_xlabel("False Positive Rate", fontsize=12)
        ax.set_ylabel("True Positive Rate", fontsize=12)
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.legend(loc="lower right", fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # Fill area under curve
        ax.fill_between(fpr, tpr, alpha=0.2, color=self.config.primaryColor)
        
        plt.tight_layout()
        
        self._saveFigure(fig, filename, "curves")
        
        if self.config.showFig:
            plt.show()
        else:
            plt.close()
            
        return fig
    
    def plotMultiple(
        self,
        curves: Dict[str, Dict[str, Any]],
        title: str = "ROC Curves Comparison",
        filename: str = "roc_curves_comparison"
    ):
        """
        Plot multiple ROC curves for comparison.
        
        Args:
            curves: Dictionary of name -> {fpr, tpr, auc}
            title: Plot title
            filename: Output filename
            
        Returns:
            Matplotlib figure
        """
        import matplotlib.pyplot as plt
        
        fig, ax = plt.subplots(figsize=self.config.figsize)
        
        colors = plt.cm.get_cmap(self.config.colormap)(np.linspace(0, 1, len(curves)))
        
        for idx, (name, data) in enumerate(curves.items()):
            ax.plot(
                data["fpr"], data["tpr"],
                color=colors[idx],
                lw=2,
                label=f"{name} (AUC = {data['auc']:.3f})"
            )
            
        # Diagonal
        ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
        
        ax.set_xlim([-0.02, 1.02])
        ax.set_ylim([-0.02, 1.02])
        ax.set_xlabel("False Positive Rate", fontsize=12)
        ax.set_ylabel("True Positive Rate", fontsize=12)
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.legend(loc="lower right", fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        self._saveFigure(fig, filename, "curves")
        
        if self.config.showFig:
            plt.show()
        else:
            plt.close()
            
        return fig
    
    def plotMultiClass(
        self,
        fprDict: Dict[str, np.ndarray],
        tprDict: Dict[str, np.ndarray],
        aucDict: Dict[str, float],
        title: str = "Multi-class ROC Curves",
        filename: str = "roc_multiclass"
    ):
        """
        Plot ROC curves for each class.
        
        Args:
            fprDict: FPR per class
            tprDict: TPR per class
            aucDict: AUC per class
            title: Plot title
            filename: Output filename
            
        Returns:
            Matplotlib figure
        """
        import matplotlib.pyplot as plt
        
        fig, ax = plt.subplots(figsize=self.config.figsize)
        
        nClasses = len(fprDict)
        colors = plt.cm.get_cmap(self.config.colormap)(np.linspace(0, 1, nClasses))
        
        for idx, cls in enumerate(fprDict.keys()):
            ax.plot(
                fprDict[cls], tprDict[cls],
                color=colors[idx],
                lw=2,
                label=f"Class {cls} (AUC = {aucDict[cls]:.3f})"
            )
            
        ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
        
        ax.set_xlim([-0.02, 1.02])
        ax.set_ylim([-0.02, 1.02])
        ax.set_xlabel("False Positive Rate", fontsize=12)
        ax.set_ylabel("True Positive Rate", fontsize=12)
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.legend(loc="lower right", fontsize=9)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        self._saveFigure(fig, filename, "curves")
        
        if self.config.showFig:
            plt.show()
        else:
            plt.close()
            
        return fig
    
    def getName(self) -> str:
        return "ROCCurveVisualizer"


class PRCurveVisualizer(BaseVisualizer):
    """
    Precision-Recall Curve Visualizer.
    """
    
    def plot(
        self,
        precision: np.ndarray,
        recall: np.ndarray,
        avgPrecision: float,
        baselinePrevalence: Optional[float] = None,
        title: str = "Precision-Recall Curve",
        filename: str = "pr_curve"
    ):
        """
        Plot precision-recall curve.
        
        Args:
            precision: Precision values
            recall: Recall values
            avgPrecision: Average precision score
            baselinePrevalence: Positive class prevalence
            title: Plot title
            filename: Output filename
            
        Returns:
            Matplotlib figure
        """
        import matplotlib.pyplot as plt
        
        fig, ax = plt.subplots(figsize=self.config.figsize)
        
        # PR curve
        ax.plot(
            recall, precision,
            color=self.config.primaryColor,
            lw=2,
            label=f"PR Curve (AP = {avgPrecision:.3f})"
        )
        
        # Baseline (random classifier)
        if baselinePrevalence is not None:
            ax.axhline(
                y=baselinePrevalence,
                color="gray",
                linestyle="--",
                lw=1,
                label=f"Baseline ({baselinePrevalence:.3f})"
            )
            
        ax.set_xlim([-0.02, 1.02])
        ax.set_ylim([-0.02, 1.02])
        ax.set_xlabel("Recall", fontsize=12)
        ax.set_ylabel("Precision", fontsize=12)
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.legend(loc="upper right", fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # Fill area
        ax.fill_between(recall, precision, alpha=0.2, color=self.config.primaryColor)
        
        plt.tight_layout()
        
        self._saveFigure(fig, filename, "curves")
        
        if self.config.showFig:
            plt.show()
        else:
            plt.close()
            
        return fig
    
    def plotMultiple(
        self,
        curves: Dict[str, Dict[str, Any]],
        title: str = "PR Curves Comparison",
        filename: str = "pr_curves_comparison"
    ):
        """
        Plot multiple PR curves.
        
        Args:
            curves: Dictionary of name -> {precision, recall, ap}
            title: Plot title
            filename: Output filename
            
        Returns:
            Matplotlib figure
        """
        import matplotlib.pyplot as plt
        
        fig, ax = plt.subplots(figsize=self.config.figsize)
        
        colors = plt.cm.get_cmap(self.config.colormap)(np.linspace(0, 1, len(curves)))
        
        for idx, (name, data) in enumerate(curves.items()):
            ax.plot(
                data["recall"], data["precision"],
                color=colors[idx],
                lw=2,
                label=f"{name} (AP = {data['ap']:.3f})"
            )
            
        ax.set_xlim([-0.02, 1.02])
        ax.set_ylim([-0.02, 1.02])
        ax.set_xlabel("Recall", fontsize=12)
        ax.set_ylabel("Precision", fontsize=12)
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.legend(loc="upper right", fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        self._saveFigure(fig, filename, "curves")
        
        if self.config.showFig:
            plt.show()
        else:
            plt.close()
            
        return fig
    
    def getName(self) -> str:
        return "PRCurveVisualizer"


class LearningCurveVisualizer(BaseVisualizer):
    """
    Learning Curve Visualizer.
    
    Shows model performance vs training size.
    """
    
    def plot(
        self,
        trainSizes: np.ndarray,
        trainScoresMean: np.ndarray,
        trainScoresStd: np.ndarray,
        testScoresMean: np.ndarray,
        testScoresStd: np.ndarray,
        title: str = "Learning Curve",
        filename: str = "learning_curve"
    ):
        """
        Plot learning curve.
        
        Args:
            trainSizes: Training set sizes
            trainScoresMean: Mean training scores
            trainScoresStd: Std of training scores
            testScoresMean: Mean test scores
            testScoresStd: Std of test scores
            title: Plot title
            filename: Output filename
            
        Returns:
            Matplotlib figure
        """
        import matplotlib.pyplot as plt
        
        fig, ax = plt.subplots(figsize=self.config.figsize)
        
        # Training score
        ax.plot(
            trainSizes, trainScoresMean,
            "o-", color=self.config.primaryColor,
            lw=2, label="Training Score"
        )
        ax.fill_between(
            trainSizes,
            trainScoresMean - trainScoresStd,
            trainScoresMean + trainScoresStd,
            alpha=0.2, color=self.config.primaryColor
        )
        
        # Test score
        ax.plot(
            trainSizes, testScoresMean,
            "o-", color=self.config.secondaryColor,
            lw=2, label="Cross-validation Score"
        )
        ax.fill_between(
            trainSizes,
            testScoresMean - testScoresStd,
            testScoresMean + testScoresStd,
            alpha=0.2, color=self.config.secondaryColor
        )
        
        ax.set_xlabel("Training Examples", fontsize=12)
        ax.set_ylabel("Score", fontsize=12)
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.legend(loc="lower right", fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # Add bias-variance annotation
        gapEnd = trainScoresMean[-1] - testScoresMean[-1]
        if gapEnd > 0.1:
            ax.annotate(
                "High Variance",
                xy=(trainSizes[-1], (trainScoresMean[-1] + testScoresMean[-1]) / 2),
                fontsize=10, color="red"
            )
        elif testScoresMean[-1] < 0.8:  # Assuming 0.8 is threshold
            ax.annotate(
                "High Bias",
                xy=(trainSizes[-1], testScoresMean[-1]),
                fontsize=10, color="red"
            )
            
        plt.tight_layout()
        
        self._saveFigure(fig, filename, "curves")
        
        if self.config.showFig:
            plt.show()
        else:
            plt.close()
            
        return fig
    
    def getName(self) -> str:
        return "LearningCurveVisualizer"


class CalibrationCurveVisualizer(BaseVisualizer):
    """
    Calibration Curve Visualizer.
    
    Shows probability calibration.
    """
    
    def plot(
        self,
        meanPredicted: np.ndarray,
        fractionPositive: np.ndarray,
        title: str = "Calibration Curve",
        filename: str = "calibration_curve"
    ):
        """
        Plot calibration curve.
        
        Args:
            meanPredicted: Mean predicted probabilities
            fractionPositive: Fraction of positives
            title: Plot title
            filename: Output filename
            
        Returns:
            Matplotlib figure
        """
        import matplotlib.pyplot as plt
        
        fig, ax = plt.subplots(figsize=self.config.figsize)
        
        # Perfect calibration
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect Calibration")
        
        # Actual calibration
        ax.plot(
            meanPredicted, fractionPositive,
            "o-", color=self.config.primaryColor,
            lw=2, label="Model"
        )
        
        ax.set_xlim([-0.02, 1.02])
        ax.set_ylim([-0.02, 1.02])
        ax.set_xlabel("Mean Predicted Probability", fontsize=12)
        ax.set_ylabel("Fraction of Positives", fontsize=12)
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.legend(loc="upper left", fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        self._saveFigure(fig, filename, "curves")
        
        if self.config.showFig:
            plt.show()
        else:
            plt.close()
            
        return fig
    
    def plotMultiple(
        self,
        curves: Dict[str, Dict[str, np.ndarray]],
        title: str = "Calibration Comparison",
        filename: str = "calibration_comparison"
    ):
        """
        Plot multiple calibration curves.
        
        Args:
            curves: Dictionary of name -> {meanPredicted, fractionPositive}
            title: Plot title
            filename: Output filename
            
        Returns:
            Matplotlib figure
        """
        import matplotlib.pyplot as plt
        
        fig, ax = plt.subplots(figsize=self.config.figsize)
        
        colors = plt.cm.get_cmap(self.config.colormap)(np.linspace(0, 1, len(curves)))
        
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect")
        
        for idx, (name, data) in enumerate(curves.items()):
            ax.plot(
                data["meanPredicted"], data["fractionPositive"],
                "o-", color=colors[idx],
                lw=2, label=name
            )
            
        ax.set_xlim([-0.02, 1.02])
        ax.set_ylim([-0.02, 1.02])
        ax.set_xlabel("Mean Predicted Probability", fontsize=12)
        ax.set_ylabel("Fraction of Positives", fontsize=12)
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.legend(loc="upper left", fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        self._saveFigure(fig, filename, "curves")
        
        if self.config.showFig:
            plt.show()
        else:
            plt.close()
            
        return fig
    
    def getName(self) -> str:
        return "CalibrationCurveVisualizer"
