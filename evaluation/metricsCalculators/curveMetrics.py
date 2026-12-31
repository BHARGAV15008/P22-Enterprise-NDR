"""
Curve Metrics Module
=====================
ROC, PR, and other curve-based metrics.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import logging
from dataclasses import dataclass, field

from encryptedTrafficIDS.evaluation.metricsCalculators.baseMetrics import (
    MetricsConfig, MetricsResult, BaseMetricsCalculator
)

logger = logging.getLogger(__name__)


@dataclass
class CurveData:
    """Container for curve data."""
    
    xValues: np.ndarray
    yValues: np.ndarray
    thresholds: Optional[np.ndarray] = None
    auc: float = 0.0
    curveName: str = ""
    
    def toDict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        result = {
            "xValues": self.xValues.tolist(),
            "yValues": self.yValues.tolist(),
            "auc": self.auc,
            "curveName": self.curveName
        }
        if self.thresholds is not None:
            result["thresholds"] = self.thresholds.tolist()
        return result


class ROCCurveCalculator(BaseMetricsCalculator):
    """
    ROC Curve calculator.
    
    Computes Receiver Operating Characteristic curve and AUC.
    """
    
    def calculate(
        self,
        yTrue: np.ndarray,
        yPred: np.ndarray,
        yProba: Optional[np.ndarray] = None
    ) -> MetricsResult:
        """
        Calculate ROC curve and AUC.
        
        Args:
            yTrue: True labels
            yPred: Predicted labels
            yProba: Predicted probabilities
            
        Returns:
            ROC metrics
        """
        from sklearn.metrics import roc_curve, roc_auc_score, auc
        
        if yProba is None:
            raise ValueError("Probability scores are required for ROC curve")
            
        nClasses = len(np.unique(yTrue))
        
        if nClasses == 2:
            # Binary classification
            if yProba.ndim == 2:
                proba = yProba[:, 1]
            else:
                proba = yProba
                
            fpr, tpr, thresholds = roc_curve(yTrue, proba)
            rocAuc = roc_auc_score(yTrue, proba)
            
            metrics = {
                "rocAuc": self._round(rocAuc),
                "optimalThreshold": self._round(thresholds[np.argmax(tpr - fpr)]),
                "maxYouden": self._round(np.max(tpr - fpr))
            }
            
            curveData = CurveData(
                xValues=fpr,
                yValues=tpr,
                thresholds=thresholds,
                auc=rocAuc,
                curveName="ROC"
            )
            
        else:
            # Multi-class - One-vs-Rest
            from sklearn.preprocessing import label_binarize
            
            classes = np.unique(yTrue)
            yBin = label_binarize(yTrue, classes=classes)
            
            fprDict = {}
            tprDict = {}
            rocAucDict = {}
            
            for i, cls in enumerate(classes):
                fprDict[str(cls)], tprDict[str(cls)], _ = roc_curve(
                    yBin[:, i], yProba[:, i]
                )
                rocAucDict[str(cls)] = auc(fprDict[str(cls)], tprDict[str(cls)])
                
            # Micro-average ROC
            fprMicro, tprMicro, _ = roc_curve(yBin.ravel(), yProba.ravel())
            rocAucMicro = auc(fprMicro, tprMicro)
            
            # Macro-average ROC
            allFpr = np.unique(np.concatenate([fprDict[str(c)] for c in classes]))
            meanTpr = np.zeros_like(allFpr)
            for cls in classes:
                meanTpr += np.interp(allFpr, fprDict[str(cls)], tprDict[str(cls)])
            meanTpr /= nClasses
            rocAucMacro = auc(allFpr, meanTpr)
            
            metrics = {
                "rocAucMicro": self._round(rocAucMicro),
                "rocAucMacro": self._round(rocAucMacro)
            }
            for cls in classes:
                metrics[f"rocAuc_class{cls}"] = self._round(rocAucDict[str(cls)])
                
            curveData = CurveData(
                xValues=fprMicro,
                yValues=tprMicro,
                auc=rocAucMicro,
                curveName="ROC_micro"
            )
        
        return MetricsResult(
            metrics=metrics,
            metadata={
                "calculator": self.getName(),
                "curveData": curveData.toDict(),
                "nClasses": nClasses
            }
        )
    
    def getName(self) -> str:
        return "ROCCurveCalculator"


class PRCurveCalculator(BaseMetricsCalculator):
    """
    Precision-Recall Curve calculator.
    
    Better for imbalanced datasets than ROC.
    """
    
    def calculate(
        self,
        yTrue: np.ndarray,
        yPred: np.ndarray,
        yProba: Optional[np.ndarray] = None
    ) -> MetricsResult:
        """
        Calculate Precision-Recall curve and average precision.
        
        Args:
            yTrue: True labels
            yPred: Predicted labels
            yProba: Predicted probabilities
            
        Returns:
            PR curve metrics
        """
        from sklearn.metrics import (
            precision_recall_curve, average_precision_score, auc
        )
        
        if yProba is None:
            raise ValueError("Probability scores are required for PR curve")
            
        nClasses = len(np.unique(yTrue))
        
        if nClasses == 2:
            if yProba.ndim == 2:
                proba = yProba[:, 1]
            else:
                proba = yProba
                
            precision, recall, thresholds = precision_recall_curve(yTrue, proba)
            avgPrecision = average_precision_score(yTrue, proba)
            prAuc = auc(recall, precision)
            
            # F1-based optimal threshold
            f1Scores = 2 * precision * recall / (precision + recall + 1e-10)
            optimalIdx = np.argmax(f1Scores)
            
            metrics = {
                "averagePrecision": self._round(avgPrecision),
                "prAuc": self._round(prAuc),
                "optimalThreshold": self._round(thresholds[optimalIdx]) if len(thresholds) > optimalIdx else 0.5,
                "optimalF1": self._round(f1Scores[optimalIdx])
            }
            
            curveData = CurveData(
                xValues=recall,
                yValues=precision,
                thresholds=thresholds,
                auc=avgPrecision,
                curveName="PR"
            )
            
        else:
            # Multi-class
            from sklearn.preprocessing import label_binarize
            
            classes = np.unique(yTrue)
            yBin = label_binarize(yTrue, classes=classes)
            
            avgPrecisionDict = {}
            
            for i, cls in enumerate(classes):
                avgPrecisionDict[str(cls)] = average_precision_score(
                    yBin[:, i], yProba[:, i]
                )
                
            # Micro-average
            avgPrecisionMicro = average_precision_score(yBin, yProba, average="micro")
            
            metrics = {
                "averagePrecisionMicro": self._round(avgPrecisionMicro)
            }
            for cls in classes:
                metrics[f"avgPrecision_class{cls}"] = self._round(avgPrecisionDict[str(cls)])
                
            # Get micro-average curve for visualization
            precision, recall, _ = precision_recall_curve(yBin.ravel(), yProba.ravel())
            
            curveData = CurveData(
                xValues=recall,
                yValues=precision,
                auc=avgPrecisionMicro,
                curveName="PR_micro"
            )
        
        return MetricsResult(
            metrics=metrics,
            metadata={
                "calculator": self.getName(),
                "curveData": curveData.toDict(),
                "nClasses": nClasses,
                "baselinePrevalence": float(np.mean(yTrue))
            }
        )
    
    def getName(self) -> str:
        return "PRCurveCalculator"


class LiftCurveCalculator(BaseMetricsCalculator):
    """
    Lift Curve calculator.
    
    Measures how much better the model performs than random.
    """
    
    def calculate(
        self,
        yTrue: np.ndarray,
        yPred: np.ndarray,
        yProba: Optional[np.ndarray] = None
    ) -> MetricsResult:
        """
        Calculate lift curve.
        
        Args:
            yTrue: True labels
            yPred: Predicted labels
            yProba: Predicted probabilities
            
        Returns:
            Lift curve metrics
        """
        if yProba is None:
            raise ValueError("Probability scores are required for lift curve")
            
        if yProba.ndim == 2:
            proba = yProba[:, 1]
        else:
            proba = yProba
            
        # Sort by predicted probability
        sortedIdx = np.argsort(proba)[::-1]
        yTrueSorted = yTrue[sortedIdx]
        
        nSamples = len(yTrue)
        nPositive = np.sum(yTrue)
        baseRate = nPositive / nSamples
        
        # Calculate cumulative gains
        percentiles = np.arange(1, nSamples + 1) / nSamples
        cumulativePositive = np.cumsum(yTrueSorted) / nPositive
        
        # Lift = cumulative response rate / base rate
        cumulativeRate = np.cumsum(yTrueSorted) / np.arange(1, nSamples + 1)
        lift = cumulativeRate / baseRate
        
        # Key lift metrics
        lift10 = lift[int(0.1 * nSamples) - 1] if nSamples >= 10 else lift[-1]
        lift20 = lift[int(0.2 * nSamples) - 1] if nSamples >= 5 else lift[-1]
        
        metrics = {
            "lift10Percent": self._round(lift10),
            "lift20Percent": self._round(lift20),
            "maxLift": self._round(np.max(lift)),
            "baseRate": self._round(baseRate)
        }
        
        curveData = CurveData(
            xValues=percentiles,
            yValues=lift,
            auc=0.0,  # Not applicable
            curveName="Lift"
        )
        
        return MetricsResult(
            metrics=metrics,
            metadata={
                "calculator": self.getName(),
                "curveData": curveData.toDict(),
                "cumulativeGains": CurveData(
                    xValues=percentiles,
                    yValues=cumulativePositive,
                    curveName="CumulativeGains"
                ).toDict()
            }
        )
    
    def getName(self) -> str:
        return "LiftCurveCalculator"


class CalibrationCurveCalculator(BaseMetricsCalculator):
    """
    Calibration Curve calculator.
    
    Measures how well predicted probabilities match actual outcomes.
    """
    
    def __init__(
        self,
        nBins: int = 10,
        strategy: str = "uniform",
        config: Optional[MetricsConfig] = None
    ):
        """
        Initialize calibration curve calculator.
        
        Args:
            nBins: Number of bins for calibration
            strategy: 'uniform' or 'quantile'
            config: Metrics configuration
        """
        super().__init__(config)
        self.nBins = nBins
        self.strategy = strategy
        
    def calculate(
        self,
        yTrue: np.ndarray,
        yPred: np.ndarray,
        yProba: Optional[np.ndarray] = None
    ) -> MetricsResult:
        """
        Calculate calibration curve.
        
        Args:
            yTrue: True labels
            yPred: Predicted labels
            yProba: Predicted probabilities
            
        Returns:
            Calibration metrics
        """
        from sklearn.calibration import calibration_curve
        from sklearn.metrics import brier_score_loss
        
        if yProba is None:
            raise ValueError("Probability scores are required for calibration")
            
        if yProba.ndim == 2:
            proba = yProba[:, 1]
        else:
            proba = yProba
            
        # Calculate calibration curve
        fractionPositive, meanPredictedValue = calibration_curve(
            yTrue, proba, n_bins=self.nBins, strategy=self.strategy
        )
        
        # Brier score
        brierScore = brier_score_loss(yTrue, proba)
        
        # Expected Calibration Error (ECE)
        binCounts = np.histogram(proba, bins=self.nBins, range=(0, 1))[0]
        ece = np.sum(
            np.abs(fractionPositive - meanPredictedValue) * binCounts[:len(fractionPositive)]
        ) / np.sum(binCounts[:len(fractionPositive)]) if len(fractionPositive) > 0 else 0
        
        # Maximum Calibration Error (MCE)
        mce = np.max(np.abs(fractionPositive - meanPredictedValue)) if len(fractionPositive) > 0 else 0
        
        metrics = {
            "brierScore": self._round(brierScore),
            "expectedCalibrationError": self._round(ece),
            "maxCalibrationError": self._round(mce)
        }
        
        curveData = CurveData(
            xValues=meanPredictedValue,
            yValues=fractionPositive,
            curveName="Calibration"
        )
        
        return MetricsResult(
            metrics=metrics,
            metadata={
                "calculator": self.getName(),
                "curveData": curveData.toDict(),
                "nBins": self.nBins,
                "strategy": self.strategy
            }
        )
    
    def getName(self) -> str:
        return "CalibrationCurveCalculator"


class LearningCurveCalculator:
    """
    Learning Curve calculator.
    
    Analyzes model performance as training size increases.
    """
    
    def __init__(
        self,
        trainSizes: Optional[List[float]] = None,
        cv: int = 5,
        scoring: str = "accuracy"
    ):
        """
        Initialize learning curve calculator.
        
        Args:
            trainSizes: Training set sizes (fractions or absolute)
            cv: Number of cross-validation folds
            scoring: Metric to use
        """
        self.trainSizes = trainSizes or [0.1, 0.2, 0.4, 0.6, 0.8, 1.0]
        self.cv = cv
        self.scoring = scoring
        
    def calculate(
        self,
        model: Any,
        X: np.ndarray,
        y: np.ndarray
    ) -> Dict[str, Any]:
        """
        Calculate learning curve.
        
        Args:
            model: Model to evaluate
            X: Features
            y: Labels
            
        Returns:
            Learning curve data
        """
        from sklearn.model_selection import learning_curve
        
        trainSizes, trainScores, testScores = learning_curve(
            model, X, y,
            train_sizes=self.trainSizes,
            cv=self.cv,
            scoring=self.scoring,
            n_jobs=-1,
            shuffle=True
        )
        
        return {
            "trainSizes": trainSizes.tolist(),
            "trainScoresMean": np.mean(trainScores, axis=1).tolist(),
            "trainScoresStd": np.std(trainScores, axis=1).tolist(),
            "testScoresMean": np.mean(testScores, axis=1).tolist(),
            "testScoresStd": np.std(testScores, axis=1).tolist(),
            "scoring": self.scoring
        }
