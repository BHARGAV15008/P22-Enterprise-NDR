"""
Classification Metrics Module
==============================
Comprehensive classification metrics calculation.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import logging
from dataclasses import dataclass, field

from encryptedTrafficIDS.evaluation.metricsCalculators.baseMetrics import (
    MetricsConfig, MetricsResult, BaseMetricsCalculator
)

logger = logging.getLogger(__name__)


class ClassificationMetricsCalculator(BaseMetricsCalculator):
    """
    Comprehensive classification metrics calculator.
    
    Calculates accuracy, precision, recall, F1, ROC AUC, etc.
    """
    
    def calculate(
        self,
        yTrue: np.ndarray,
        yPred: np.ndarray,
        yProba: Optional[np.ndarray] = None
    ) -> MetricsResult:
        """
        Calculate all classification metrics.
        
        Args:
            yTrue: True labels
            yPred: Predicted labels
            yProba: Predicted probabilities (optional, for ROC AUC)
            
        Returns:
            Comprehensive metrics result
        """
        from sklearn.metrics import (
            accuracy_score, precision_score, recall_score, f1_score,
            confusion_matrix, classification_report, 
            balanced_accuracy_score, matthews_corrcoef,
            cohen_kappa_score, log_loss, brier_score_loss
        )
        
        metrics = {}
        
        # Basic metrics
        metrics["accuracy"] = self._round(accuracy_score(yTrue, yPred))
        metrics["balancedAccuracy"] = self._round(balanced_accuracy_score(yTrue, yPred))
        
        # Precision, Recall, F1
        metrics["precision"] = self._round(precision_score(
            yTrue, yPred, average=self.config.average, zero_division=0
        ))
        metrics["recall"] = self._round(recall_score(
            yTrue, yPred, average=self.config.average, zero_division=0
        ))
        metrics["f1"] = self._round(f1_score(
            yTrue, yPred, average=self.config.average, zero_division=0
        ))
        
        # Additional metrics
        metrics["matthewsCorrcoef"] = self._round(matthews_corrcoef(yTrue, yPred))
        metrics["cohenKappa"] = self._round(cohen_kappa_score(yTrue, yPred))
        
        # Probability-based metrics
        if yProba is not None:
            try:
                from sklearn.metrics import roc_auc_score
                
                # Handle binary vs multiclass
                if len(np.unique(yTrue)) == 2:
                    # Binary classification
                    if yProba.ndim == 2:
                        proba = yProba[:, 1]
                    else:
                        proba = yProba
                    metrics["rocAuc"] = self._round(roc_auc_score(yTrue, proba))
                    metrics["logLoss"] = self._round(log_loss(yTrue, proba))
                    metrics["brierScore"] = self._round(brier_score_loss(yTrue, proba))
                else:
                    # Multiclass
                    metrics["rocAuc"] = self._round(roc_auc_score(
                        yTrue, yProba, 
                        multi_class=self.config.multiClass,
                        average=self.config.average
                    ))
                    metrics["logLoss"] = self._round(log_loss(yTrue, yProba))
            except Exception as e:
                logger.warning(f"Could not calculate probability metrics: {e}")
        
        # Confusion matrix
        confMatrix = confusion_matrix(yTrue, yPred)
        
        # Classification report
        report = classification_report(
            yTrue, yPred, 
            output_dict=True,
            zero_division=0
        )
        
        # Per-class metrics
        perClassMetrics = self._getPerClassMetrics(yTrue, yPred, yProba)
        
        return MetricsResult(
            metrics=metrics,
            confusionMatrix=confMatrix,
            classificationReport=report,
            perClassMetrics=perClassMetrics,
            metadata={"calculator": self.getName(), "average": self.config.average}
        )
    
    def _getPerClassMetrics(
        self,
        yTrue: np.ndarray,
        yPred: np.ndarray,
        yProba: Optional[np.ndarray] = None
    ) -> Dict[str, Dict[str, float]]:
        """Calculate per-class metrics."""
        from sklearn.metrics import precision_score, recall_score, f1_score
        
        classes = np.unique(np.concatenate([yTrue, yPred]))
        perClass = {}
        
        for cls in classes:
            clsStr = str(cls)
            perClass[clsStr] = {
                "precision": self._round(precision_score(
                    yTrue, yPred, labels=[cls], average="micro", zero_division=0
                )),
                "recall": self._round(recall_score(
                    yTrue, yPred, labels=[cls], average="micro", zero_division=0
                )),
                "f1": self._round(f1_score(
                    yTrue, yPred, labels=[cls], average="micro", zero_division=0
                )),
                "support": int(np.sum(yTrue == cls))
            }
            
        return perClass
    
    def getName(self) -> str:
        return "ClassificationMetricsCalculator"


class BinaryClassificationMetrics(BaseMetricsCalculator):
    """
    Binary classification metrics calculator.
    
    Includes sensitivity, specificity, and other binary-specific metrics.
    """
    
    def calculate(
        self,
        yTrue: np.ndarray,
        yPred: np.ndarray,
        yProba: Optional[np.ndarray] = None
    ) -> MetricsResult:
        """
        Calculate binary classification metrics.
        
        Args:
            yTrue: True labels (0/1)
            yPred: Predicted labels (0/1)
            yProba: Predicted probabilities for positive class
            
        Returns:
            Binary classification metrics
        """
        from sklearn.metrics import (
            accuracy_score, precision_score, recall_score, f1_score,
            confusion_matrix, roc_auc_score, average_precision_score,
            brier_score_loss, log_loss
        )
        
        metrics = {}
        
        # Confusion matrix components
        tn, fp, fn, tp = confusion_matrix(yTrue, yPred).ravel()
        
        # Basic metrics
        metrics["accuracy"] = self._round((tp + tn) / (tp + tn + fp + fn))
        metrics["precision"] = self._round(tp / (tp + fp) if (tp + fp) > 0 else 0)
        metrics["recall"] = self._round(tp / (tp + fn) if (tp + fn) > 0 else 0)
        metrics["f1"] = self._round(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0)
        
        # Binary-specific metrics
        metrics["sensitivity"] = metrics["recall"]  # Same as recall (TPR)
        metrics["specificity"] = self._round(tn / (tn + fp) if (tn + fp) > 0 else 0)
        metrics["falsePositiveRate"] = self._round(fp / (fp + tn) if (fp + tn) > 0 else 0)
        metrics["falseNegativeRate"] = self._round(fn / (fn + tp) if (fn + tp) > 0 else 0)
        
        # PPV/NPV
        metrics["positivePredictiveValue"] = metrics["precision"]
        metrics["negativePredictiveValue"] = self._round(tn / (tn + fn) if (tn + fn) > 0 else 0)
        
        # Prevalence and detection rates
        total = tp + tn + fp + fn
        metrics["prevalence"] = self._round((tp + fn) / total)
        metrics["detectionRate"] = self._round(tp / total)
        metrics["detectionPrevalence"] = self._round((tp + fp) / total)
        
        # Balanced accuracy
        metrics["balancedAccuracy"] = self._round((metrics["sensitivity"] + metrics["specificity"]) / 2)
        
        # Informedness (Youden's J)
        metrics["informedness"] = self._round(metrics["sensitivity"] + metrics["specificity"] - 1)
        
        # Markedness
        metrics["markedness"] = self._round(
            metrics["positivePredictiveValue"] + metrics["negativePredictiveValue"] - 1
        )
        
        # Matthews correlation coefficient
        metrics["mcc"] = self._round(
            (tp * tn - fp * fn) / np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
            if (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn) > 0 else 0
        )
        
        # Probability-based metrics
        if yProba is not None:
            if yProba.ndim == 2:
                proba = yProba[:, 1]
            else:
                proba = yProba
                
            metrics["rocAuc"] = self._round(roc_auc_score(yTrue, proba))
            metrics["averagePrecision"] = self._round(average_precision_score(yTrue, proba))
            metrics["brierScore"] = self._round(brier_score_loss(yTrue, proba))
            metrics["logLoss"] = self._round(log_loss(yTrue, proba))
            
        confMatrix = confusion_matrix(yTrue, yPred)
        
        return MetricsResult(
            metrics=metrics,
            confusionMatrix=confMatrix,
            metadata={
                "calculator": self.getName(),
                "truePositives": int(tp),
                "trueNegatives": int(tn),
                "falsePositives": int(fp),
                "falseNegatives": int(fn)
            }
        )
    
    def getName(self) -> str:
        return "BinaryClassificationMetrics"


class MultiClassMetrics(BaseMetricsCalculator):
    """
    Multi-class classification metrics calculator.
    
    Handles one-vs-rest and one-vs-one strategies.
    """
    
    def calculate(
        self,
        yTrue: np.ndarray,
        yPred: np.ndarray,
        yProba: Optional[np.ndarray] = None
    ) -> MetricsResult:
        """
        Calculate multi-class classification metrics.
        
        Args:
            yTrue: True labels
            yPred: Predicted labels
            yProba: Predicted probabilities (n_samples, n_classes)
            
        Returns:
            Multi-class metrics
        """
        from sklearn.metrics import (
            accuracy_score, precision_score, recall_score, f1_score,
            confusion_matrix, classification_report,
            balanced_accuracy_score, top_k_accuracy_score
        )
        
        metrics = {}
        
        # Basic metrics
        metrics["accuracy"] = self._round(accuracy_score(yTrue, yPred))
        metrics["balancedAccuracy"] = self._round(balanced_accuracy_score(yTrue, yPred))
        
        # Averaged metrics
        for avg in ["micro", "macro", "weighted"]:
            metrics[f"precision_{avg}"] = self._round(precision_score(
                yTrue, yPred, average=avg, zero_division=0
            ))
            metrics[f"recall_{avg}"] = self._round(recall_score(
                yTrue, yPred, average=avg, zero_division=0
            ))
            metrics[f"f1_{avg}"] = self._round(f1_score(
                yTrue, yPred, average=avg, zero_division=0
            ))
        
        # Probability-based metrics
        if yProba is not None:
            from sklearn.metrics import roc_auc_score, log_loss
            
            try:
                # ROC AUC with different strategies
                for multiClass in ["ovr", "ovo"]:
                    metrics[f"rocAuc_{multiClass}"] = self._round(roc_auc_score(
                        yTrue, yProba, multi_class=multiClass, average="weighted"
                    ))
                    
                # Top-k accuracy
                nClasses = yProba.shape[1]
                for k in [1, 2, 3]:
                    if k <= nClasses:
                        metrics[f"top{k}Accuracy"] = self._round(
                            top_k_accuracy_score(yTrue, yProba, k=k)
                        )
                        
                # Log loss
                metrics["logLoss"] = self._round(log_loss(yTrue, yProba))
                
            except Exception as e:
                logger.warning(f"Could not calculate probability metrics: {e}")
        
        # Confusion matrix and classification report
        confMatrix = confusion_matrix(yTrue, yPred)
        report = classification_report(yTrue, yPred, output_dict=True, zero_division=0)
        
        # Per-class metrics
        perClassMetrics = {}
        classes = np.unique(np.concatenate([yTrue, yPred]))
        
        for cls in classes:
            clsStr = str(cls)
            perClassMetrics[clsStr] = {
                "precision": self._round(precision_score(
                    yTrue, yPred, labels=[cls], average="micro", zero_division=0
                )),
                "recall": self._round(recall_score(
                    yTrue, yPred, labels=[cls], average="micro", zero_division=0
                )),
                "f1": self._round(f1_score(
                    yTrue, yPred, labels=[cls], average="micro", zero_division=0
                )),
                "support": int(np.sum(yTrue == cls))
            }
        
        return MetricsResult(
            metrics=metrics,
            confusionMatrix=confMatrix,
            classificationReport=report,
            perClassMetrics=perClassMetrics,
            metadata={"calculator": self.getName(), "nClasses": len(classes)}
        )
    
    def getName(self) -> str:
        return "MultiClassMetrics"


class ThresholdMetrics(BaseMetricsCalculator):
    """
    Threshold-based metrics calculator.
    
    Analyzes metrics across different classification thresholds.
    """
    
    def __init__(
        self,
        thresholds: Optional[List[float]] = None,
        nThresholds: int = 100,
        config: Optional[MetricsConfig] = None
    ):
        """
        Initialize threshold metrics calculator.
        
        Args:
            thresholds: Specific thresholds to evaluate
            nThresholds: Number of thresholds if not specified
            config: Metrics configuration
        """
        super().__init__(config)
        
        if thresholds is None:
            self.thresholds = np.linspace(0, 1, nThresholds)
        else:
            self.thresholds = np.array(thresholds)
            
    def calculate(
        self,
        yTrue: np.ndarray,
        yPred: np.ndarray,
        yProba: Optional[np.ndarray] = None
    ) -> MetricsResult:
        """
        Calculate metrics at different thresholds.
        
        Args:
            yTrue: True labels
            yPred: Predicted labels (not used directly)
            yProba: Predicted probabilities (required)
            
        Returns:
            Threshold metrics including optimal threshold
        """
        if yProba is None:
            raise ValueError("Probability scores are required for threshold analysis")
            
        from sklearn.metrics import (
            precision_recall_curve, roc_curve, f1_score
        )
        
        if yProba.ndim == 2:
            proba = yProba[:, 1]
        else:
            proba = yProba
        
        # Calculate curves
        precisions, recalls, prThresholds = precision_recall_curve(yTrue, proba)
        fprs, tprs, rocThresholds = roc_curve(yTrue, proba)
        
        # Find optimal thresholds
        # Youden's J statistic for ROC
        jStatistics = tprs - fprs
        optimalIdxRoc = np.argmax(jStatistics)
        optimalThresholdRoc = rocThresholds[optimalIdxRoc]
        
        # F1-based optimal threshold
        f1Scores = []
        for thresh in self.thresholds:
            predAtThresh = (proba >= thresh).astype(int)
            f1 = f1_score(yTrue, predAtThresh, zero_division=0)
            f1Scores.append(f1)
            
        optimalIdxF1 = np.argmax(f1Scores)
        optimalThresholdF1 = self.thresholds[optimalIdxF1]
        
        # Best predictions at optimal threshold
        bestPred = (proba >= optimalThresholdF1).astype(int)
        
        metrics = {
            "optimalThresholdRoc": self._round(optimalThresholdRoc),
            "optimalThresholdF1": self._round(optimalThresholdF1),
            "maxJStatistic": self._round(jStatistics[optimalIdxRoc]),
            "maxF1": self._round(f1Scores[optimalIdxF1]),
            "sensitivityAtOptimal": self._round(tprs[optimalIdxRoc]),
            "specificityAtOptimal": self._round(1 - fprs[optimalIdxRoc])
        }
        
        return MetricsResult(
            metrics=metrics,
            metadata={
                "calculator": self.getName(),
                "thresholds": self.thresholds.tolist(),
                "f1Scores": f1Scores,
                "precisions": precisions.tolist(),
                "recalls": recalls.tolist(),
                "fprs": fprs.tolist(),
                "tprs": tprs.tolist()
            }
        )
    
    def getName(self) -> str:
        return "ThresholdMetrics"


class AnomalyDetectionMetrics(BaseMetricsCalculator):
    """
    Anomaly detection metrics calculator.
    
    Specialized metrics for imbalanced anomaly detection.
    """
    
    def calculate(
        self,
        yTrue: np.ndarray,
        yPred: np.ndarray,
        yProba: Optional[np.ndarray] = None
    ) -> MetricsResult:
        """
        Calculate anomaly detection metrics.
        
        Assumes 1=anomaly, 0=normal.
        
        Args:
            yTrue: True labels
            yPred: Predicted labels
            yProba: Anomaly scores
            
        Returns:
            Anomaly detection metrics
        """
        from sklearn.metrics import (
            confusion_matrix, precision_score, recall_score, f1_score,
            average_precision_score, roc_auc_score
        )
        
        metrics = {}
        
        tn, fp, fn, tp = confusion_matrix(yTrue, yPred).ravel()
        
        # Detection metrics
        metrics["detectionRate"] = self._round(tp / (tp + fn) if (tp + fn) > 0 else 0)
        metrics["falseAlarmRate"] = self._round(fp / (fp + tn) if (fp + tn) > 0 else 0)
        metrics["precision"] = self._round(tp / (tp + fp) if (tp + fp) > 0 else 0)
        metrics["recall"] = metrics["detectionRate"]
        metrics["f1"] = self._round(f1_score(yTrue, yPred, pos_label=1, zero_division=0))
        
        # Cost-sensitive metrics
        # Assuming false negatives (missed attacks) are more costly
        fnCost = 10  # Cost of missing an attack
        fpCost = 1   # Cost of false alarm
        metrics["weightedCost"] = self._round((fn * fnCost + fp * fpCost) / len(yTrue))
        
        # Probability-based
        if yProba is not None:
            if yProba.ndim == 2:
                scores = yProba[:, 1]
            else:
                scores = yProba
                
            metrics["rocAuc"] = self._round(roc_auc_score(yTrue, scores))
            metrics["averagePrecision"] = self._round(average_precision_score(yTrue, scores))
            
        confMatrix = confusion_matrix(yTrue, yPred)
        
        return MetricsResult(
            metrics=metrics,
            confusionMatrix=confMatrix,
            metadata={
                "calculator": self.getName(),
                "anomalyRatio": float(np.mean(yTrue)),
                "detectedAnomalies": int(tp),
                "missedAnomalies": int(fn),
                "falseAlarms": int(fp)
            }
        )
    
    def getName(self) -> str:
        return "AnomalyDetectionMetrics"
