"""
Filter-based Feature Selection Module
======================================
Feature selection using statistical tests.
"""

from typing import Any, Dict, List, Optional, Tuple
import pandas as pd
import numpy as np
from scipy import stats

from ..baseSelector import BaseSelector, SelectionConfig, SelectionResult


class VarianceSelector(BaseSelector):
    """
    Select features based on variance.
    
    Removes low-variance features.
    """
    
    def __init__(
        self,
        config: Optional[SelectionConfig] = None,
        varianceThreshold: float = 0.0
    ):
        """
        Initialize variance selector.
        
        Args:
            config: Selection configuration
            varianceThreshold: Minimum variance threshold
        """
        super().__init__(config)
        self.varianceThreshold = varianceThreshold
        self._variances: Dict[str, float] = {}
        
    def fit(self, X: pd.DataFrame, y: pd.Series = None) -> "VarianceSelector":
        """
        Fit selector by computing variances.
        
        Args:
            X: Feature DataFrame
            y: Target (unused for this selector)
            
        Returns:
            Fitted selector
        """
        # Compute variance for each column
        for col in X.columns:
            self._variances[col] = X[col].var()
            
        # Select features above threshold
        self._selectedFeatures = [
            col for col, var in self._variances.items()
            if var > self.varianceThreshold
        ]
        
        self._featureRankings = self._variances.copy()
        self._isFitted = True
        
        return self
    
    def select(self, X: pd.DataFrame) -> pd.DataFrame:
        """Select high-variance features."""
        if not self._isFitted:
            raise ValueError("Selector not fitted. Call fit() first.")
            
        return X[self._selectedFeatures]
    
    def getName(self) -> str:
        return "VarianceSelector"


class CorrelationSelector(BaseSelector):
    """
    Select features based on correlation with target.
    
    Uses Pearson, Spearman, or Kendall correlation.
    """
    
    def __init__(
        self,
        config: Optional[SelectionConfig] = None,
        method: str = "pearson",
        correlationThreshold: float = 0.0
    ):
        """
        Initialize correlation selector.
        
        Args:
            config: Selection configuration
            method: Correlation method (pearson, spearman, kendall)
            correlationThreshold: Minimum absolute correlation
        """
        super().__init__(config)
        self.method = method
        self.correlationThreshold = correlationThreshold
        
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "CorrelationSelector":
        """
        Fit selector by computing correlations.
        
        Args:
            X: Feature DataFrame
            y: Target series
            
        Returns:
            Fitted selector
        """
        correlations = {}
        
        for col in X.columns:
            try:
                if self.method == "pearson":
                    corr, _ = stats.pearsonr(X[col].fillna(0), y.fillna(0))
                elif self.method == "spearman":
                    corr, _ = stats.spearmanr(X[col].fillna(0), y.fillna(0))
                elif self.method == "kendall":
                    corr, _ = stats.kendalltau(X[col].fillna(0), y.fillna(0))
                else:
                    corr = 0.0
                    
                if np.isnan(corr):
                    corr = 0.0
                    
                correlations[col] = abs(corr)
            except Exception:
                correlations[col] = 0.0
                
        self._featureRankings = correlations
        
        # Select features above threshold
        if self.config.nFeatures:
            # Select top N
            sortedFeatures = sorted(correlations.items(), key=lambda x: x[1], reverse=True)
            self._selectedFeatures = [f[0] for f in sortedFeatures[:self.config.nFeatures]]
        else:
            # Select above threshold
            self._selectedFeatures = [
                col for col, corr in correlations.items()
                if corr >= self.correlationThreshold
            ]
            
        self._isFitted = True
        return self
    
    def select(self, X: pd.DataFrame) -> pd.DataFrame:
        """Select correlated features."""
        if not self._isFitted:
            raise ValueError("Selector not fitted. Call fit() first.")
            
        return X[self._selectedFeatures]
    
    def getName(self) -> str:
        return "CorrelationSelector"


class MutualInformationSelector(BaseSelector):
    """
    Select features based on mutual information.
    
    Works for both classification and regression.
    """
    
    def __init__(
        self,
        config: Optional[SelectionConfig] = None,
        nNeighbors: int = 3,
        isClassification: bool = True
    ):
        """
        Initialize mutual information selector.
        
        Args:
            config: Selection configuration
            nNeighbors: Number of neighbors for MI estimation
            isClassification: Whether task is classification
        """
        super().__init__(config)
        self.nNeighbors = nNeighbors
        self.isClassification = isClassification
        
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "MutualInformationSelector":
        """
        Fit selector by computing mutual information.
        
        Args:
            X: Feature DataFrame
            y: Target series
            
        Returns:
            Fitted selector
        """
        miScores = {}
        
        # Convert to numpy
        XValues = X.fillna(0).values
        yValues = y.values
        
        for i, col in enumerate(X.columns):
            try:
                mi = self._computeMutualInformation(XValues[:, i], yValues)
                miScores[col] = mi
            except Exception:
                miScores[col] = 0.0
                
        self._featureRankings = miScores
        
        # Select top features
        nFeatures = self._determineNFeatures(len(X.columns))
        sortedFeatures = sorted(miScores.items(), key=lambda x: x[1], reverse=True)
        self._selectedFeatures = [f[0] for f in sortedFeatures[:nFeatures]]
        
        self._isFitted = True
        return self
    
    def _computeMutualInformation(self, x: np.ndarray, y: np.ndarray) -> float:
        """
        Compute mutual information between feature and target.
        
        Simplified implementation using binning.
        """
        # Handle edge cases
        if len(np.unique(x)) <= 1:
            return 0.0
            
        # Discretize x if continuous
        nBins = min(len(np.unique(x)), 10)
        xBinned = pd.cut(x, bins=nBins, labels=False, duplicates="drop")
        xBinned = np.nan_to_num(xBinned, nan=0)
        
        if self.isClassification:
            yBinned = y
        else:
            nBinsY = min(len(np.unique(y)), 10)
            yBinned = pd.cut(y, bins=nBinsY, labels=False, duplicates="drop")
            yBinned = np.nan_to_num(yBinned, nan=0)
            
        # Compute joint and marginal probabilities
        nSamples = len(x)
        
        # Marginal for x
        xCounts = np.bincount(xBinned.astype(int))
        px = xCounts / nSamples
        
        # Marginal for y
        yCounts = np.bincount(yBinned.astype(int))
        py = yCounts / nSamples
        
        # Joint probability
        mi = 0.0
        for xi in range(len(px)):
            for yi in range(len(py)):
                mask = (xBinned == xi) & (yBinned == yi)
                pxy = mask.sum() / nSamples
                
                if pxy > 0 and px[xi] > 0 and py[yi] > 0:
                    mi += pxy * np.log(pxy / (px[xi] * py[yi]))
                    
        return max(0, mi)
    
    def select(self, X: pd.DataFrame) -> pd.DataFrame:
        """Select features with high mutual information."""
        if not self._isFitted:
            raise ValueError("Selector not fitted. Call fit() first.")
            
        return X[self._selectedFeatures]
    
    def getName(self) -> str:
        return "MutualInformationSelector"


class ChiSquareSelector(BaseSelector):
    """
    Select features using chi-square test.
    
    For classification with non-negative features.
    """
    
    def __init__(self, config: Optional[SelectionConfig] = None):
        """
        Initialize chi-square selector.
        
        Args:
            config: Selection configuration
        """
        super().__init__(config)
        
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "ChiSquareSelector":
        """
        Fit selector using chi-square test.
        
        Args:
            X: Feature DataFrame (non-negative)
            y: Target series (categorical)
            
        Returns:
            Fitted selector
        """
        chiScores = {}
        
        # Ensure non-negative values
        XPos = X.apply(lambda col: col - col.min() if col.min() < 0 else col)
        XPos = XPos.fillna(0)
        
        for col in X.columns:
            try:
                # Discretize feature
                nBins = min(len(XPos[col].unique()), 10)
                xBinned = pd.cut(XPos[col], bins=nBins, labels=False, duplicates="drop")
                xBinned = xBinned.fillna(0).astype(int)
                
                # Create contingency table
                contingency = pd.crosstab(xBinned, y)
                
                # Chi-square test
                chi2, pValue, _, _ = stats.chi2_contingency(contingency)
                chiScores[col] = chi2
                
            except Exception:
                chiScores[col] = 0.0
                
        self._featureRankings = chiScores
        
        # Select top features
        nFeatures = self._determineNFeatures(len(X.columns))
        sortedFeatures = sorted(chiScores.items(), key=lambda x: x[1], reverse=True)
        self._selectedFeatures = [f[0] for f in sortedFeatures[:nFeatures]]
        
        self._isFitted = True
        return self
    
    def select(self, X: pd.DataFrame) -> pd.DataFrame:
        """Select features with high chi-square scores."""
        if not self._isFitted:
            raise ValueError("Selector not fitted. Call fit() first.")
            
        return X[self._selectedFeatures]
    
    def getName(self) -> str:
        return "ChiSquareSelector"


class ANOVASelector(BaseSelector):
    """
    Select features using ANOVA F-test.
    
    For classification with continuous features.
    """
    
    def __init__(self, config: Optional[SelectionConfig] = None):
        """
        Initialize ANOVA selector.
        
        Args:
            config: Selection configuration
        """
        super().__init__(config)
        
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "ANOVASelector":
        """
        Fit selector using ANOVA F-test.
        
        Args:
            X: Feature DataFrame
            y: Target series (categorical)
            
        Returns:
            Fitted selector
        """
        fScores = {}
        
        classes = y.unique()
        
        for col in X.columns:
            try:
                # Group values by class
                groups = [X[col][y == c].dropna().values for c in classes]
                
                # Filter empty groups
                groups = [g for g in groups if len(g) > 0]
                
                if len(groups) < 2:
                    fScores[col] = 0.0
                    continue
                    
                # F-test
                fStat, _ = stats.f_oneway(*groups)
                
                if np.isnan(fStat):
                    fStat = 0.0
                    
                fScores[col] = fStat
                
            except Exception:
                fScores[col] = 0.0
                
        self._featureRankings = fScores
        
        # Select top features
        nFeatures = self._determineNFeatures(len(X.columns))
        sortedFeatures = sorted(fScores.items(), key=lambda x: x[1], reverse=True)
        self._selectedFeatures = [f[0] for f in sortedFeatures[:nFeatures]]
        
        self._isFitted = True
        return self
    
    def select(self, X: pd.DataFrame) -> pd.DataFrame:
        """Select features with high F-scores."""
        if not self._isFitted:
            raise ValueError("Selector not fitted. Call fit() first.")
            
        return X[self._selectedFeatures]
    
    def getName(self) -> str:
        return "ANOVASelector"


class FilterSelector:
    """
    Combined filter selector supporting multiple methods.
    """
    
    METHODS = {
        "variance": VarianceSelector,
        "correlation": CorrelationSelector,
        "mutual_information": MutualInformationSelector,
        "chi_square": ChiSquareSelector,
        "anova": ANOVASelector
    }
    
    def __init__(
        self,
        method: str = "mutual_information",
        config: Optional[SelectionConfig] = None,
        **kwargs
    ):
        """
        Initialize filter selector.
        
        Args:
            method: Selection method
            config: Selection configuration
            **kwargs: Method-specific parameters
        """
        if method not in self.METHODS:
            raise ValueError(f"Unknown method: {method}")
            
        self.method = method
        self._selector = self.METHODS[method](config, **kwargs)
        
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "FilterSelector":
        """Fit selector to data."""
        self._selector.fit(X, y)
        return self
    
    def select(self, X: pd.DataFrame) -> pd.DataFrame:
        """Select features."""
        return self._selector.select(X)
    
    def fitSelect(self, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        """Fit and select in one step."""
        return self.fit(X, y).select(X)
    
    def getSelectedFeatures(self) -> List[str]:
        """Get selected features."""
        return self._selector.getSelectedFeatures()
    
    def getFeatureRankings(self) -> Dict[str, float]:
        """Get feature rankings."""
        return self._selector.getFeatureRankings()
    
    @classmethod
    def getAvailableMethods(cls) -> List[str]:
        """Get available filter methods."""
        return list(cls.METHODS.keys())
