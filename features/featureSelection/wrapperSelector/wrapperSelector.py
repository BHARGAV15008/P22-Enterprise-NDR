"""
Wrapper-based Feature Selection Module
=======================================
Feature selection using model-based wrappers.
"""

from typing import Any, Callable, Dict, List, Optional, Tuple
import pandas as pd
import numpy as np
from abc import ABC

from ..baseSelector import BaseSelector, SelectionConfig, SelectionResult


class RFESelector(BaseSelector):
    """
    Recursive Feature Elimination selector.
    
    Iteratively removes least important features.
    """
    
    def __init__(
        self,
        config: Optional[SelectionConfig] = None,
        estimator: Any = None,
        step: int = 1
    ):
        """
        Initialize RFE selector.
        
        Args:
            config: Selection configuration
            estimator: Estimator with feature_importances_ or coef_
            step: Number of features to remove per iteration
        """
        super().__init__(config)
        self.estimator = estimator
        self.step = step
        self._supportMask: Optional[np.ndarray] = None
        
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "RFESelector":
        """
        Fit RFE selector.
        
        Args:
            X: Feature DataFrame
            y: Target series
            
        Returns:
            Fitted selector
        """
        if self.estimator is None:
            # Use default estimator (simplified)
            from sklearn.ensemble import RandomForestClassifier
            self.estimator = RandomForestClassifier(n_estimators=50, random_state=42)
            
        nFeatures = len(X.columns)
        nToSelect = self._determineNFeatures(nFeatures)
        
        # Initialize
        columns = X.columns.tolist()
        remainingFeatures = columns.copy()
        rankings = {col: 0 for col in columns}
        currentRank = nFeatures
        
        while len(remainingFeatures) > nToSelect:
            # Train model on remaining features
            XSubset = X[remainingFeatures].fillna(0)
            
            try:
                self.estimator.fit(XSubset, y)
                
                # Get feature importances
                if hasattr(self.estimator, "feature_importances_"):
                    importances = self.estimator.feature_importances_
                elif hasattr(self.estimator, "coef_"):
                    importances = np.abs(self.estimator.coef_).ravel()
                    if len(importances) != len(remainingFeatures):
                        importances = np.abs(self.estimator.coef_[0])
                else:
                    raise ValueError("Estimator has no feature_importances_ or coef_")
                    
                # Determine features to remove
                nToRemove = min(self.step, len(remainingFeatures) - nToSelect)
                sortedIndices = np.argsort(importances)[:nToRemove]
                
                # Remove least important features
                toRemove = [remainingFeatures[i] for i in sortedIndices]
                
                for feature in toRemove:
                    rankings[feature] = currentRank
                    currentRank -= 1
                    remainingFeatures.remove(feature)
                    
            except Exception as e:
                # If training fails, break
                break
                
        # Assign remaining rankings
        for feature in remainingFeatures:
            rankings[feature] = currentRank
            currentRank -= 1
            
        self._selectedFeatures = remainingFeatures
        self._featureRankings = rankings
        self._supportMask = np.array([col in remainingFeatures for col in columns])
        
        self._isFitted = True
        return self
    
    def select(self, X: pd.DataFrame) -> pd.DataFrame:
        """Select features remaining after RFE."""
        if not self._isFitted:
            raise ValueError("Selector not fitted. Call fit() first.")
            
        return X[self._selectedFeatures]
    
    def getName(self) -> str:
        return "RFESelector"


class SFSSelector(BaseSelector):
    """
    Sequential Forward Selection selector.
    
    Greedily adds best features one at a time.
    """
    
    def __init__(
        self,
        config: Optional[SelectionConfig] = None,
        estimator: Any = None,
        scoringFunc: Optional[Callable] = None,
        cv: int = 3
    ):
        """
        Initialize SFS selector.
        
        Args:
            config: Selection configuration
            estimator: Estimator with fit/predict
            scoringFunc: Scoring function
            cv: Cross-validation folds
        """
        super().__init__(config)
        self.estimator = estimator
        self.scoringFunc = scoringFunc
        self.cv = cv
        
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "SFSSelector":
        """
        Fit SFS selector.
        
        Args:
            X: Feature DataFrame
            y: Target series
            
        Returns:
            Fitted selector
        """
        if self.estimator is None:
            from sklearn.ensemble import RandomForestClassifier
            self.estimator = RandomForestClassifier(n_estimators=50, random_state=42)
            
        nFeatures = len(X.columns)
        nToSelect = self._determineNFeatures(nFeatures)
        
        columns = X.columns.tolist()
        selectedFeatures: List[str] = []
        remainingFeatures = columns.copy()
        featureScores: Dict[str, float] = {}
        
        for iteration in range(nToSelect):
            bestScore = -np.inf
            bestFeature = None
            
            for feature in remainingFeatures:
                # Evaluate adding this feature
                candidateFeatures = selectedFeatures + [feature]
                XSubset = X[candidateFeatures].fillna(0)
                
                score = self._evaluateFeatures(XSubset, y)
                
                if score > bestScore:
                    bestScore = score
                    bestFeature = feature
                    
            if bestFeature:
                selectedFeatures.append(bestFeature)
                remainingFeatures.remove(bestFeature)
                featureScores[bestFeature] = bestScore
                
        self._selectedFeatures = selectedFeatures
        self._featureRankings = featureScores
        
        self._isFitted = True
        return self
    
    def _evaluateFeatures(self, X: pd.DataFrame, y: pd.Series) -> float:
        """Evaluate feature set using cross-validation."""
        from sklearn.model_selection import cross_val_score
        
        try:
            scores = cross_val_score(
                self.estimator, X, y, cv=min(self.cv, len(X) // 3),
                scoring="accuracy"
            )
            return np.mean(scores)
        except Exception:
            return 0.0
    
    def select(self, X: pd.DataFrame) -> pd.DataFrame:
        """Select forward-selected features."""
        if not self._isFitted:
            raise ValueError("Selector not fitted. Call fit() first.")
            
        return X[self._selectedFeatures]
    
    def getName(self) -> str:
        return "SFSSelector"


class SBSSelector(BaseSelector):
    """
    Sequential Backward Selection selector.
    
    Greedily removes worst features one at a time.
    """
    
    def __init__(
        self,
        config: Optional[SelectionConfig] = None,
        estimator: Any = None,
        cv: int = 3
    ):
        """
        Initialize SBS selector.
        
        Args:
            config: Selection configuration
            estimator: Estimator with fit/predict
            cv: Cross-validation folds
        """
        super().__init__(config)
        self.estimator = estimator
        self.cv = cv
        
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "SBSSelector":
        """
        Fit SBS selector.
        
        Args:
            X: Feature DataFrame
            y: Target series
            
        Returns:
            Fitted selector
        """
        if self.estimator is None:
            from sklearn.ensemble import RandomForestClassifier
            self.estimator = RandomForestClassifier(n_estimators=50, random_state=42)
            
        nFeatures = len(X.columns)
        nToSelect = self._determineNFeatures(nFeatures)
        
        remainingFeatures = X.columns.tolist()
        removedFeatures: Dict[str, int] = {}
        currentRank = 1
        
        while len(remainingFeatures) > nToSelect:
            worstScore = np.inf
            worstFeature = None
            
            for feature in remainingFeatures:
                # Evaluate removing this feature
                candidateFeatures = [f for f in remainingFeatures if f != feature]
                
                if not candidateFeatures:
                    continue
                    
                XSubset = X[candidateFeatures].fillna(0)
                score = self._evaluateFeatures(XSubset, y)
                
                # Lower score = worse feature to keep = remove it
                if score > worstScore or worstFeature is None:
                    # Actually we want to remove feature that when removed improves score most
                    pass
                    
            # Find feature whose removal hurts least (or helps most)
            baseScore = self._evaluateFeatures(X[remainingFeatures].fillna(0), y)
            bestImprovement = -np.inf
            
            for feature in remainingFeatures:
                candidateFeatures = [f for f in remainingFeatures if f != feature]
                
                if not candidateFeatures:
                    continue
                    
                XSubset = X[candidateFeatures].fillna(0)
                score = self._evaluateFeatures(XSubset, y)
                improvement = score - baseScore
                
                if improvement > bestImprovement:
                    bestImprovement = improvement
                    worstFeature = feature
                    
            if worstFeature:
                removedFeatures[worstFeature] = currentRank
                remainingFeatures.remove(worstFeature)
                currentRank += 1
            else:
                break
                
        self._selectedFeatures = remainingFeatures
        
        # Assign rankings (higher = better)
        maxRank = len(X.columns)
        self._featureRankings = {
            f: maxRank - removedFeatures.get(f, 0)
            for f in X.columns
        }
        
        self._isFitted = True
        return self
    
    def _evaluateFeatures(self, X: pd.DataFrame, y: pd.Series) -> float:
        """Evaluate feature set using cross-validation."""
        from sklearn.model_selection import cross_val_score
        
        try:
            scores = cross_val_score(
                self.estimator, X, y, cv=min(self.cv, len(X) // 3),
                scoring="accuracy"
            )
            return np.mean(scores)
        except Exception:
            return 0.0
    
    def select(self, X: pd.DataFrame) -> pd.DataFrame:
        """Select backward-selected features."""
        if not self._isFitted:
            raise ValueError("Selector not fitted. Call fit() first.")
            
        return X[self._selectedFeatures]
    
    def getName(self) -> str:
        return "SBSSelector"


class BorutaSelector(BaseSelector):
    """
    Boruta feature selection.
    
    Uses shadow features to determine importance.
    """
    
    def __init__(
        self,
        config: Optional[SelectionConfig] = None,
        estimator: Any = None,
        nIterations: int = 100,
        alpha: float = 0.05
    ):
        """
        Initialize Boruta selector.
        
        Args:
            config: Selection configuration
            estimator: Tree-based estimator
            nIterations: Number of iterations
            alpha: Significance level
        """
        super().__init__(config)
        self.estimator = estimator
        self.nIterations = nIterations
        self.alpha = alpha
        
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "BorutaSelector":
        """
        Fit Boruta selector.
        
        Args:
            X: Feature DataFrame
            y: Target series
            
        Returns:
            Fitted selector
        """
        if self.estimator is None:
            from sklearn.ensemble import RandomForestClassifier
            self.estimator = RandomForestClassifier(
                n_estimators=100, random_state=self.config.randomState
            )
            
        columns = X.columns.tolist()
        nFeatures = len(columns)
        
        # Track hits (times feature beat max shadow)
        hits = np.zeros(nFeatures)
        
        for iteration in range(self.nIterations):
            # Create shadow features (shuffled copies)
            XShadow = X.apply(np.random.permutation)
            XShadow.columns = [f"shadow_{c}" for c in columns]
            
            # Combine original and shadow features
            XCombined = pd.concat([X, XShadow], axis=1).fillna(0)
            
            # Train model
            self.estimator.fit(XCombined, y)
            importances = self.estimator.feature_importances_
            
            # Split importances
            realImportances = importances[:nFeatures]
            shadowImportances = importances[nFeatures:]
            
            # Max shadow importance
            maxShadow = shadowImportances.max()
            
            # Count hits
            hits += (realImportances > maxShadow).astype(int)
            
        # Statistical test for significance
        # Feature is selected if hits significantly exceed random chance
        pValues = 1 - stats.binom.cdf(hits - 1, self.nIterations, 0.5)
        
        from scipy import stats
        
        # Select features with significant hits
        self._selectedFeatures = [
            columns[i] for i in range(nFeatures)
            if pValues[i] < self.alpha
        ]
        
        self._featureRankings = {columns[i]: hits[i] for i in range(nFeatures)}
        
        self._isFitted = True
        return self
    
    def select(self, X: pd.DataFrame) -> pd.DataFrame:
        """Select Boruta-confirmed features."""
        if not self._isFitted:
            raise ValueError("Selector not fitted. Call fit() first.")
            
        return X[self._selectedFeatures]
    
    def getName(self) -> str:
        return "BorutaSelector"


class WrapperSelector:
    """
    Combined wrapper selector supporting multiple methods.
    """
    
    METHODS = {
        "rfe": RFESelector,
        "sfs": SFSSelector,
        "sbs": SBSSelector,
        "boruta": BorutaSelector
    }
    
    def __init__(
        self,
        method: str = "rfe",
        config: Optional[SelectionConfig] = None,
        **kwargs
    ):
        """
        Initialize wrapper selector.
        
        Args:
            method: Selection method
            config: Selection configuration
            **kwargs: Method-specific parameters
        """
        if method not in self.METHODS:
            raise ValueError(f"Unknown method: {method}")
            
        self.method = method
        self._selector = self.METHODS[method](config, **kwargs)
        
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "WrapperSelector":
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
        """Get available wrapper methods."""
        return list(cls.METHODS.keys())
