"""
Interaction Feature Engineering Module
=======================================
Creates feature interactions and combinations.
"""

from typing import Any, Dict, List, Optional, Tuple
import pandas as pd
import numpy as np
from itertools import combinations

from ..baseEngineer import BaseEngineer, EngineeringConfig, EngineeringResult


class PolynomialEngineer(BaseEngineer):
    """
    Polynomial feature engineer.
    
    Creates polynomial features up to specified degree.
    """
    
    def __init__(
        self,
        config: Optional[EngineeringConfig] = None,
        degree: int = 2,
        interactionOnly: bool = False,
        includeBias: bool = False
    ):
        """
        Initialize polynomial engineer.
        
        Args:
            config: Engineering configuration
            degree: Maximum polynomial degree
            interactionOnly: Only interaction terms (no powers)
            includeBias: Include bias term
        """
        super().__init__(config)
        self.degree = degree
        self.interactionOnly = interactionOnly
        self.includeBias = includeBias
        self._polynomialFeatures: List[Tuple[str, ...]] = []
        
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "PolynomialEngineer":
        """
        Fit polynomial engineer.
        
        Args:
            X: Feature DataFrame
            y: Target series (unused)
            
        Returns:
            Fitted engineer
        """
        self._originalFeatures = X.columns.tolist()
        self._polynomialFeatures = []
        
        numericCols = X.select_dtypes(include=[np.number]).columns.tolist()
        
        # Generate polynomial combinations
        for deg in range(2, self.degree + 1):
            for combo in combinations(numericCols, deg):
                self._polynomialFeatures.append(combo)
                
            # Add powers if not interaction only
            if not self.interactionOnly:
                for col in numericCols:
                    self._polynomialFeatures.append(tuple([col] * deg))
                    
        # Limit total new features
        maxNew = self.config.maxNewFeatures - len(self._originalFeatures)
        self._polynomialFeatures = self._polynomialFeatures[:maxNew]
        
        # Generate feature names
        self._newFeatures = []
        for combo in self._polynomialFeatures:
            if len(set(combo)) == 1:
                name = f"{combo[0]}^{len(combo)}"
            else:
                name = "_x_".join(combo)
            self._newFeatures.append(name)
            
        self._isFitted = True
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform with polynomial features.
        
        Args:
            X: Feature DataFrame
            
        Returns:
            DataFrame with polynomial features
        """
        if not self._isFitted:
            raise ValueError("Engineer not fitted. Call fit() first.")
            
        X = self._sanitizeData(X)
        result = X.copy()
        
        for combo, name in zip(self._polynomialFeatures, self._newFeatures):
            try:
                product = np.ones(len(X))
                for col in combo:
                    product *= X[col].values
                result[name] = product
            except Exception:
                result[name] = 0
                
        return self._limitFeatures(result)
    
    def getName(self) -> str:
        return f"PolynomialEngineer(degree={self.degree})"


class InteractionEngineer(BaseEngineer):
    """
    Feature interaction engineer.
    
    Creates multiplicative and additive interactions.
    """
    
    def __init__(
        self,
        config: Optional[EngineeringConfig] = None,
        interactionType: str = "multiply",
        maxInteractions: int = 100
    ):
        """
        Initialize interaction engineer.
        
        Args:
            config: Engineering configuration
            interactionType: "multiply", "add", "subtract", "divide", "all"
            maxInteractions: Maximum number of interactions
        """
        super().__init__(config)
        self.interactionType = interactionType
        self.maxInteractions = maxInteractions
        self._interactions: List[Tuple[str, str, str]] = []
        
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "InteractionEngineer":
        """
        Fit interaction engineer.
        
        Args:
            X: Feature DataFrame
            y: Target series (unused)
            
        Returns:
            Fitted engineer
        """
        self._originalFeatures = X.columns.tolist()
        numericCols = X.select_dtypes(include=[np.number]).columns.tolist()
        
        self._interactions = []
        operations = []
        
        if self.interactionType == "all":
            operations = ["multiply", "add", "subtract", "divide"]
        else:
            operations = [self.interactionType]
            
        for op in operations:
            for col1, col2 in combinations(numericCols, 2):
                if len(self._interactions) >= self.maxInteractions:
                    break
                self._interactions.append((col1, col2, op))
                
        # Generate feature names
        self._newFeatures = []
        opSymbols = {
            "multiply": "*",
            "add": "+",
            "subtract": "-",
            "divide": "/"
        }
        
        for col1, col2, op in self._interactions:
            symbol = opSymbols.get(op, op)
            self._newFeatures.append(f"{col1}{symbol}{col2}")
            
        self._isFitted = True
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform with interaction features.
        
        Args:
            X: Feature DataFrame
            
        Returns:
            DataFrame with interaction features
        """
        if not self._isFitted:
            raise ValueError("Engineer not fitted. Call fit() first.")
            
        X = self._sanitizeData(X)
        result = X.copy()
        
        for (col1, col2, op), name in zip(self._interactions, self._newFeatures):
            try:
                if op == "multiply":
                    result[name] = X[col1] * X[col2]
                elif op == "add":
                    result[name] = X[col1] + X[col2]
                elif op == "subtract":
                    result[name] = X[col1] - X[col2]
                elif op == "divide":
                    # Avoid division by zero
                    result[name] = X[col1] / (X[col2].replace(0, np.nan))
                    result[name] = result[name].fillna(0)
            except Exception:
                result[name] = 0
                
        return self._limitFeatures(result)
    
    def getName(self) -> str:
        return f"InteractionEngineer({self.interactionType})"


class RatioEngineer(BaseEngineer):
    """
    Feature ratio engineer.
    
    Creates ratio-based features.
    """
    
    def __init__(
        self,
        config: Optional[EngineeringConfig] = None,
        ratioType: str = "pairwise",
        denominatorThreshold: float = 1e-10
    ):
        """
        Initialize ratio engineer.
        
        Args:
            config: Engineering configuration
            ratioType: "pairwise", "toSum", "toMean"
            denominatorThreshold: Minimum denominator value
        """
        super().__init__(config)
        self.ratioType = ratioType
        self.denominatorThreshold = denominatorThreshold
        self._ratioPairs: List[Tuple[str, str]] = []
        self._columnStats: Dict[str, float] = {}
        
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "RatioEngineer":
        """
        Fit ratio engineer.
        
        Args:
            X: Feature DataFrame
            y: Target series (unused)
            
        Returns:
            Fitted engineer
        """
        self._originalFeatures = X.columns.tolist()
        numericCols = X.select_dtypes(include=[np.number]).columns.tolist()
        
        # Calculate column statistics
        self._columnStats = {
            col: {
                "sum": X[col].sum(),
                "mean": X[col].mean()
            }
            for col in numericCols
        }
        
        self._ratioPairs = []
        self._newFeatures = []
        
        if self.ratioType == "pairwise":
            # Create ratios between pairs
            maxPairs = self.config.maxNewFeatures - len(self._originalFeatures)
            for col1, col2 in combinations(numericCols, 2):
                if len(self._ratioPairs) >= maxPairs:
                    break
                self._ratioPairs.append((col1, col2))
                self._newFeatures.append(f"ratio_{col1}_to_{col2}")
                
        elif self.ratioType == "toSum":
            # Ratio to total sum
            for col in numericCols:
                self._newFeatures.append(f"{col}_ratio_to_sum")
                
        elif self.ratioType == "toMean":
            # Ratio to mean
            for col in numericCols:
                self._newFeatures.append(f"{col}_ratio_to_mean")
                
        self._isFitted = True
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform with ratio features.
        
        Args:
            X: Feature DataFrame
            
        Returns:
            DataFrame with ratio features
        """
        if not self._isFitted:
            raise ValueError("Engineer not fitted. Call fit() first.")
            
        X = self._sanitizeData(X)
        result = X.copy()
        
        numericCols = X.select_dtypes(include=[np.number]).columns.tolist()
        
        if self.ratioType == "pairwise":
            for (col1, col2), name in zip(self._ratioPairs, self._newFeatures):
                denom = X[col2].replace(0, self.denominatorThreshold)
                denom = denom.where(denom.abs() >= self.denominatorThreshold, self.denominatorThreshold)
                result[name] = X[col1] / denom
                
        elif self.ratioType == "toSum":
            totalSum = X[numericCols].sum(axis=1).replace(0, self.denominatorThreshold)
            for col, name in zip(numericCols, self._newFeatures):
                result[name] = X[col] / totalSum
                
        elif self.ratioType == "toMean":
            rowMean = X[numericCols].mean(axis=1).replace(0, self.denominatorThreshold)
            for col, name in zip(numericCols, self._newFeatures):
                result[name] = X[col] / rowMean
                
        return self._limitFeatures(result)
    
    def getName(self) -> str:
        return f"RatioEngineer({self.ratioType})"


class CrossFeatureEngineer(BaseEngineer):
    """
    Cross-feature interaction engineer.
    
    Creates complex cross-feature combinations.
    """
    
    def __init__(
        self,
        config: Optional[EngineeringConfig] = None,
        crossType: str = "product_sum",
        groupSize: int = 3
    ):
        """
        Initialize cross-feature engineer.
        
        Args:
            config: Engineering configuration
            crossType: "product_sum", "weighted", "normalized"
            groupSize: Size of feature groups
        """
        super().__init__(config)
        self.crossType = crossType
        self.groupSize = groupSize
        self._crossGroups: List[Tuple[str, ...]] = []
        
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "CrossFeatureEngineer":
        """
        Fit cross-feature engineer.
        
        Args:
            X: Feature DataFrame
            y: Target series (unused)
            
        Returns:
            Fitted engineer
        """
        self._originalFeatures = X.columns.tolist()
        numericCols = X.select_dtypes(include=[np.number]).columns.tolist()
        
        self._crossGroups = []
        self._newFeatures = []
        
        maxGroups = (self.config.maxNewFeatures - len(self._originalFeatures)) // 2
        
        for combo in combinations(numericCols, self.groupSize):
            if len(self._crossGroups) >= maxGroups:
                break
            self._crossGroups.append(combo)
            
            groupName = "_".join(c[:3] for c in combo)
            self._newFeatures.extend([
                f"cross_{groupName}_product",
                f"cross_{groupName}_sum"
            ])
            
        self._isFitted = True
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform with cross-features.
        
        Args:
            X: Feature DataFrame
            
        Returns:
            DataFrame with cross-features
        """
        if not self._isFitted:
            raise ValueError("Engineer not fitted. Call fit() first.")
            
        X = self._sanitizeData(X)
        result = X.copy()
        
        featureIdx = 0
        for group in self._crossGroups:
            productName = self._newFeatures[featureIdx]
            sumName = self._newFeatures[featureIdx + 1]
            
            # Calculate product
            product = np.ones(len(X))
            for col in group:
                product *= X[col].values
            result[productName] = product
            
            # Calculate sum
            result[sumName] = X[list(group)].sum(axis=1)
            
            featureIdx += 2
            
        return self._limitFeatures(result)
    
    def getName(self) -> str:
        return f"CrossFeatureEngineer({self.crossType}, groups={self.groupSize})"


class InteractionSelector(BaseEngineer):
    """
    Selective interaction engineer based on importance.
    
    Creates interactions only for important feature pairs.
    """
    
    def __init__(
        self,
        config: Optional[EngineeringConfig] = None,
        selectionMethod: str = "correlation",
        topK: int = 20
    ):
        """
        Initialize interaction selector.
        
        Args:
            config: Engineering configuration
            selectionMethod: "correlation", "mutual_info", "tree"
            topK: Number of top interactions to create
        """
        super().__init__(config)
        self.selectionMethod = selectionMethod
        self.topK = topK
        self._importantPairs: List[Tuple[str, str]] = []
        
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "InteractionSelector":
        """
        Fit interaction selector.
        
        Args:
            X: Feature DataFrame
            y: Target series (used for selection)
            
        Returns:
            Fitted engineer
        """
        self._originalFeatures = X.columns.tolist()
        numericCols = X.select_dtypes(include=[np.number]).columns.tolist()
        
        # Score each potential pair
        pairScores: List[Tuple[str, str, float]] = []
        
        if y is None:
            # Without target, use feature correlation
            for col1, col2 in combinations(numericCols, 2):
                try:
                    corr = abs(X[col1].corr(X[col2]))
                    # Higher correlation = more interesting interaction
                    pairScores.append((col1, col2, corr))
                except Exception:
                    pass
        else:
            # With target, use interaction importance
            for col1, col2 in combinations(numericCols, 2):
                try:
                    interaction = X[col1] * X[col2]
                    corr = abs(interaction.corr(y))
                    pairScores.append((col1, col2, corr))
                except Exception:
                    pass
                    
        # Sort by score and take top K
        pairScores.sort(key=lambda x: x[2], reverse=True)
        self._importantPairs = [(col1, col2) for col1, col2, _ in pairScores[:self.topK]]
        
        self._newFeatures = [f"{col1}_x_{col2}" for col1, col2 in self._importantPairs]
        
        self._isFitted = True
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform with selected interactions.
        
        Args:
            X: Feature DataFrame
            
        Returns:
            DataFrame with selected interactions
        """
        if not self._isFitted:
            raise ValueError("Engineer not fitted. Call fit() first.")
            
        X = self._sanitizeData(X)
        result = X.copy()
        
        for (col1, col2), name in zip(self._importantPairs, self._newFeatures):
            result[name] = X[col1] * X[col2]
            
        return result
    
    def getName(self) -> str:
        return f"InteractionSelector({self.selectionMethod}, k={self.topK})"
