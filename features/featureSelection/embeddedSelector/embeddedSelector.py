"""
Embedded Feature Selection Module
==================================
Feature selection with embedded model importance.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import pandas as pd
import numpy as np

from ..baseSelector import BaseSelector, SelectionConfig, SelectionResult


class LassoSelector(BaseSelector):
    """
    Lasso (L1 regularization) based feature selection.
    
    Features with zero coefficients are eliminated.
    """
    
    def __init__(
        self,
        config: Optional[SelectionConfig] = None,
        alpha: float = 1.0,
        maxIter: int = 1000
    ):
        """
        Initialize Lasso selector.
        
        Args:
            config: Selection configuration
            alpha: Regularization strength
            maxIter: Maximum iterations
        """
        super().__init__(config)
        self.alpha = alpha
        self.maxIter = maxIter
        self._coefficients: Optional[np.ndarray] = None
        
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "LassoSelector":
        """
        Fit Lasso selector.
        
        Args:
            X: Feature DataFrame
            y: Target series
            
        Returns:
            Fitted selector
        """
        from sklearn.linear_model import Lasso, LassoCV
        from sklearn.preprocessing import StandardScaler
        
        columns = X.columns.tolist()
        
        # Standardize features for Lasso
        scaler = StandardScaler()
        XScaled = scaler.fit_transform(X.fillna(0))
        
        # Determine if classification or regression
        isClassification = len(np.unique(y)) <= 10
        
        if isClassification:
            # Use logistic regression with L1 penalty for classification
            from sklearn.linear_model import LogisticRegression
            
            model = LogisticRegression(
                penalty="l1",
                solver="saga",
                C=1.0 / self.alpha,
                max_iter=self.maxIter,
                random_state=self.config.randomState
            )
            model.fit(XScaled, y)
            
            # Get coefficients
            if model.coef_.ndim > 1:
                self._coefficients = np.abs(model.coef_).mean(axis=0)
            else:
                self._coefficients = np.abs(model.coef_)
        else:
            # Use LassoCV for regression
            model = LassoCV(
                alphas=[self.alpha / 10, self.alpha, self.alpha * 10],
                cv=5,
                max_iter=self.maxIter,
                random_state=self.config.randomState
            )
            model.fit(XScaled, y)
            self._coefficients = np.abs(model.coef_)
            
        # Select features with non-zero coefficients
        nFeatures = len(columns)
        nToSelect = self._determineNFeatures(nFeatures)
        
        # Sort by absolute coefficient
        sortedIndices = np.argsort(self._coefficients)[::-1]
        
        self._selectedFeatures = [columns[i] for i in sortedIndices[:nToSelect] if self._coefficients[i] > 0]
        
        # If not enough, take top by coefficient magnitude
        if len(self._selectedFeatures) < nToSelect:
            self._selectedFeatures = [columns[i] for i in sortedIndices[:nToSelect]]
            
        self._featureRankings = {
            columns[i]: float(self._coefficients[i])
            for i in range(nFeatures)
        }
        
        self._isFitted = True
        return self
    
    def select(self, X: pd.DataFrame) -> pd.DataFrame:
        """Select Lasso-selected features."""
        if not self._isFitted:
            raise ValueError("Selector not fitted. Call fit() first.")
            
        return X[self._selectedFeatures]
    
    def getCoefficients(self) -> Optional[np.ndarray]:
        """Get Lasso coefficients."""
        return self._coefficients
    
    def getName(self) -> str:
        return "LassoSelector"


class ElasticNetSelector(BaseSelector):
    """
    ElasticNet (L1 + L2 regularization) based feature selection.
    
    Combines Lasso and Ridge penalties.
    """
    
    def __init__(
        self,
        config: Optional[SelectionConfig] = None,
        alpha: float = 1.0,
        l1Ratio: float = 0.5,
        maxIter: int = 1000
    ):
        """
        Initialize ElasticNet selector.
        
        Args:
            config: Selection configuration
            alpha: Regularization strength
            l1Ratio: L1/L2 ratio (0=Ridge, 1=Lasso)
            maxIter: Maximum iterations
        """
        super().__init__(config)
        self.alpha = alpha
        self.l1Ratio = l1Ratio
        self.maxIter = maxIter
        self._coefficients: Optional[np.ndarray] = None
        
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "ElasticNetSelector":
        """
        Fit ElasticNet selector.
        
        Args:
            X: Feature DataFrame
            y: Target series
            
        Returns:
            Fitted selector
        """
        from sklearn.linear_model import ElasticNet, ElasticNetCV
        from sklearn.preprocessing import StandardScaler
        
        columns = X.columns.tolist()
        
        # Standardize features
        scaler = StandardScaler()
        XScaled = scaler.fit_transform(X.fillna(0))
        
        # Check if classification
        isClassification = len(np.unique(y)) <= 10
        
        if isClassification:
            from sklearn.linear_model import LogisticRegression
            
            model = LogisticRegression(
                penalty="elasticnet",
                solver="saga",
                l1_ratio=self.l1Ratio,
                C=1.0 / self.alpha,
                max_iter=self.maxIter,
                random_state=self.config.randomState
            )
            model.fit(XScaled, y)
            
            if model.coef_.ndim > 1:
                self._coefficients = np.abs(model.coef_).mean(axis=0)
            else:
                self._coefficients = np.abs(model.coef_)
        else:
            model = ElasticNetCV(
                l1_ratio=self.l1Ratio,
                cv=5,
                max_iter=self.maxIter,
                random_state=self.config.randomState
            )
            model.fit(XScaled, y)
            self._coefficients = np.abs(model.coef_)
            
        # Select top features
        nFeatures = len(columns)
        nToSelect = self._determineNFeatures(nFeatures)
        
        sortedIndices = np.argsort(self._coefficients)[::-1]
        self._selectedFeatures = [columns[i] for i in sortedIndices[:nToSelect]]
        
        self._featureRankings = {
            columns[i]: float(self._coefficients[i])
            for i in range(nFeatures)
        }
        
        self._isFitted = True
        return self
    
    def select(self, X: pd.DataFrame) -> pd.DataFrame:
        """Select ElasticNet-selected features."""
        if not self._isFitted:
            raise ValueError("Selector not fitted. Call fit() first.")
            
        return X[self._selectedFeatures]
    
    def getName(self) -> str:
        return "ElasticNetSelector"


class TreeBasedSelector(BaseSelector):
    """
    Tree-based feature importance selection.
    
    Uses Random Forest or Gradient Boosting importance.
    """
    
    def __init__(
        self,
        config: Optional[SelectionConfig] = None,
        estimatorType: str = "rf",
        nEstimators: int = 100,
        importanceType: str = "impurity"
    ):
        """
        Initialize tree-based selector.
        
        Args:
            config: Selection configuration
            estimatorType: "rf", "gb", "xgb", "lgb"
            nEstimators: Number of trees
            importanceType: "impurity", "permutation"
        """
        super().__init__(config)
        self.estimatorType = estimatorType
        self.nEstimators = nEstimators
        self.importanceType = importanceType
        self._importances: Optional[np.ndarray] = None
        
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "TreeBasedSelector":
        """
        Fit tree-based selector.
        
        Args:
            X: Feature DataFrame
            y: Target series
            
        Returns:
            Fitted selector
        """
        columns = X.columns.tolist()
        XFilled = X.fillna(0)
        
        # Create estimator
        estimator = self._createEstimator()
        estimator.fit(XFilled, y)
        
        # Get importances
        if self.importanceType == "permutation":
            from sklearn.inspection import permutation_importance
            
            result = permutation_importance(
                estimator, XFilled, y, n_repeats=10,
                random_state=self.config.randomState
            )
            self._importances = result.importances_mean
        else:
            self._importances = estimator.feature_importances_
            
        # Select top features
        nFeatures = len(columns)
        nToSelect = self._determineNFeatures(nFeatures)
        
        sortedIndices = np.argsort(self._importances)[::-1]
        self._selectedFeatures = [columns[i] for i in sortedIndices[:nToSelect]]
        
        self._featureRankings = {
            columns[i]: float(self._importances[i])
            for i in range(nFeatures)
        }
        
        self._isFitted = True
        return self
    
    def _createEstimator(self) -> Any:
        """Create tree estimator based on type."""
        if self.estimatorType == "rf":
            from sklearn.ensemble import RandomForestClassifier
            return RandomForestClassifier(
                n_estimators=self.nEstimators,
                random_state=self.config.randomState
            )
        elif self.estimatorType == "gb":
            from sklearn.ensemble import GradientBoostingClassifier
            return GradientBoostingClassifier(
                n_estimators=self.nEstimators,
                random_state=self.config.randomState
            )
        elif self.estimatorType == "xgb":
            try:
                import xgboost as xgb
                return xgb.XGBClassifier(
                    n_estimators=self.nEstimators,
                    random_state=self.config.randomState,
                    use_label_encoder=False,
                    eval_metric="logloss"
                )
            except ImportError:
                from sklearn.ensemble import RandomForestClassifier
                return RandomForestClassifier(
                    n_estimators=self.nEstimators,
                    random_state=self.config.randomState
                )
        elif self.estimatorType == "lgb":
            try:
                import lightgbm as lgb
                return lgb.LGBMClassifier(
                    n_estimators=self.nEstimators,
                    random_state=self.config.randomState,
                    verbose=-1
                )
            except ImportError:
                from sklearn.ensemble import RandomForestClassifier
                return RandomForestClassifier(
                    n_estimators=self.nEstimators,
                    random_state=self.config.randomState
                )
        else:
            raise ValueError(f"Unknown estimator type: {self.estimatorType}")
    
    def select(self, X: pd.DataFrame) -> pd.DataFrame:
        """Select tree-selected features."""
        if not self._isFitted:
            raise ValueError("Selector not fitted. Call fit() first.")
            
        return X[self._selectedFeatures]
    
    def getImportances(self) -> Optional[np.ndarray]:
        """Get feature importances."""
        return self._importances
    
    def getName(self) -> str:
        return f"TreeBasedSelector({self.estimatorType})"


class GradientBoostingSelector(BaseSelector):
    """
    Gradient Boosting feature importance selector.
    
    Uses gradient boosting for feature ranking.
    """
    
    def __init__(
        self,
        config: Optional[SelectionConfig] = None,
        nEstimators: int = 100,
        learningRate: float = 0.1,
        maxDepth: int = 3
    ):
        """
        Initialize Gradient Boosting selector.
        
        Args:
            config: Selection configuration
            nEstimators: Number of boosting stages
            learningRate: Learning rate
            maxDepth: Maximum tree depth
        """
        super().__init__(config)
        self.nEstimators = nEstimators
        self.learningRate = learningRate
        self.maxDepth = maxDepth
        self._importances: Optional[np.ndarray] = None
        
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "GradientBoostingSelector":
        """
        Fit Gradient Boosting selector.
        
        Args:
            X: Feature DataFrame
            y: Target series
            
        Returns:
            Fitted selector
        """
        from sklearn.ensemble import GradientBoostingClassifier
        
        columns = X.columns.tolist()
        XFilled = X.fillna(0)
        
        model = GradientBoostingClassifier(
            n_estimators=self.nEstimators,
            learning_rate=self.learningRate,
            max_depth=self.maxDepth,
            random_state=self.config.randomState
        )
        model.fit(XFilled, y)
        
        self._importances = model.feature_importances_
        
        # Select top features
        nFeatures = len(columns)
        nToSelect = self._determineNFeatures(nFeatures)
        
        sortedIndices = np.argsort(self._importances)[::-1]
        self._selectedFeatures = [columns[i] for i in sortedIndices[:nToSelect]]
        
        self._featureRankings = {
            columns[i]: float(self._importances[i])
            for i in range(nFeatures)
        }
        
        self._isFitted = True
        return self
    
    def select(self, X: pd.DataFrame) -> pd.DataFrame:
        """Select GB-selected features."""
        if not self._isFitted:
            raise ValueError("Selector not fitted. Call fit() first.")
            
        return X[self._selectedFeatures]
    
    def getName(self) -> str:
        return "GradientBoostingSelector"


class PermutationImportanceSelector(BaseSelector):
    """
    Permutation importance based feature selection.
    
    Measures importance by feature permutation.
    """
    
    def __init__(
        self,
        config: Optional[SelectionConfig] = None,
        estimator: Any = None,
        nRepeats: int = 10,
        scoring: str = "accuracy"
    ):
        """
        Initialize Permutation Importance selector.
        
        Args:
            config: Selection configuration
            estimator: Any fitted estimator
            nRepeats: Number of permutation repeats
            scoring: Scoring function name
        """
        super().__init__(config)
        self.estimator = estimator
        self.nRepeats = nRepeats
        self.scoring = scoring
        self._importances: Optional[np.ndarray] = None
        self._importanceStd: Optional[np.ndarray] = None
        
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "PermutationImportanceSelector":
        """
        Fit Permutation Importance selector.
        
        Args:
            X: Feature DataFrame
            y: Target series
            
        Returns:
            Fitted selector
        """
        from sklearn.inspection import permutation_importance
        
        if self.estimator is None:
            from sklearn.ensemble import RandomForestClassifier
            self.estimator = RandomForestClassifier(
                n_estimators=100, random_state=self.config.randomState
            )
            
        columns = X.columns.tolist()
        XFilled = X.fillna(0)
        
        # Fit estimator if not fitted
        if not hasattr(self.estimator, "classes_"):
            self.estimator.fit(XFilled, y)
            
        # Calculate permutation importance
        result = permutation_importance(
            self.estimator, XFilled, y,
            n_repeats=self.nRepeats,
            random_state=self.config.randomState,
            scoring=self.scoring
        )
        
        self._importances = result.importances_mean
        self._importanceStd = result.importances_std
        
        # Select top features
        nFeatures = len(columns)
        nToSelect = self._determineNFeatures(nFeatures)
        
        sortedIndices = np.argsort(self._importances)[::-1]
        self._selectedFeatures = [columns[i] for i in sortedIndices[:nToSelect]]
        
        self._featureRankings = {
            columns[i]: float(self._importances[i])
            for i in range(nFeatures)
        }
        
        self._isFitted = True
        return self
    
    def select(self, X: pd.DataFrame) -> pd.DataFrame:
        """Select permutation-selected features."""
        if not self._isFitted:
            raise ValueError("Selector not fitted. Call fit() first.")
            
        return X[self._selectedFeatures]
    
    def getImportanceWithStd(self) -> Dict[str, Tuple[float, float]]:
        """Get importances with standard deviations."""
        if self._importances is None:
            return {}
        return {
            f: (float(self._importances[i]), float(self._importanceStd[i]))
            for i, f in enumerate(self._selectedFeatures)
        }
    
    def getName(self) -> str:
        return "PermutationImportanceSelector"


class EmbeddedSelector:
    """
    Combined embedded selector supporting multiple methods.
    """
    
    METHODS = {
        "lasso": LassoSelector,
        "elasticnet": ElasticNetSelector,
        "tree": TreeBasedSelector,
        "gb": GradientBoostingSelector,
        "permutation": PermutationImportanceSelector
    }
    
    def __init__(
        self,
        method: str = "tree",
        config: Optional[SelectionConfig] = None,
        **kwargs
    ):
        """
        Initialize embedded selector.
        
        Args:
            method: Selection method
            config: Selection configuration
            **kwargs: Method-specific parameters
        """
        if method not in self.METHODS:
            raise ValueError(f"Unknown method: {method}")
            
        self.method = method
        self._selector = self.METHODS[method](config, **kwargs)
        
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "EmbeddedSelector":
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
        """Get available embedded methods."""
        return list(cls.METHODS.keys())
