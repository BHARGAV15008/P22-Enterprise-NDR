"""
Group K-Fold Cross-Validation Implementation
============================================
Splits data ensuring same groups stay together in folds.
Useful for IDS where you want to ensure traffic from same session/connection
stays in the same fold to avoid data leakage.

Use case: When your data has natural groupings (e.g., traffic sessions, 
network connections) that should not be split across train/test sets.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold as SKGroupKFold
from typing import Optional, Tuple, Generator, Any
import logging

logger = logging.getLogger(__name__)


class GroupKFoldCV:
    """
    Group K-Fold Cross-Validation
    
    Ensures that samples from the same group appear in the same fold.
    This prevents data leakage when samples within a group are correlated.
    
    Example:
        >>> cv = GroupKFoldCV(n_splits=5)
        >>> for train_idx, test_idx in cv.split(X, y, groups):
        >>>     X_train, X_test = X[train_idx], X[test_idx]
        >>>     y_train, y_test = y[train_idx], y[test_idx]
    """
    
    def __init__(self, n_splits: int = 5):
        """
        Initialize Group K-Fold CV
        
        Args:
            n_splits: Number of folds (must be >= 2)
        """
        if n_splits < 2:
            raise ValueError(f"n_splits must be >= 2, got {n_splits}")
        
        self.n_splits = n_splits
        self.cv = SKGroupKFold(n_splits=n_splits)
        logger.info(f"Initialized GroupKFoldCV with {n_splits} splits")
    
    def split(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
        groups: Optional[np.ndarray] = None
    ) -> Generator[Tuple[np.ndarray, np.ndarray], None, None]:
        """
        Generate train/test indices for cross-validation
        
        Args:
            X: Training data
            y: Target variable (optional for compatibility)
            groups: Group labels for samples (REQUIRED)
            
        Returns:
            Generator yielding (train_indices, test_indices) for each fold
            
        Raises:
            ValueError: If groups is None
        """
        if groups is None:
            raise ValueError("groups parameter is required for GroupKFoldCV")
        
        logger.info(f"Starting GroupKFold cross-validation with {self.n_splits} splits")
        logger.info(f"Total samples: {len(X)}, Unique groups: {len(np.unique(groups))}")
        
        for fold_idx, (train_idx, test_idx) in enumerate(self.cv.split(X, y, groups), 1):
            logger.debug(f"Fold {fold_idx}: Train size={len(train_idx)}, Test size={len(test_idx)}")
            yield train_idx, test_idx
    
    def get_n_splits(
        self,
        X: Optional[np.ndarray] = None,
        y: Optional[np.ndarray] = None,
        groups: Optional[np.ndarray] = None
    ) -> int:
        """
        Returns the number of splitting iterations
        
        Returns:
            Number of splits
        """
        return self.n_splits
    
    def validate(
        self,
        model: Any,
        X: np.ndarray,
        y: np.ndarray,
        groups: np.ndarray,
        scoring_fn: Optional[Any] = None
    ) -> dict:
        """
        Perform complete cross-validation with scoring
        
        Args:
            model: Model with fit() and predict() methods
            X: Feature matrix
            y: Target vector
            groups: Group labels
            scoring_fn: Optional scoring function (default: accuracy)
            
        Returns:
            Dictionary with scores and statistics
        """
        from sklearn.metrics import accuracy_score
        
        if scoring_fn is None:
            scoring_fn = accuracy_score
        
        scores = []
        
        for fold_idx, (train_idx, test_idx) in enumerate(self.split(X, y, groups), 1):
            # Split data
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            
            # Train model
            model.fit(X_train, y_train)
            
            # Get predictions
            y_pred = model.predict(X_test)
            
            # Calculate score
            score = scoring_fn(y_test, y_pred)
            scores.append(score)
            
            logger.info(f"Fold {fold_idx} score: {score:.4f}")
        
        results = {
            'scores': scores,
            'mean_score': np.mean(scores),
            'std_score': np.std(scores),
            'min_score': np.min(scores),
            'max_score': np.max(scores),
            'n_splits': self.n_splits
        }
        
        logger.info(f"Cross-validation complete: Mean={results['mean_score']:.4f}, Std={results['std_score']:.4f}")
        
        return results
