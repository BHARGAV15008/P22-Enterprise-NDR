"""
Nested Cross-Validation Implementation
======================================
Two-level cross-validation for unbiased model selection and evaluation.

Outer loop: Evaluates generalization performance
Inner loop: Performs hyperparameter tuning

This prevents optimistic bias from tuning on the same data used for evaluation.

Use case: When you need both hyperparameter tuning AND unbiased performance estimates.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, KFold
from typing import Optional, Dict, Any, Callable, Tuple, List
import logging

logger = logging.getLogger(__name__)


class NestedCV:
    """
    Nested Cross-Validation
    
    Implements nested cross-validation with:
    - Outer loop for performance evaluation
    - Inner loop for hyperparameter tuning
    
    This provides unbiased estimates of model performance when hyperparameter
    tuning is required.
    
    Example:
        >>> nested_cv = NestedCV(outer_cv=5, inner_cv=3)
        >>> results = nested_cv.run(model, X, y, param_grid, tuning_method='grid')
        >>> print(f"Mean score: {results['outer_scores_mean']:.4f}")
    """
    
    def __init__(
        self,
        outer_cv: int = 5,
        inner_cv: int = 3,
        stratified: bool = True,
        random_state: int = 42
    ):
        """
        Initialize Nested CV
        
        Args:
            outer_cv: Number of folds for outer loop (performance evaluation)
            inner_cv: Number of folds for inner loop (hyperparameter tuning)
            stratified: Use stratified splits (maintains class distribution)
            random_state: Random seed for reproducibility
        """
        self.outer_cv = outer_cv
        self.inner_cv = inner_cv
        self.stratified = stratified
        self.random_state = random_state
        
        # Initialize CV splitters
        if stratified:
            self.outer_splitter = StratifiedKFold(
                n_splits=outer_cv,
                shuffle=True,
                random_state=random_state
            )
            self.inner_splitter = StratifiedKFold(
                n_splits=inner_cv,
                shuffle=True,
                random_state=random_state
            )
        else:
            self.outer_splitter = KFold(
                n_splits=outer_cv,
                shuffle=True,
                random_state=random_state
            )
            self.inner_splitter = KFold(
                n_splits=inner_cv,
                shuffle=True,
                random_state=random_state
            )
        
        logger.info(
            f"Initialized NestedCV: outer_cv={outer_cv}, inner_cv={inner_cv}, "
            f"stratified={stratified}"
        )
    
    def run(
        self,
        model: Any,
        X: np.ndarray,
        y: np.ndarray,
        param_grid: Dict[str, List[Any]],
        tuning_method: str = 'grid',
        scoring: Optional[str] = 'accuracy',
        n_trials: int = 50
    ) -> Dict[str, Any]:
        """
        Run complete nested cross-validation
        
        Args:
            model: Base model (not fitted)
            X: Feature matrix
            y: Target vector
            param_grid: Parameter grid for tuning
            tuning_method: 'grid', 'random', or 'bayesian'
            scoring: Scoring metric (default: 'accuracy')
            n_trials: Number of trials for random/bayesian search
            
        Returns:
            Dictionary containing:
                - outer_scores: List of scores from outer loop
                - outer_scores_mean: Mean of outer scores
                - outer_scores_std: Std of outer scores
                - best_params_per_fold: Best parameters found in each outer fold
                - inner_scores: Scores from inner loops
        """
        from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
        from sklearn.metrics import get_scorer
        
        logger.info(f"Starting Nested CV with {self.outer_cv} outer and {self.inner_cv} inner folds")
        logger.info(f"Tuning method: {tuning_method}, Scoring: {scoring}")
        
        outer_scores = []
        best_params_per_fold = []
        inner_scores_all = []
        
        # Outer loop - for performance evaluation
        for outer_fold, (train_idx, test_idx) in enumerate(self.outer_splitter.split(X, y), 1):
            logger.info(f"\n{'='*50}")
            logger.info(f"Outer Fold {outer_fold}/{self.outer_cv}")
            logger.info(f"{'='*50}")
            
            X_train_outer, X_test_outer = X[train_idx], X[test_idx]
            y_train_outer, y_test_outer = y[train_idx], y[test_idx]
            
            # Inner loop - for hyperparameter tuning
            logger.info(f"Running inner loop hyperparameter tuning...")
            
            if tuning_method == 'grid':
                search = GridSearchCV(
                    estimator=model,
                    param_grid=param_grid,
                    cv=self.inner_splitter,
                    scoring=scoring,
                    n_jobs=-1,
                    verbose=0
                )
            elif tuning_method == 'random':
                search = RandomizedSearchCV(
                    estimator=model,
                    param_distributions=param_grid,
                    n_iter=n_trials,
                    cv=self.inner_splitter,
                    scoring=scoring,
                    n_jobs=-1,
                    random_state=self.random_state,
                    verbose=0
                )
            else:
                raise ValueError(f"Unsupported tuning method: {tuning_method}")
            
            # Fit on outer training set with inner CV
            search.fit(X_train_outer, y_train_outer)
            
            # Get best model from inner loop
            best_model = search.best_estimator_
            best_params = search.best_params_
            best_inner_score = search.best_score_
            
            logger.info(f"Best inner score: {best_inner_score:.4f}")
            logger.info(f"Best params: {best_params}")
            
            # Evaluate on outer test set
            outer_score = best_model.score(X_test_outer, y_test_outer)
            logger.info(f"Outer test score: {outer_score:.4f}")
            
            # Store results
            outer_scores.append(outer_score)
            best_params_per_fold.append(best_params)
            inner_scores_all.append(best_inner_score)
        
        # Aggregate results
        results = {
            'outer_scores': outer_scores,
            'outer_scores_mean': np.mean(outer_scores),
            'outer_scores_std': np.std(outer_scores),
            'outer_scores_min': np.min(outer_scores),
            'outer_scores_max': np.max(outer_scores),
            'best_params_per_fold': best_params_per_fold,
            'inner_scores': inner_scores_all,
            'inner_scores_mean': np.mean(inner_scores_all),
            'outer_cv': self.outer_cv,
            'inner_cv': self.inner_cv,
            'tuning_method': tuning_method
        }
        
        logger.info(f"\n{'='*50}")
        logger.info("Nested CV Results Summary")
        logger.info(f"{'='*50}")
        logger.info(f"Outer CV Mean Score: {results['outer_scores_mean']:.4f} ± {results['outer_scores_std']:.4f}")
        logger.info(f"Inner CV Mean Score: {results['inner_scores_mean']:.4f}")
        logger.info(f"Score Range: [{results['outer_scores_min']:.4f}, {results['outer_scores_max']:.4f}]")
        
        return results
    
    def get_final_model(
        self,
        model: Any,
        X: np.ndarray,
        y: np.ndarray,
        param_grid: Dict[str, List[Any]],
        tuning_method: str = 'grid',
        scoring: str = 'accuracy',
        n_trials: int = 50
    ) -> Tuple[Any, Dict[str, Any]]:
        """
        After nested CV, train final model on ALL data with optimized parameters
        
        Args:
            model: Base model
            X: Full feature matrix
            y: Full target vector
            param_grid: Parameter grid
            tuning_method: Tuning method
            scoring: Scoring metric
            n_trials: Number of trials for random/bayesian
            
        Returns:
            Tuple of (trained_model, best_params)
        """
        from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
        
        logger.info("Training final model on full dataset...")
        
        if tuning_method == 'grid':
            search = GridSearchCV(
                estimator=model,
                param_grid=param_grid,
                cv=self.inner_splitter,
                scoring=scoring,
                n_jobs=-1,
                verbose=1
            )
        elif tuning_method == 'random':
            search = RandomizedSearchCV(
                estimator=model,
                param_distributions=param_grid,
                n_iter=n_trials,
                cv=self.inner_splitter,
                scoring=scoring,
                n_jobs=-1,
                random_state=self.random_state,
                verbose=1
            )
        else:
            raise ValueError(f"Unsupported tuning method: {tuning_method}")
        
        search.fit(X, y)
        
        logger.info(f"Final model best score: {search.best_score_:.4f}")
        logger.info(f"Final model best params: {search.best_params_}")
        
        return search.best_estimator_, search.best_params_
