"""
Hyperband Hyperparameter Optimization
=====================================
Bandit-based approach for efficient hyperparameter tuning.

Key idea: Allocate more resources (epochs/iterations) to promising configurations
and quickly discard poor ones.

Advantages:
- Very efficient for deep learning (saves training time)
- Adaptive resource allocation
- Handles unknown optimal resource needs
- Better than random search with same budget

Use case: Deep learning models where training is expensive and you want to
evaluate many configurations quickly.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple, Callable
import logging
from dataclasses import dataclass
import math
import random

logger = logging.getLogger(__name__)


@dataclass
class HyperbandConfig:
    """Configuration for Hyperband"""
    max_epochs: int = 81  # Maximum epochs/iterations for a single config
    eta: int = 3  # Downsampling rate (how aggressively to prune)
    random_state: int = 42


class HyperbandTuner:
    """
    Hyperband Hyperparameter Tuner
    
    Implements Hyperband algorithm for efficient hyperparameter search.
    Uses successive halving with adaptive resource allocation.
    
    Algorithm:
    1. Generate random configurations
    2. Train each for small number of epochs
    3. Keep top-performing fraction (1/eta)
    4. Train survivors for more epochs
    5. Repeat until one configuration remains
    
    Example:
        >>> param_space = {
        >>>     'learning_rate': {'type': 'float', 'low': 0.0001, 'high': 0.1, 'log': True},
        >>>     'hidden_size': {'type': 'int', 'low': 64, 'high': 512},
        >>>     'dropout': {'type': 'float', 'low': 0.1, 'high': 0.5}
        >>> }
        >>> tuner = HyperbandTuner(param_space, HyperbandConfig(max_epochs=81))
        >>> best_params, best_score = tuner.optimize(model_fn, X_train, y_train, X_val, y_val)
    """
    
    def __init__(
        self,
        param_space: Dict[str, Dict[str, Any]],
        config: Optional[HyperbandConfig] = None
    ):
        """
        Initialize Hyperband Tuner
        
        Args:
            param_space: Parameter search space
                Format: {
                    'param_name': {
                        'type': 'int'|'float'|'categorical',
                        'low': min_value,
                        'high': max_value,
                        'log': bool (for log-scale sampling, optional),
                        'choices': [...] (for categorical)
                    }
                }
            config: Hyperband configuration
        """
        self.param_space = param_space
        self.config = config or HyperbandConfig()
        
        # Calculate Hyperband parameters
        self.max_epochs = self.config.max_epochs
        self.eta = self.config.eta
        
        # Number of unique brackets
        self.s_max = int(math.log(self.max_epochs, self.eta))
        self.B = (self.s_max + 1) * self.max_epochs
        
        # Results tracking
        self.all_results = []
        self.best_config = None
        self.best_score = -np.inf
        
        # Set random seed
        np.random.seed(self.config.random_state)
        random.seed(self.config.random_state)
        
        logger.info(f"Initialized Hyperband: max_epochs={self.max_epochs}, eta={self.eta}")
        logger.info(f"Number of brackets: {self.s_max + 1}, Total budget: {self.B}")
    
    def _sample_config(self) -> Dict[str, Any]:
        """Sample random configuration from parameter space"""
        config = {}
        for param_name, param_config in self.param_space.items():
            if param_config['type'] == 'int':
                config[param_name] = np.random.randint(
                    param_config['low'],
                    param_config['high'] + 1
                )
            elif param_config['type'] == 'float':
                if param_config.get('log', False):
                    # Log-scale sampling
                    log_low = np.log10(param_config['low'])
                    log_high = np.log10(param_config['high'])
                    config[param_name] = 10 ** np.random.uniform(log_low, log_high)
                else:
                    config[param_name] = np.random.uniform(
                        param_config['low'],
                        param_config['high']
                    )
            elif param_config['type'] == 'categorical':
                config[param_name] = random.choice(param_config['choices'])
        return config
    
    def _train_and_evaluate(
        self,
        config: Dict[str, Any],
        model_fn: Callable,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int,
        scoring: str = 'accuracy'
    ) -> float:
        """
        Train model with given config for specified epochs
        
        Args:
            config: Hyperparameter configuration
            model_fn: Function that creates and returns model given config
            X_train, y_train: Training data
            X_val, y_val: Validation data
            epochs: Number of epochs to train
            scoring: Scoring metric
            
        Returns:
            Validation score
        """
        try:
            # Create model
            model = model_fn(config)
            
            # Train for specified epochs
            # For deep learning models, pass epochs parameter
            if hasattr(model, 'fit'):
                if hasattr(model, 'partial_fit'):
                    # Iterative training
                    for epoch in range(epochs):
                        model.partial_fit(X_train, y_train, classes=np.unique(y_train))
                else:
                    # Batch training
                    if 'epochs' in model.get_params():
                        model.set_params(epochs=epochs)
                    model.fit(X_train, y_train)
            
            # Evaluate
            if scoring == 'accuracy':
                score = model.score(X_val, y_val)
            else:
                from sklearn.metrics import get_scorer
                scorer = get_scorer(scoring)
                score = scorer(model, X_val, y_val)
            
            return score
        except Exception as e:
            logger.warning(f"Training failed for config {config}: {e}")
            return -np.inf
    
    def _successive_halving(
        self,
        model_fn: Callable,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        s: int,
        scoring: str = 'accuracy'
    ) -> Tuple[Dict[str, Any], float]:
        """
        Run one bracket of successive halving
        
        Args:
            model_fn: Model creation function
            X_train, y_train: Training data
            X_val, y_val: Validation data
            s: Bracket index
            scoring: Scoring metric
            
        Returns:
            Tuple of (best_config, best_score) from this bracket
        """
        # Calculate number of configurations and initial resources
        n = int(math.ceil((self.B / self.max_epochs) * (self.eta ** s) / (s + 1)))
        r = self.max_epochs * (self.eta ** (-s))
        
        logger.info(f"\n{'='*60}")
        logger.info(f"Bracket s={s}: n={n} configs, initial epochs={r}")
        logger.info(f"{'='*60}")
        
        # Sample initial configurations
        configs = [self._sample_config() for _ in range(n)]
        
        # Successive halving
        for i in range(s + 1):
            # Number of epochs for this round
            n_epochs = int(r * (self.eta ** i))
            
            logger.info(f"\nRound {i+1}/{s+1}: Training {len(configs)} configs for {n_epochs} epochs")
            
            # Train and evaluate all configs
            scores = []
            for config in configs:
                score = self._train_and_evaluate(
                    config, model_fn, X_train, y_train, X_val, y_val, n_epochs, scoring
                )
                scores.append(score)
                
                # Track results
                self.all_results.append({
                    'bracket': s,
                    'round': i,
                    'epochs': n_epochs,
                    'config': config,
                    'score': score
                })
                
                # Update global best
                if score > self.best_score:
                    self.best_score = score
                    self.best_config = config.copy()
            
            # Log round results
            mean_score = np.mean([s for s in scores if s > -np.inf])
            best_round_score = np.max(scores) if scores else -np.inf
            logger.info(f"Round {i+1} complete: Mean={mean_score:.4f}, Best={best_round_score:.4f}")
            
            # Keep top performers for next round
            if i < s:
                n_keep = int(n * (self.eta ** (-(i + 1))))
                top_indices = np.argsort(scores)[-n_keep:]
                configs = [configs[idx] for idx in top_indices]
                logger.info(f"Keeping top {n_keep} configs: scores={[scores[idx] for idx in top_indices]}")
        
        # Return best from this bracket
        final_scores = [r['score'] for r in self.all_results if r['bracket'] == s]
        best_idx = np.argmax(final_scores)
        best_result = [r for r in self.all_results if r['bracket'] == s][best_idx]
        
        return best_result['config'], best_result['score']
    
    def optimize(
        self,
        model_fn: Callable,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        scoring: str = 'accuracy'
    ) -> Tuple[Dict[str, Any], float]:
        """
        Run complete Hyperband optimization
        
        Args:
            model_fn: Function that creates model given hyperparameters
                Signature: model_fn(config: Dict) -> model
            X_train, y_train: Training data
            X_val, y_val: Validation data
            scoring: Scoring metric
            
        Returns:
            Tuple of (best_config, best_score)
        """
        logger.info(f"\n{'='*70}")
        logger.info(f"Starting Hyperband Optimization")
        logger.info(f"{'='*70}")
        
        # Run successive halving for each bracket
        for s in reversed(range(self.s_max + 1)):
            self._successive_halving(
                model_fn, X_train, y_train, X_val, y_val, s, scoring
            )
        
        logger.info(f"\n{'='*70}")
        logger.info(f"Hyperband Optimization Complete")
        logger.info(f"{'='*70}")
        logger.info(f"Best Score: {self.best_score:.4f}")
        logger.info(f"Best Config: {self.best_config}")
        logger.info(f"Total configurations evaluated: {len(self.all_results)}")
        
        return self.best_config, self.best_score
    
    def get_results_df(self) -> pd.DataFrame:
        """Get all results as DataFrame"""
        return pd.DataFrame(self.all_results)
