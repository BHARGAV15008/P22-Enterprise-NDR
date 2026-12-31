"""
Hyperparameter Tuning Methods Registry
=======================================
All available hyperparameter optimization methods.

Available Methods:
- GridSearch: Exhaustive search over parameter grid
- RandomSearch: Random sampling from parameter distributions
- BayesianOptimization (Optuna): Intelligent Bayesian search
- HyperoptSearch: Tree-structured Parzen Estimator (TPE)
- GeneticAlgorithm: Evolutionary optimization
- Hyperband: Adaptive resource allocation

User Selection:
    from encryptedTrafficIDS.models.tuning import TuningRegistry
    
    tuner = TuningRegistry.get_tuner('bayesian', param_space, trials=50)
    best_params = tuner.optimize(model, X, y)
"""

# Import all tuning classes
try:
    from .gridSearch.gridSearchTuner import GridSearchTuner
except ImportError:
    GridSearchTuner = None

try:
    from .randomSearch.randomSearchTuner import RandomSearchTuner
except ImportError:
    RandomSearchTuner = None

try:
    from .optuna.optunaTuner import OptunaTuner
except ImportError:
    OptunaTuner = None

try:
    from .hyperopt.hyperoptTuner import HyperoptTuner
except ImportError:
    HyperoptTuner = None

from .geneticAlgorithm.geneticTuner import GeneticTuner
from .hyperband.hyperbandTuner import HyperbandTuner


class TuningRegistry:
    """
    Registry for all hyperparameter tuning methods
    Provides factory method for user selection
    """
    
    _registry = {
        'grid': GridSearchTuner,
        'grid_search': GridSearchTuner,
        'random': RandomSearchTuner,
        'random_search': RandomSearchTuner,
        'bayesian': OptunaTuner,
        'optuna': OptunaTuner,
        'hyperopt': HyperoptTuner,
        'tpe': HyperoptTuner,
        'genetic': GeneticTuner,
        'genetic_algorithm': GeneticTuner,
        'ga': GeneticTuner,
        'hyperband': HyperbandTuner,
        'hb': HyperbandTuner
    }
    
    @classmethod
    def get_tuner(cls, method: str, param_space: dict, **kwargs):
        """
        Get hyperparameter tuner by name
        
        Args:
            method: Tuning method name (case-insensitive)
                Options: grid, random, bayesian/optuna, hyperopt/tpe, 
                         genetic/ga, hyperband/hb
            param_space: Parameter search space definition
            **kwargs: Method-specific parameters
                Grid: cv=5
                Random: n_iter=100, cv=5
                Bayesian: n_trials=50, pruner='median'
                Hyperopt: max_evals=100
                Genetic: population_size=50, generations=30
                Hyperband: max_epochs=81, eta=3
                
        Returns:
            Instantiated tuner object
            
        Examples:
            # Grid Search
            param_grid = {'n_estimators': [100, 200], 'max_depth': [10, 20]}
            tuner = TuningRegistry.get_tuner('grid', param_grid, cv=5)
            
            # Bayesian Optimization
            param_space = {
                'learning_rate': {'type': 'float', 'low': 0.001, 'high': 0.1, 'log': True},
                'hidden_size': {'type': 'int', 'low': 64, 'high': 512}
            }
            tuner = TuningRegistry.get_tuner('bayesian', param_space, n_trials=50)
            
            # Genetic Algorithm
            tuner = TuningRegistry.get_tuner('genetic', param_space, 
                                            population_size=50, generations=30)
        """
        method_lower = method.lower().replace('-', '_')
        
        if method_lower not in cls._registry:
            available = list(set(cls._registry.keys()))
            raise ValueError(
                f"Unknown tuning method: {method}. "
                f"Available methods: {', '.join(available)}"
            )
        
        tuner_class = cls._registry[method_lower]
        if tuner_class is None:
            raise ImportError(f"Tuning method {method} not properly installed")
        
        return tuner_class(param_space, **kwargs)
    
    @classmethod
    def list_methods(cls):
        """List all available tuning methods with descriptions"""
        unique_methods = []
        seen_classes = set()
        
        descriptions = {
            'GridSearchTuner': 'Exhaustive search over all parameter combinations',
            'RandomSearchTuner': 'Random sampling from parameter distributions',
            'OptunaTuner': 'Bayesian optimization with pruning (most efficient)',
            'HyperoptTuner': 'Tree-structured Parzen Estimator (TPE)',
            'GeneticTuner': 'Evolutionary algorithm for complex search spaces',
            'HyperbandTuner': 'Adaptive resource allocation (best for deep learning)'
        }
        
        for name, tuner_class in cls._registry.items():
            if tuner_class not in seen_classes and tuner_class is not None:
                class_name = tuner_class.__name__
                unique_methods.append({
                    'name': name,
                    'class': class_name,
                    'description': descriptions.get(class_name, ''),
                    'aliases': [k for k, v in cls._registry.items() if v == tuner_class]
                })
                seen_classes.add(tuner_class)
        
        return unique_methods


__all__ = [
    'GridSearchTuner',
    'RandomSearchTuner',
    'OptunaTuner',
    'HyperoptTuner',
    'GeneticTuner',
    'HyperbandTuner',
    'TuningRegistry'
]
