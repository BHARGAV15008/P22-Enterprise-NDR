"""
Genetic Algorithm for Hyperparameter Tuning
===========================================
Uses evolutionary strategies to optimize hyperparameters.

Advantages:
- Good for complex, non-linear search spaces
- Can handle discrete and continuous parameters
- Explores diverse regions of search space
- Less prone to local optima than gradient methods

Use case: When you have expensive evaluations and complex interdependencies
between hyperparameters.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple, Callable
import logging
from dataclasses import dataclass
import random

logger = logging.getLogger(__name__)


@dataclass
class GAConfig:
    """Configuration for Genetic Algorithm"""
    population_size: int = 50
    generations: int = 30
    mutation_rate: float = 0.1
    crossover_rate: float = 0.8
    elite_size: int = 5
    tournament_size: int = 3
    random_state: int = 42


class GeneticTuner:
    """
    Genetic Algorithm Hyperparameter Tuner
    
    Evolves a population of hyperparameter sets over multiple generations
    to find optimal configurations.
    
    Process:
    1. Initialize random population
    2. Evaluate fitness (model performance)
    3. Selection (tournament or rank-based)
    4. Crossover (combine parent parameters)
    5. Mutation (random changes)
    6. Repeat for N generations
    
    Example:
        >>> param_space = {
        >>>     'n_estimators': {'type': 'int', 'low': 50, 'high': 500},
        >>>     'max_depth': {'type': 'int', 'low': 3, 'high': 20},
        >>>     'learning_rate': {'type': 'float', 'low': 0.001, 'high': 0.3}
        >>> }
        >>> tuner = GeneticTuner(param_space, config)
        >>> best_params = tuner.optimize(model, X_train, y_train, X_val, y_val)
    """
    
    def __init__(
        self,
        param_space: Dict[str, Dict[str, Any]],
        config: Optional[GAConfig] = None
    ):
        """
        Initialize Genetic Algorithm Tuner
        
        Args:
            param_space: Dictionary defining parameter search space
                Format: {
                    'param_name': {
                        'type': 'int'|'float'|'categorical',
                        'low': min_value,  # for int/float
                        'high': max_value,  # for int/float
                        'choices': [...]  # for categorical
                    }
                }
            config: GA configuration
        """
        self.param_space = param_space
        self.config = config or GAConfig()
        
        # Set random seeds
        np.random.seed(self.config.random_state)
        random.seed(self.config.random_state)
        
        # Population and history
        self.population = []
        self.fitness_scores = []
        self.best_individual = None
        self.best_score = -np.inf
        self.history = {
            'generation': [],
            'best_score': [],
            'mean_score': [],
            'std_score': []
        }
        
        logger.info(f"Initialized GeneticTuner with population_size={self.config.population_size}, "
                   f"generations={self.config.generations}")
    
    def _random_individual(self) -> Dict[str, Any]:
        """Generate random individual (parameter set)"""
        individual = {}
        for param_name, param_config in self.param_space.items():
            if param_config['type'] == 'int':
                individual[param_name] = np.random.randint(
                    param_config['low'],
                    param_config['high'] + 1
                )
            elif param_config['type'] == 'float':
                individual[param_name] = np.random.uniform(
                    param_config['low'],
                    param_config['high']
                )
            elif param_config['type'] == 'categorical':
                individual[param_name] = random.choice(param_config['choices'])
        return individual
    
    def _initialize_population(self) -> List[Dict[str, Any]]:
        """Initialize random population"""
        return [self._random_individual() for _ in range(self.config.population_size)]
    
    def _evaluate_fitness(
        self,
        individual: Dict[str, Any],
        model: Any,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        scoring: str = 'accuracy'
    ) -> float:
        """
        Evaluate fitness of individual
        
        Args:
            individual: Parameter set
            model: Model to train
            X_train, y_train: Training data
            X_val, y_val: Validation data
            scoring: Scoring metric
            
        Returns:
            Fitness score (validation performance)
        """
        try:
            # Clone model and set parameters
            from sklearn.base import clone
            model_clone = clone(model)
            model_clone.set_params(**individual)
            
            # Train and evaluate
            model_clone.fit(X_train, y_train)
            
            if scoring == 'accuracy':
                score = model_clone.score(X_val, y_val)
            else:
                from sklearn.metrics import get_scorer
                scorer = get_scorer(scoring)
                score = scorer(model_clone, X_val, y_val)
            
            return score
        except Exception as e:
            logger.warning(f"Fitness evaluation failed for {individual}: {e}")
            return -np.inf
    
    def _tournament_selection(
        self,
        population: List[Dict[str, Any]],
        fitness_scores: List[float]
    ) -> Dict[str, Any]:
        """Select individual using tournament selection"""
        tournament_indices = random.sample(
            range(len(population)),
            self.config.tournament_size
        )
        tournament_fitness = [fitness_scores[i] for i in tournament_indices]
        winner_idx = tournament_indices[np.argmax(tournament_fitness)]
        return population[winner_idx]
    
    def _crossover(
        self,
        parent1: Dict[str, Any],
        parent2: Dict[str, Any]
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Perform crossover between two parents"""
        if random.random() > self.config.crossover_rate:
            return parent1.copy(), parent2.copy()
        
        child1 = {}
        child2 = {}
        
        for param_name in parent1.keys():
            # Randomly inherit from parent1 or parent2
            if random.random() < 0.5:
                child1[param_name] = parent1[param_name]
                child2[param_name] = parent2[param_name]
            else:
                child1[param_name] = parent2[param_name]
                child2[param_name] = parent1[param_name]
        
        return child1, child2
    
    def _mutate(self, individual: Dict[str, Any]) -> Dict[str, Any]:
        """Apply mutation to individual"""
        mutated = individual.copy()
        
        for param_name, param_config in self.param_space.items():
            if random.random() < self.config.mutation_rate:
                # Mutate this parameter
                if param_config['type'] == 'int':
                    mutated[param_name] = np.random.randint(
                        param_config['low'],
                        param_config['high'] + 1
                    )
                elif param_config['type'] == 'float':
                    # Add Gaussian noise
                    current_value = mutated[param_name]
                    mutation_strength = (param_config['high'] - param_config['low']) * 0.1
                    new_value = current_value + np.random.normal(0, mutation_strength)
                    new_value = np.clip(new_value, param_config['low'], param_config['high'])
                    mutated[param_name] = new_value
                elif param_config['type'] == 'categorical':
                    mutated[param_name] = random.choice(param_config['choices'])
        
        return mutated
    
    def optimize(
        self,
        model: Any,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        scoring: str = 'accuracy',
        verbose: bool = True
    ) -> Dict[str, Any]:
        """
        Run genetic algorithm optimization
        
        Args:
            model: Base model to optimize
            X_train, y_train: Training data
            X_val, y_val: Validation data
            scoring: Scoring metric
            verbose: Print progress
            
        Returns:
            Best parameter set found
        """
        logger.info(f"Starting Genetic Algorithm optimization")
        logger.info(f"Population: {self.config.population_size}, Generations: {self.config.generations}")
        
        # Initialize population
        self.population = self._initialize_population()
        
        # Evolution loop
        for generation in range(self.config.generations):
            # Evaluate fitness
            self.fitness_scores = [
                self._evaluate_fitness(ind, model, X_train, y_train, X_val, y_val, scoring)
                for ind in self.population
            ]
            
            # Track best
            best_idx = np.argmax(self.fitness_scores)
            if self.fitness_scores[best_idx] > self.best_score:
                self.best_score = self.fitness_scores[best_idx]
                self.best_individual = self.population[best_idx].copy()
            
            # Record history
            self.history['generation'].append(generation)
            self.history['best_score'].append(self.best_score)
            self.history['mean_score'].append(np.mean(self.fitness_scores))
            self.history['std_score'].append(np.std(self.fitness_scores))
            
            if verbose:
                logger.info(
                    f"Generation {generation + 1}/{self.config.generations}: "
                    f"Best={self.best_score:.4f}, "
                    f"Mean={self.history['mean_score'][-1]:.4f}, "
                    f"Std={self.history['std_score'][-1]:.4f}"
                )
            
            # Create next generation
            new_population = []
            
            # Elitism - keep best individuals
            elite_indices = np.argsort(self.fitness_scores)[-self.config.elite_size:]
            for idx in elite_indices:
                new_population.append(self.population[idx].copy())
            
            # Generate rest of population through selection, crossover, mutation
            while len(new_population) < self.config.population_size:
                # Selection
                parent1 = self._tournament_selection(self.population, self.fitness_scores)
                parent2 = self._tournament_selection(self.population, self.fitness_scores)
                
                # Crossover
                child1, child2 = self._crossover(parent1, parent2)
                
                # Mutation
                child1 = self._mutate(child1)
                child2 = self._mutate(child2)
                
                new_population.extend([child1, child2])
            
            # Trim to population size
            self.population = new_population[:self.config.population_size]
        
        logger.info(f"Optimization complete. Best score: {self.best_score:.4f}")
        logger.info(f"Best parameters: {self.best_individual}")
        
        return self.best_individual
    
    def get_history(self) -> pd.DataFrame:
        """Get optimization history as DataFrame"""
        return pd.DataFrame(self.history)
