"""
Data Balancer Module
====================
Handles class imbalance in datasets using various techniques.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple, Union
import pandas as pd
import numpy as np
from dataclasses import dataclass
from collections import Counter


@dataclass
class BalancerConfig:
    """Configuration for balancing operations."""
    
    method: str = "smote"  # smote, adasyn, random_over, random_under, smoteenn, smotetomek
    targetColumn: str = "label"
    samplingStrategy: Union[str, float, Dict] = "auto"  # auto, minority, not minority, all, or dict
    randomState: int = 42
    kNeighbors: int = 5
    nJobs: int = -1


@dataclass
class BalancingResult:
    """Result of balancing operation."""
    
    success: bool
    originalShape: Tuple[int, int]
    balancedShape: Tuple[int, int]
    originalDistribution: Dict[Any, int]
    balancedDistribution: Dict[Any, int]
    method: str
    message: str = ""


class BaseBalancer(ABC):
    """Abstract base class for balancers."""
    
    def __init__(self, randomState: int = 42):
        self.randomState = randomState
        
    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> "BaseBalancer":
        """Fit balancer to data."""
        pass
    
    @abstractmethod
    def sample(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Resample data."""
        pass
    
    def fitSample(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Fit and resample in one step."""
        return self.fit(X, y).sample(X, y)
    
    @abstractmethod
    def getName(self) -> str:
        """Get balancer name."""
        pass


class RandomOverSampler(BaseBalancer):
    """
    Random Over-Sampling.
    
    Randomly duplicate minority class samples.
    """
    
    def __init__(
        self,
        samplingStrategy: Union[str, float, Dict] = "auto",
        randomState: int = 42
    ):
        """
        Initialize random over-sampler.
        
        Args:
            samplingStrategy: Sampling strategy
            randomState: Random seed
        """
        super().__init__(randomState)
        self.samplingStrategy = samplingStrategy
        self._targetCounts: Optional[Dict] = None
        
    def fit(self, X: np.ndarray, y: np.ndarray) -> "RandomOverSampler":
        """
        Fit oversampler to data.
        
        Args:
            X: Features
            y: Labels
            
        Returns:
            Fitted balancer
        """
        np.random.seed(self.randomState)
        
        classCounts = Counter(y)
        maxCount = max(classCounts.values())
        
        self._targetCounts = {}
        
        if self.samplingStrategy == "auto" or self.samplingStrategy == "not majority":
            for cls, count in classCounts.items():
                if count < maxCount:
                    self._targetCounts[cls] = maxCount - count
                else:
                    self._targetCounts[cls] = 0
        elif self.samplingStrategy == "minority":
            minClass = min(classCounts, key=classCounts.get)
            self._targetCounts[minClass] = maxCount - classCounts[minClass]
        elif self.samplingStrategy == "all":
            for cls, count in classCounts.items():
                self._targetCounts[cls] = maxCount - count
        elif isinstance(self.samplingStrategy, dict):
            for cls, targetCount in self.samplingStrategy.items():
                currentCount = classCounts.get(cls, 0)
                self._targetCounts[cls] = max(0, targetCount - currentCount)
                
        return self
    
    def sample(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Resample data using random oversampling.
        
        Args:
            X: Features
            y: Labels
            
        Returns:
            Resampled (X, y)
        """
        if self._targetCounts is None:
            self.fit(X, y)
            
        np.random.seed(self.randomState)
        
        XResampled = [X]
        yResampled = [y]
        
        for cls, nSamples in self._targetCounts.items():
            if nSamples > 0:
                indices = np.where(y == cls)[0]
                sampledIndices = np.random.choice(indices, size=nSamples, replace=True)
                XResampled.append(X[sampledIndices])
                yResampled.append(y[sampledIndices])
                
        return np.vstack(XResampled), np.concatenate(yResampled)
    
    def getName(self) -> str:
        return "RandomOverSampler"


class RandomUnderSampler(BaseBalancer):
    """
    Random Under-Sampling.
    
    Randomly remove majority class samples.
    """
    
    def __init__(
        self,
        samplingStrategy: Union[str, float, Dict] = "auto",
        randomState: int = 42,
        replacement: bool = False
    ):
        """
        Initialize random under-sampler.
        
        Args:
            samplingStrategy: Sampling strategy
            randomState: Random seed
            replacement: Whether to sample with replacement
        """
        super().__init__(randomState)
        self.samplingStrategy = samplingStrategy
        self.replacement = replacement
        self._targetCounts: Optional[Dict] = None
        
    def fit(self, X: np.ndarray, y: np.ndarray) -> "RandomUnderSampler":
        """
        Fit undersampler to data.
        
        Args:
            X: Features
            y: Labels
            
        Returns:
            Fitted balancer
        """
        classCounts = Counter(y)
        minCount = min(classCounts.values())
        
        self._targetCounts = {}
        
        if self.samplingStrategy == "auto" or self.samplingStrategy == "not minority":
            for cls, count in classCounts.items():
                self._targetCounts[cls] = minCount
        elif self.samplingStrategy == "majority":
            maxClass = max(classCounts, key=classCounts.get)
            for cls, count in classCounts.items():
                if cls == maxClass:
                    self._targetCounts[cls] = minCount
                else:
                    self._targetCounts[cls] = count
        elif isinstance(self.samplingStrategy, dict):
            for cls, targetCount in self.samplingStrategy.items():
                self._targetCounts[cls] = targetCount
        else:
            for cls, count in classCounts.items():
                self._targetCounts[cls] = count
                
        return self
    
    def sample(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Resample data using random undersampling.
        
        Args:
            X: Features
            y: Labels
            
        Returns:
            Resampled (X, y)
        """
        if self._targetCounts is None:
            self.fit(X, y)
            
        np.random.seed(self.randomState)
        
        XResampled = []
        yResampled = []
        
        for cls, targetCount in self._targetCounts.items():
            indices = np.where(y == cls)[0]
            
            if targetCount < len(indices):
                sampledIndices = np.random.choice(
                    indices, size=targetCount, replace=self.replacement
                )
            else:
                sampledIndices = indices
                
            XResampled.append(X[sampledIndices])
            yResampled.append(y[sampledIndices])
            
        return np.vstack(XResampled), np.concatenate(yResampled)
    
    def getName(self) -> str:
        return "RandomUnderSampler"


class SMOTEBalancer(BaseBalancer):
    """
    SMOTE (Synthetic Minority Over-sampling Technique).
    
    Creates synthetic samples by interpolating between minority class samples.
    """
    
    def __init__(
        self,
        samplingStrategy: Union[str, float, Dict] = "auto",
        kNeighbors: int = 5,
        randomState: int = 42
    ):
        """
        Initialize SMOTE balancer.
        
        Args:
            samplingStrategy: Sampling strategy
            kNeighbors: Number of nearest neighbors for interpolation
            randomState: Random seed
        """
        super().__init__(randomState)
        self.samplingStrategy = samplingStrategy
        self.kNeighbors = kNeighbors
        self._targetCounts: Optional[Dict] = None
        
    def fit(self, X: np.ndarray, y: np.ndarray) -> "SMOTEBalancer":
        """
        Fit SMOTE to data.
        
        Args:
            X: Features
            y: Labels
            
        Returns:
            Fitted balancer
        """
        classCounts = Counter(y)
        maxCount = max(classCounts.values())
        
        self._targetCounts = {}
        
        if self.samplingStrategy == "auto" or self.samplingStrategy == "minority":
            for cls, count in classCounts.items():
                if count < maxCount:
                    self._targetCounts[cls] = maxCount - count
                else:
                    self._targetCounts[cls] = 0
        elif isinstance(self.samplingStrategy, dict):
            for cls, targetCount in self.samplingStrategy.items():
                currentCount = classCounts.get(cls, 0)
                self._targetCounts[cls] = max(0, targetCount - currentCount)
                
        return self
    
    def sample(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate synthetic samples using SMOTE.
        
        Args:
            X: Features
            y: Labels
            
        Returns:
            Resampled (X, y) with synthetic samples
        """
        if self._targetCounts is None:
            self.fit(X, y)
            
        np.random.seed(self.randomState)
        
        XResampled = [X]
        yResampled = [y]
        
        for cls, nSamples in self._targetCounts.items():
            if nSamples > 0:
                indices = np.where(y == cls)[0]
                classSamples = X[indices]
                
                synthetic = self._generateSyntheticSamples(classSamples, nSamples)
                
                XResampled.append(synthetic)
                yResampled.append(np.full(nSamples, cls))
                
        return np.vstack(XResampled), np.concatenate(yResampled)
    
    def _generateSyntheticSamples(
        self,
        classSamples: np.ndarray,
        nSamples: int
    ) -> np.ndarray:
        """Generate synthetic samples using SMOTE interpolation."""
        nExisting = len(classSamples)
        
        if nExisting < 2:
            # Not enough samples for SMOTE, just duplicate
            return np.tile(classSamples, (nSamples, 1))[:nSamples]
            
        kNeighbors = min(self.kNeighbors, nExisting - 1)
        synthetic = np.zeros((nSamples, classSamples.shape[1]))
        
        # Simple distance calculation for neighbors
        for i in range(nSamples):
            # Pick random sample
            idx = np.random.randint(0, nExisting)
            sample = classSamples[idx]
            
            # Find k nearest neighbors
            distances = np.sum((classSamples - sample) ** 2, axis=1)
            neighborIndices = np.argsort(distances)[1:kNeighbors + 1]
            
            # Pick random neighbor
            neighborIdx = np.random.choice(neighborIndices)
            neighbor = classSamples[neighborIdx]
            
            # Generate synthetic sample by interpolation
            alpha = np.random.random()
            synthetic[i] = sample + alpha * (neighbor - sample)
            
        return synthetic
    
    def getName(self) -> str:
        return "SMOTEBalancer"


class ADASYNBalancer(BaseBalancer):
    """
    ADASYN (Adaptive Synthetic Sampling).
    
    Similar to SMOTE but generates more samples for harder-to-learn examples.
    """
    
    def __init__(
        self,
        samplingStrategy: Union[str, float, Dict] = "auto",
        kNeighbors: int = 5,
        randomState: int = 42
    ):
        """
        Initialize ADASYN balancer.
        
        Args:
            samplingStrategy: Sampling strategy
            kNeighbors: Number of nearest neighbors
            randomState: Random seed
        """
        super().__init__(randomState)
        self.samplingStrategy = samplingStrategy
        self.kNeighbors = kNeighbors
        
    def fit(self, X: np.ndarray, y: np.ndarray) -> "ADASYNBalancer":
        """Fit ADASYN to data."""
        return self
    
    def sample(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate synthetic samples using ADASYN.
        
        Args:
            X: Features
            y: Labels
            
        Returns:
            Resampled (X, y)
        """
        np.random.seed(self.randomState)
        
        classCounts = Counter(y)
        maxCount = max(classCounts.values())
        minorityClass = min(classCounts, key=classCounts.get)
        minorityCount = classCounts[minorityClass]
        
        # Calculate degree of imbalance
        d = minorityCount / maxCount
        
        if d >= 1:
            return X, y
            
        nSynthetic = maxCount - minorityCount
        
        # Get minority class samples
        minorityIndices = np.where(y == minorityClass)[0]
        minoritySamples = X[minorityIndices]
        
        kNeighbors = min(self.kNeighbors, len(minoritySamples) - 1)
        
        if kNeighbors < 1:
            # Use random oversampling fallback
            oversampler = RandomOverSampler(randomState=self.randomState)
            return oversampler.fitSample(X, y)
            
        # Calculate density distribution
        ratios = np.zeros(len(minoritySamples))
        
        for i, sample in enumerate(minoritySamples):
            distances = np.sum((X - sample) ** 2, axis=1)
            neighborIndices = np.argsort(distances)[1:kNeighbors + 2]
            neighborLabels = y[neighborIndices]
            
            # Ratio of majority class in neighborhood
            majorityInNeighbors = np.sum(neighborLabels != minorityClass)
            ratios[i] = majorityInNeighbors / kNeighbors
            
        # Normalize ratios
        if np.sum(ratios) > 0:
            ratios = ratios / np.sum(ratios)
        else:
            ratios = np.ones(len(minoritySamples)) / len(minoritySamples)
            
        # Calculate number of synthetic samples per minority sample
        nSamplesPerPoint = np.round(ratios * nSynthetic).astype(int)
        
        # Generate synthetic samples
        synthetic = []
        for i, nSamples in enumerate(nSamplesPerPoint):
            if nSamples > 0:
                sample = minoritySamples[i]
                distances = np.sum((minoritySamples - sample) ** 2, axis=1)
                neighborIndices = np.argsort(distances)[1:kNeighbors + 1]
                
                for _ in range(nSamples):
                    neighborIdx = np.random.choice(neighborIndices)
                    neighbor = minoritySamples[neighborIdx]
                    alpha = np.random.random()
                    synthetic.append(sample + alpha * (neighbor - sample))
                    
        if synthetic:
            syntheticX = np.array(synthetic)
            syntheticY = np.full(len(synthetic), minorityClass)
            return np.vstack([X, syntheticX]), np.concatenate([y, syntheticY])
            
        return X, y
    
    def getName(self) -> str:
        return "ADASYNBalancer"


class ClassWeightCalculator:
    """
    Calculate class weights for handling imbalance.
    
    Use with loss functions that support class weights.
    """
    
    @staticmethod
    def computeWeights(
        y: np.ndarray,
        method: str = "balanced"
    ) -> Dict[Any, float]:
        """
        Compute class weights.
        
        Args:
            y: Labels
            method: Weight calculation method
            
        Returns:
            Dictionary mapping class to weight
        """
        classCounts = Counter(y)
        nSamples = len(y)
        nClasses = len(classCounts)
        
        weights = {}
        
        if method == "balanced":
            for cls, count in classCounts.items():
                weights[cls] = nSamples / (nClasses * count)
        elif method == "inverse":
            for cls, count in classCounts.items():
                weights[cls] = 1.0 / count
        elif method == "sqrt_inverse":
            for cls, count in classCounts.items():
                weights[cls] = 1.0 / np.sqrt(count)
        else:
            # Equal weights
            for cls in classCounts:
                weights[cls] = 1.0
                
        return weights
    
    @staticmethod
    def toSampleWeights(y: np.ndarray, classWeights: Dict[Any, float]) -> np.ndarray:
        """Convert class weights to sample weights."""
        return np.array([classWeights[label] for label in y])


class DataBalancer:
    """
    Main balancer orchestrator.
    
    Provides unified interface for different balancing methods.
    """
    
    _balancerRegistry: Dict[str, type] = {
        "random_over": RandomOverSampler,
        "random_under": RandomUnderSampler,
        "smote": SMOTEBalancer,
        "adasyn": ADASYNBalancer
    }
    
    def __init__(self, config: Optional[BalancerConfig] = None):
        """
        Initialize data balancer.
        
        Args:
            config: Balancing configuration
        """
        self.config = config or BalancerConfig()
        self._balancer: Optional[BaseBalancer] = None
        
    def balance(self, data: pd.DataFrame) -> Tuple[pd.DataFrame, BalancingResult]:
        """
        Balance dataset.
        
        Args:
            data: Input DataFrame with target column
            
        Returns:
            Tuple of (balanced DataFrame, balancing result)
        """
        targetColumn = self.config.targetColumn
        
        if targetColumn not in data.columns:
            return data, BalancingResult(
                success=False,
                originalShape=data.shape,
                balancedShape=data.shape,
                originalDistribution={},
                balancedDistribution={},
                method=self.config.method,
                message=f"Target column '{targetColumn}' not found"
            )
            
        X = data.drop(columns=[targetColumn]).values
        y = data[targetColumn].values
        
        originalDistribution = dict(Counter(y))
        
        # Get balancer
        method = self.config.method.lower()
        if method not in self._balancerRegistry:
            raise ValueError(f"Unknown balancing method: {method}")
            
        self._balancer = self._getBalancer(method)
        
        # Resample
        XResampled, yResampled = self._balancer.fitSample(X, y)
        
        # Reconstruct DataFrame
        columns = [col for col in data.columns if col != targetColumn]
        dfResampled = pd.DataFrame(XResampled, columns=columns)
        dfResampled[targetColumn] = yResampled
        
        # Shuffle
        dfResampled = dfResampled.sample(frac=1, random_state=self.config.randomState)
        dfResampled = dfResampled.reset_index(drop=True)
        
        balancedDistribution = dict(Counter(yResampled))
        
        return dfResampled, BalancingResult(
            success=True,
            originalShape=data.shape,
            balancedShape=dfResampled.shape,
            originalDistribution=originalDistribution,
            balancedDistribution=balancedDistribution,
            method=self.config.method,
            message="Balancing completed successfully"
        )
    
    def _getBalancer(self, method: str) -> BaseBalancer:
        """Get balancer instance based on method."""
        if method == "random_over":
            return RandomOverSampler(
                samplingStrategy=self.config.samplingStrategy,
                randomState=self.config.randomState
            )
        elif method == "random_under":
            return RandomUnderSampler(
                samplingStrategy=self.config.samplingStrategy,
                randomState=self.config.randomState
            )
        elif method == "smote":
            return SMOTEBalancer(
                samplingStrategy=self.config.samplingStrategy,
                kNeighbors=self.config.kNeighbors,
                randomState=self.config.randomState
            )
        elif method == "adasyn":
            return ADASYNBalancer(
                samplingStrategy=self.config.samplingStrategy,
                kNeighbors=self.config.kNeighbors,
                randomState=self.config.randomState
            )
        else:
            return self._balancerRegistry[method](randomState=self.config.randomState)
    
    def getClassWeights(
        self,
        data: pd.DataFrame,
        method: str = "balanced"
    ) -> Dict[Any, float]:
        """
        Get class weights without resampling.
        
        Args:
            data: Input DataFrame
            method: Weight calculation method
            
        Returns:
            Class weights dictionary
        """
        y = data[self.config.targetColumn].values
        return ClassWeightCalculator.computeWeights(y, method)
    
    @classmethod
    def getAvailableMethods(cls) -> List[str]:
        """Get available balancing methods."""
        return list(cls._balancerRegistry.keys())
