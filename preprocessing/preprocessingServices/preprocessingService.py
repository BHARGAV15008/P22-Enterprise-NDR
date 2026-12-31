"""
Preprocessing Service Module
============================
Orchestrates preprocessing operations with factory pattern and CLI.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import pandas as pd
import numpy as np
from dataclasses import dataclass
from enum import Enum
import json


# Import all preprocessing modules
from ..cleaners import DataCleaner, CleaningConfig
from ..encoders import DataEncoder, EncoderConfig
from ..scalers import DataScaler, ScalerConfig
from ..normalizers import DataNormalizer, NormalizerConfig
from ..transformers import DataTransformer, TransformerConfig
from ..balancers import DataBalancer, BalancerConfig, BalancingResult
from ..validators import DataValidator, ValidationResult


class PreprocessingStep(Enum):
    """Available preprocessing steps."""
    VALIDATE = "validate"
    CLEAN = "clean"
    ENCODE = "encode"
    SCALE = "scale"
    NORMALIZE = "normalize"
    TRANSFORM = "transform"
    BALANCE = "balance"


@dataclass
class PreprocessingConfig:
    """Configuration for preprocessing pipeline."""
    
    steps: List[PreprocessingStep] = None
    cleaningConfig: Optional[CleaningConfig] = None
    encoderConfig: Optional[EncoderConfig] = None
    scalerConfig: Optional[ScalerConfig] = None
    normalizerConfig: Optional[NormalizerConfig] = None
    transformerConfig: Optional[TransformerConfig] = None
    balancerConfig: Optional[BalancerConfig] = None
    targetColumn: str = "label"
    
    def __post_init__(self):
        if self.steps is None:
            self.steps = [
                PreprocessingStep.VALIDATE,
                PreprocessingStep.CLEAN,
                PreprocessingStep.ENCODE,
                PreprocessingStep.SCALE
            ]


@dataclass
class PreprocessingResult:
    """Result of preprocessing pipeline."""
    
    success: bool
    data: Optional[pd.DataFrame]
    originalShape: Tuple[int, int]
    processedShape: Tuple[int, int]
    stepsApplied: List[str]
    validationResult: Optional[ValidationResult] = None
    balancingResult: Optional[BalancingResult] = None
    errors: List[str] = None
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.errors is None:
            self.errors = []
        if self.metadata is None:
            self.metadata = {}


class PreprocessorFactory:
    """
    Factory for creating preprocessor instances.
    
    Provides centralized creation of preprocessing components.
    """
    
    @staticmethod
    def createCleaner(config: Optional[CleaningConfig] = None) -> DataCleaner:
        """Create data cleaner instance."""
        return DataCleaner(config)
    
    @staticmethod
    def createEncoder(config: Optional[EncoderConfig] = None) -> DataEncoder:
        """Create data encoder instance."""
        return DataEncoder(config)
    
    @staticmethod
    def createScaler(config: Optional[ScalerConfig] = None) -> DataScaler:
        """Create data scaler instance."""
        return DataScaler(config)
    
    @staticmethod
    def createNormalizer(config: Optional[NormalizerConfig] = None) -> DataNormalizer:
        """Create data normalizer instance."""
        return DataNormalizer(config)
    
    @staticmethod
    def createTransformer(config: Optional[TransformerConfig] = None) -> DataTransformer:
        """Create data transformer instance."""
        return DataTransformer(config)
    
    @staticmethod
    def createBalancer(config: Optional[BalancerConfig] = None) -> DataBalancer:
        """Create data balancer instance."""
        return DataBalancer(config)
    
    @staticmethod
    def createValidator(**kwargs) -> DataValidator:
        """Create data validator instance."""
        return DataValidator(**kwargs)


class PreprocessingPipeline:
    """
    Preprocessing pipeline.
    
    Chains multiple preprocessing steps together.
    """
    
    def __init__(self, config: Optional[PreprocessingConfig] = None):
        """
        Initialize preprocessing pipeline.
        
        Args:
            config: Pipeline configuration
        """
        self.config = config or PreprocessingConfig()
        self._factory = PreprocessorFactory()
        self._stepsApplied: List[str] = []
        self._fittedComponents: Dict[str, Any] = {}
        
    def fit(self, data: pd.DataFrame) -> "PreprocessingPipeline":
        """
        Fit all preprocessing components.
        
        Args:
            data: Training data
            
        Returns:
            Fitted pipeline
        """
        currentData = data.copy()
        
        for step in self.config.steps:
            if step == PreprocessingStep.CLEAN:
                cleaner = self._factory.createCleaner(self.config.cleaningConfig)
                cleanResult = cleaner.clean(currentData)
                currentData = cleanResult.data
                # We don't store cleaner because it's mostly stateless or recalculates thresholds
            
            elif step == PreprocessingStep.ENCODE:
                encoder = self._factory.createEncoder(self.config.encoderConfig)
                currentData = encoder.encodeTarget(currentData)
                currentData = encoder.encodeCategorical(currentData, method="label")
                self._fittedComponents["encoder"] = encoder
            
            elif step == PreprocessingStep.SCALE:
                scaler = self._factory.createScaler(self.config.scalerConfig)
                # Exclude target column from scaling
                numericCols = currentData.select_dtypes(include=[np.number]).columns.tolist()
                if self.config.targetColumn in numericCols:
                    numericCols.remove(self.config.targetColumn)
                scaler.fit(currentData, columns=numericCols)
                self._fittedComponents["scaler"] = scaler
                currentData = scaler.transform(currentData)
                
            elif step == PreprocessingStep.NORMALIZE:
                normalizer = self._factory.createNormalizer(self.config.normalizerConfig)
                numericCols = currentData.select_dtypes(include=[np.number]).columns.tolist()
                if self.config.targetColumn in numericCols:
                    numericCols.remove(self.config.targetColumn)
                normalizer.fit(currentData, columns=numericCols)
                self._fittedComponents["normalizer"] = normalizer
                currentData = normalizer.transform(currentData)
                
            elif step == PreprocessingStep.TRANSFORM:
                transformer = self._factory.createTransformer(self.config.transformerConfig)
                transformer.fit(currentData)
                self._fittedComponents["transformer"] = transformer
                currentData = transformer.transform(currentData)
                
        return self
    
    def transform(self, data: pd.DataFrame) -> PreprocessingResult:
        """
        Apply preprocessing pipeline to data.
        
        Args:
            data: Input data
            
        Returns:
            Preprocessing result
        """
        currentData = data.copy()
        originalShape = currentData.shape
        self._stepsApplied = []
        errors: List[str] = []
        validationResult = None
        balancingResult = None
        
        try:
            for step in self.config.steps:
                if step == PreprocessingStep.VALIDATE:
                    validator = self._factory.createValidator()
                    validationResult = validator.validate(currentData)
                    self._stepsApplied.append("validate")
                    if not validationResult.isValid:
                        errors.append("Validation failed - see validationResult for details")
                        
                elif step == PreprocessingStep.CLEAN:
                    cleaner = self._factory.createCleaner(self.config.cleaningConfig)
                    cleanResult = cleaner.clean(currentData)
                    currentData = cleanResult.data
                    self._stepsApplied.append("clean")
                    
                elif step == PreprocessingStep.ENCODE:
                    encoder = self._factory.createEncoder(self.config.encoderConfig)
                    currentData = encoder.encodeTarget(currentData)
                    currentData = encoder.encodeCategorical(currentData, method="label")
                    self._stepsApplied.append("encode")
                    
                elif step == PreprocessingStep.SCALE:
                    if "scaler" in self._fittedComponents:
                        currentData = self._fittedComponents["scaler"].transform(currentData)
                    else:
                        scaler = self._factory.createScaler(self.config.scalerConfig)
                        currentData = scaler.fitTransform(currentData)
                    self._stepsApplied.append("scale")
                    
                elif step == PreprocessingStep.NORMALIZE:
                    if "normalizer" in self._fittedComponents:
                        currentData = self._fittedComponents["normalizer"].transform(currentData)
                    else:
                        normalizer = self._factory.createNormalizer(self.config.normalizerConfig)
                        currentData = normalizer.fitTransform(currentData)
                    self._stepsApplied.append("normalize")
                    
                elif step == PreprocessingStep.TRANSFORM:
                    if "transformer" in self._fittedComponents:
                        currentData = self._fittedComponents["transformer"].transform(currentData)
                    else:
                        transformer = self._factory.createTransformer(self.config.transformerConfig)
                        currentData = transformer.fitTransform(currentData)
                    self._stepsApplied.append("transform")
                    
                elif step == PreprocessingStep.BALANCE:
                    balancer = self._factory.createBalancer(self.config.balancerConfig)
                    currentData, balancingResult = balancer.balance(currentData)
                    self._stepsApplied.append("balance")
                    
        except Exception as e:
            errors.append(f"Error during preprocessing: {str(e)}")
            return PreprocessingResult(
                success=False,
                data=None,
                originalShape=originalShape,
                processedShape=(0, 0),
                stepsApplied=self._stepsApplied,
                validationResult=validationResult,
                balancingResult=balancingResult,
                errors=errors
            )
            
        return PreprocessingResult(
            success=len(errors) == 0 or all("Validation" in e for e in errors),
            data=currentData,
            originalShape=originalShape,
            processedShape=currentData.shape,
            stepsApplied=self._stepsApplied,
            validationResult=validationResult,
            balancingResult=balancingResult,
            errors=errors
        )
    
    def fitTransform(self, data: pd.DataFrame) -> PreprocessingResult:
        """Fit and transform in one step."""
        return self.fit(data).transform(data)


class InteractiveCLI:
    """
    Interactive CLI for preprocessing configuration.
    
    Guides user through preprocessing options.
    """
    
    def __init__(self):
        self._config = PreprocessingConfig()
        
    def run(self) -> PreprocessingConfig:
        """
        Run interactive CLI.
        
        Returns:
            Configured PreprocessingConfig
        """
        print("\n" + "=" * 60)
        print("PREPROCESSING CONFIGURATION")
        print("=" * 60)
        
        # Select steps
        self._selectSteps()
        
        # Configure each selected step
        for step in self._config.steps:
            if step == PreprocessingStep.CLEAN:
                self._configureCleaning()
            elif step == PreprocessingStep.ENCODE:
                self._configureEncoding()
            elif step == PreprocessingStep.SCALE:
                self._configureScaling()
            elif step == PreprocessingStep.NORMALIZE:
                self._configureNormalization()
            elif step == PreprocessingStep.TRANSFORM:
                self._configureTransformation()
            elif step == PreprocessingStep.BALANCE:
                self._configureBalancing()
                
        self._configureTarget()
        
        print("\n" + "=" * 60)
        print("Configuration complete!")
        print("=" * 60)
        
        return self._config
    
    def _selectSteps(self):
        """Select preprocessing steps."""
        print("\nAvailable preprocessing steps:")
        allSteps = list(PreprocessingStep)
        
        for i, step in enumerate(allSteps, 1):
            print(f"  {i}. {step.value}")
            
        print("\nEnter step numbers (comma-separated) or 'all':")
        print("Default: 1,2,3,4 (validate, clean, encode, scale)")
        
        userInput = input("> ").strip()
        
        if not userInput:
            self._config.steps = [
                PreprocessingStep.VALIDATE,
                PreprocessingStep.CLEAN,
                PreprocessingStep.ENCODE,
                PreprocessingStep.SCALE
            ]
        elif userInput.lower() == "all":
            self._config.steps = allSteps
        else:
            indices = [int(x.strip()) - 1 for x in userInput.split(",")]
            self._config.steps = [allSteps[i] for i in indices if 0 <= i < len(allSteps)]
            
    def _configureCleaning(self):
        """Configure cleaning options."""
        print("\n--- Cleaning Configuration ---")
        print("Missing value handling:")
        print("  1. drop    - Remove rows with missing values")
        print("  2. mean    - Fill with column mean")
        print("  3. median  - Fill with column median")
        print("  4. mode    - Fill with most frequent value")
        print("  5. zero    - Fill with zero")
        
        userInput = input("Select option [2]: ").strip()
        strategies = {"1": "drop", "2": "mean", "3": "median", "4": "mode", "5": "zero"}
        strategy = strategies.get(userInput, "mean")
        
        self._config.cleaningConfig = CleaningConfig(
            handleMissing=True,
            missingStrategy=strategy,
            handleDuplicates=True,
            handleInfinite=True,
            handleConstantColumns=True
        )
        
    def _configureEncoding(self):
        """Configure encoding options."""
        print("\n--- Encoding Configuration ---")
        print("Encoding method:")
        print("  1. label   - Label encoding")
        print("  2. onehot  - One-hot encoding")
        print("  3. ordinal - Ordinal encoding")
        
        userInput = input("Select option [1]: ").strip()
        methods = {"1": "label", "2": "onehot", "3": "ordinal"}
        method = methods.get(userInput, "label")
        
        self._config.encoderConfig = EncoderConfig(method=method)
        
    def _configureScaling(self):
        """Configure scaling options."""
        print("\n--- Scaling Configuration ---")
        print("Scaling method:")
        print("  1. standard - Standardize to zero mean and unit variance")
        print("  2. minmax   - Scale to [0, 1] range")
        print("  3. robust   - Scale using median and IQR")
        print("  4. maxabs   - Scale by maximum absolute value")
        
        userInput = input("Select option [1]: ").strip()
        methods = {"1": "standard", "2": "minmax", "3": "robust", "4": "maxabs"}
        method = methods.get(userInput, "standard")
        
        self._config.scalerConfig = ScalerConfig(method=method)
        
    def _configureNormalization(self):
        """Configure normalization options."""
        print("\n--- Normalization Configuration ---")
        print("Normalization method:")
        print("  1. l2   - L2 (Euclidean) normalization")
        print("  2. l1   - L1 normalization")
        print("  3. max  - Max normalization")
        
        userInput = input("Select option [1]: ").strip()
        methods = {"1": "l2", "2": "l1", "3": "max"}
        method = methods.get(userInput, "l2")
        
        self._config.normalizerConfig = NormalizerConfig(norm=method)
        
    def _configureTransformation(self):
        """Configure transformation options."""
        print("\n--- Transformation Configuration ---")
        print("Transformation method:")
        print("  1. log        - Natural log (for positive data)")
        print("  2. log1p      - log(1+x) (handles zeros)")
        print("  3. sqrt       - Square root")
        print("  4. polynomial - Polynomial features")
        print("  5. pca        - Principal Component Analysis")
        
        userInput = input("Select option [2]: ").strip()
        methods = {"1": "log", "2": "log1p", "3": "sqrt", "4": "polynomial", "5": "pca"}
        method = methods.get(userInput, "log1p")
        
        self._config.transformerConfig = TransformerConfig(method=method)
        
    def _configureBalancing(self):
        """Configure balancing options."""
        print("\n--- Balancing Configuration ---")
        print("Balancing method:")
        print("  1. smote        - SMOTE oversampling")
        print("  2. adasyn       - ADASYN adaptive oversampling")
        print("  3. random_over  - Random oversampling")
        print("  4. random_under - Random undersampling")
        
        userInput = input("Select option [1]: ").strip()
        methods = {"1": "smote", "2": "adasyn", "3": "random_over", "4": "random_under"}
        method = methods.get(userInput, "smote")
        
        self._config.balancerConfig = BalancerConfig(method=method)
        
    def _configureTarget(self):
        """Configure target column."""
        print("\n--- Target Column ---")
        targetCol = input("Enter target column name [label]: ").strip()
        self._config.targetColumn = targetCol if targetCol else "label"


class PreprocessingService:
    """
    Main preprocessing service.
    
    Provides high-level interface for preprocessing operations.
    """
    
    def __init__(self, config: Optional[PreprocessingConfig] = None):
        """
        Initialize preprocessing service.
        
        Args:
            config: Preprocessing configuration
        """
        self.config = config
        self._pipeline: Optional[PreprocessingPipeline] = None
        
    def preprocessData(
        self,
        data: pd.DataFrame,
        config: Optional[PreprocessingConfig] = None
    ) -> PreprocessingResult:
        """
        Preprocess data using pipeline.
        
        Args:
            data: Input data
            config: Optional override configuration
            
        Returns:
            Preprocessing result
        """
        pipelineConfig = config or self.config or PreprocessingConfig()
        self._pipeline = PreprocessingPipeline(pipelineConfig)
        return self._pipeline.fitTransform(data)
    
    def preprocessInteractive(self, data: pd.DataFrame) -> PreprocessingResult:
        """
        Run interactive preprocessing.
        
        Args:
            data: Input data
            
        Returns:
            Preprocessing result
        """
        cli = InteractiveCLI()
        config = cli.run()
        return self.preprocessData(data, config)
    
    def createPipeline(
        self,
        config: Optional[PreprocessingConfig] = None
    ) -> PreprocessingPipeline:
        """
        Create preprocessing pipeline.
        
        Args:
            config: Pipeline configuration
            
        Returns:
            Preprocessing pipeline
        """
        return PreprocessingPipeline(config or self.config or PreprocessingConfig())
    
    @staticmethod
    def getAvailableMethods() -> Dict[str, List[str]]:
        """Get all available preprocessing methods."""
        return {
            "cleaning": ["drop", "mean", "median", "mode", "zero", "forward_fill", "backward_fill"],
            "encoding": ["label", "onehot", "ordinal", "binary", "target"],
            "scaling": DataScaler.getAvailableMethods(),
            "normalization": DataNormalizer.getAvailableMethods(),
            "transformation": DataTransformer.getAvailableMethods(),
            "balancing": DataBalancer.getAvailableMethods()
        }
    
    @staticmethod
    def fromConfig(configPath: str) -> "PreprocessingService":
        """
        Create service from config file.
        
        Args:
            configPath: Path to config file
            
        Returns:
            Configured preprocessing service
        """
        with open(configPath, "r") as f:
            configDict = json.load(f)
            
        # Parse configuration
        steps = [PreprocessingStep(s) for s in configDict.get("steps", [])]
        
        config = PreprocessingConfig(
            steps=steps,
            targetColumn=configDict.get("targetColumn", "label")
        )
        
        return PreprocessingService(config)
