"""
Encrypted Traffic IDS
======================
Machine Learning-based Intrusion Detection System for Encrypted Network Traffic.

An enterprise-grade ML pipeline for detecting intrusions in encrypted network
traffic using hybrid deep learning architectures and ensemble methods.

The legacy top-level re-exports (config / features / models / training / tuning /
evaluation) are guarded: they are exposed when the corresponding legacy modules
are present, and skipped silently in refactored deployments where the Service &
Registry layout (``models.architectures`` / ``pipelines`` / ``api`` ...) is used
instead. This keeps ``import encryptedTrafficIDS`` functional in both layouts.

Author: P22 Research Team
Version: 2.0.0 (Enterprise NDR)
"""

__version__ = "2.0.0"
__author__ = "P22 Research Team"

import logging as _logging

_legacyExports: dict = {}

# Configuration (legacy layout)
try:
    from config import (  # type: ignore
        Config,
        DataConfig,
        FeatureConfig,
        ModelConfig,
        TrainingConfig,
        EvaluationConfig,
    )
    _legacyExports.update({
        "Config": Config, "DataConfig": DataConfig, "FeatureConfig": FeatureConfig,
        "ModelConfig": ModelConfig, "TrainingConfig": TrainingConfig,
        "EvaluationConfig": EvaluationConfig,
    })
except ImportError:
    pass

# Features (legacy layout)
try:
    from features import (  # type: ignore
        DataLoaderService, BaseDataLoader, CSVDataLoader, ARFFDataLoader, PcapDataLoader,
        PreprocessingService, BasePreprocessor, StandardScalerPreprocessor,
        MinMaxScalerPreprocessor, RobustScalerPreprocessor, LabelEncoderPreprocessor,
        FeatureExtractionService, BaseFeatureExtractor, StatisticalFeatureExtractor,
        FlowFeatureExtractor, PacketFeatureExtractor,
        FeatureSelectionService, BaseFeatureSelector, VarianceThresholdSelector,
        MutualInfoSelector, RFESelector,
        FeatureEngineeringService, BaseFeatureEngineer, PolynomialFeatureEngineer,
        InteractionFeatureEngineer, TemporalFeatureEngineer,
    )
    _legacyExports.update({
        "DataLoaderService": DataLoaderService, "BaseDataLoader": BaseDataLoader,
        "CSVDataLoader": CSVDataLoader, "ARFFDataLoader": ARFFDataLoader,
        "PcapDataLoader": PcapDataLoader,
        "PreprocessingService": PreprocessingService,
        "BasePreprocessor": BasePreprocessor,
        "StandardScalerPreprocessor": StandardScalerPreprocessor,
        "MinMaxScalerPreprocessor": MinMaxScalerPreprocessor,
        "RobustScalerPreprocessor": RobustScalerPreprocessor,
        "LabelEncoderPreprocessor": LabelEncoderPreprocessor,
        "FeatureExtractionService": FeatureExtractionService,
        "BaseFeatureExtractor": BaseFeatureExtractor,
        "StatisticalFeatureExtractor": StatisticalFeatureExtractor,
        "FlowFeatureExtractor": FlowFeatureExtractor,
        "PacketFeatureExtractor": PacketFeatureExtractor,
        "FeatureSelectionService": FeatureSelectionService,
        "BaseFeatureSelector": BaseFeatureSelector,
        "VarianceThresholdSelector": VarianceThresholdSelector,
        "MutualInfoSelector": MutualInfoSelector,
        "RFESelector": RFESelector,
        "FeatureEngineeringService": FeatureEngineeringService,
        "BaseFeatureEngineer": BaseFeatureEngineer,
        "PolynomialFeatureEngineer": PolynomialFeatureEngineer,
        "InteractionFeatureEngineer": InteractionFeatureEngineer,
        "TemporalFeatureEngineer": TemporalFeatureEngineer,
    })
except ImportError:
    pass

# Models (legacy layout)
try:
    from models import (  # type: ignore
        ArchitectureService, ArchitectureFactory, CNNBiLSTMAttention, CNNTransformer,
        MultiHeadAttention, TransformerEncoder, VanillaAutoencoder, VariationalAutoencoder,
        EnsembleService, EnsembleFactory, RandomForestClassifier, XGBoostClassifier,
        LightGBMClassifier, CatBoostClassifier, VotingEnsemble, StackingEnsemble,
    )
    _legacyExports.update({
        "ArchitectureService": ArchitectureService,
        "ArchitectureFactory": ArchitectureFactory,
        "CNNBiLSTMAttention": CNNBiLSTMAttention,
        "CNNTransformer": CNNTransformer,
        "MultiHeadAttention": MultiHeadAttention,
        "TransformerEncoder": TransformerEncoder,
        "VanillaAutoencoder": VanillaAutoencoder,
        "VariationalAutoencoder": VariationalAutoencoder,
        "EnsembleService": EnsembleService, "EnsembleFactory": EnsembleFactory,
        "RandomForestClassifier": RandomForestClassifier,
        "XGBoostClassifier": XGBoostClassifier,
        "LightGBMClassifier": LightGBMClassifier,
        "CatBoostClassifier": CatBoostClassifier,
        "VotingEnsemble": VotingEnsemble, "StackingEnsemble": StackingEnsemble,
    })
except ImportError:
    pass

# Training (legacy layout)
try:
    from training import (  # type: ignore
        TrainingService, TrainerFactory, PyTorchTrainer, TrainerConfig, TrainingHistory,
        EarlyStopping, ModelCheckpoint, LearningRateScheduler, TensorBoardLogger,
    )
    _legacyExports.update({
        "TrainingService": TrainingService, "TrainerFactory": TrainerFactory,
        "PyTorchTrainer": PyTorchTrainer, "TrainerConfig": TrainerConfig,
        "TrainingHistory": TrainingHistory, "EarlyStopping": EarlyStopping,
        "ModelCheckpoint": ModelCheckpoint,
        "LearningRateScheduler": LearningRateScheduler,
        "TensorBoardLogger": TensorBoardLogger,
    })
except ImportError:
    pass

# Tuning (legacy layout)
try:
    from tuning import (  # type: ignore
        TuningService, TunerFactory, CVFactory, GridSearchTuner, RandomSearchTuner,
        BayesianOptimizationTuner, StratifiedKFold, NestedCrossValidator, TuningPipeline,
    )
    _legacyExports.update({
        "TuningService": TuningService, "TunerFactory": TunerFactory,
        "CVFactory": CVFactory, "GridSearchTuner": GridSearchTuner,
        "RandomSearchTuner": RandomSearchTuner,
        "BayesianOptimizationTuner": BayesianOptimizationTuner,
        "StratifiedKFold": StratifiedKFold,
        "NestedCrossValidator": NestedCrossValidator,
        "TuningPipeline": TuningPipeline,
    })
except ImportError:
    pass

# Evaluation (legacy layout)
try:
    from evaluation import (  # type: ignore
        EvaluationService, MetricsFactory, VisualizerFactory,
        ClassificationMetricsCalculator, BinaryClassificationMetrics,
        ROCCurveCalculator, PRCurveCalculator, ConfusionMatrixVisualizer,
        ROCCurveVisualizer, MetricsBarVisualizer, EvaluationPipeline, EvaluationReport,
    )
    _legacyExports.update({
        "EvaluationService": EvaluationService, "MetricsFactory": MetricsFactory,
        "VisualizerFactory": VisualizerFactory,
        "ClassificationMetricsCalculator": ClassificationMetricsCalculator,
        "BinaryClassificationMetrics": BinaryClassificationMetrics,
        "ROCCurveCalculator": ROCCurveCalculator,
        "PRCurveCalculator": PRCurveCalculator,
        "ConfusionMatrixVisualizer": ConfusionMatrixVisualizer,
        "ROCCurveVisualizer": ROCCurveVisualizer,
        "MetricsBarVisualizer": MetricsBarVisualizer,
        "EvaluationPipeline": EvaluationPipeline, "EvaluationReport": EvaluationReport,
    })
except ImportError:
    pass

__all__ = ["__version__", "__author__"] + sorted(_legacyExports.keys())

_logging.getLogger(__name__).debug(
    "encryptedTrafficIDS %s loaded with %d legacy exports",
    __version__, len(_legacyExports),
)
