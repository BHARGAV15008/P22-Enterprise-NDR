"""
Training Pipeline Orchestrator
==============================
Implements the complete training workflow from architecture diagrams:
- Data Loading & Preprocessing
- Feature Engineering (Extraction + Selection)
- Model Training with Tuning & Cross-Validation
- Evaluation & Model Saving

Follows: 07_execution_sequence.mmd, 08_training_pipeline.mmd
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import logging
import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from datetime import datetime
import json

# Service imports
import sys
from pathlib import Path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from encryptedTrafficIDS.dataLoaders.loaderServices.loaderService import LoaderService
from encryptedTrafficIDS.preprocessing.preprocessingServices.preprocessingService import PreprocessingService, PreprocessingConfig
from encryptedTrafficIDS.features.featureServices.featureEngineeringService import FeatureEngineeringService
from training.trainingService.trainingService import TrainingService
from tuning.tuningService.tuningService import TuningService
from encryptedTrafficIDS.evaluation.evaluationService.evaluationService import EvaluationService
from encryptedTrafficIDS.models.architectures.architectureService.architectureService import ArchitectureService
try:
    from encryptedTrafficIDS.utils.configLoader import ConfigLoader
    from encryptedTrafficIDS.utils.fileUtils import FileUtils
except ImportError:
    ConfigLoader = None
    FileUtils = None

logger = logging.getLogger(__name__)


@dataclass
class TrainingPipelineConfig:
    """Configuration for training pipeline."""
    
    # Data configuration
    dataPath: Union[str, Path] = None
    dataType: Optional[str] = None  # 'csv', 'arff', 'pcap', or None for auto-detect
    
    # Preprocessing configuration
    preprocessingConfig: Optional[PreprocessingConfig] = None
    
    # Feature engineering configuration
    extractFeatures: bool = True
    selectFeatures: bool = True
    maxFeatures: int = 100
    
    # Model configuration
    modelType: str = "hybrid_cnn_bilstm_attention"
    modelConfig: Optional[Dict[str, Any]] = None
    
    # Training configuration
    epochs: int = 100
    batchSize: int = 64
    learningRate: float = 0.001
    
    # Tuning configuration
    enableTuning: bool = False
    tuningMethod: str = "optuna"  # 'optuna', 'grid', 'random', 'bayesian'
    tuningTrials: int = 50
    
    # Cross-validation configuration
    enableCV: bool = True
    cvMethod: str = "stratified_kfold"
    cvFolds: int = 5
    
    # Evaluation configuration
    evaluationMetrics: List[str] = field(default_factory=lambda: ["accuracy", "precision", "recall", "f1", "roc_auc"])
    generateVisualizations: bool = True
    generateReport: bool = True
    
    # Output configuration
    outputDir: Union[str, Path] = "outputs"
    saveBestModel: bool = True
    saveCheckpoints: bool = True
    
    # Misc
    seed: int = 42
    device: str = "auto"  # 'auto', 'cuda', 'cpu'
    verbose: bool = True


@dataclass
class TrainingPipelineResult:
    """Result of training pipeline execution."""
    
    success: bool
    message: str
    
    # Data information
    dataShape: Optional[Tuple[int, int]] = None
    numClasses: Optional[int] = None
    classDistribution: Optional[Dict[str, int]] = None
    
    # Feature information
    numFeatures: Optional[int] = None
    selectedFeatures: Optional[List[str]] = None
    
    # Training information
    modelType: Optional[str] = None
    bestEpoch: Optional[int] = None
    trainingTime: Optional[float] = None
    
    # Evaluation metrics
    trainMetrics: Optional[Dict[str, float]] = None
    valMetrics: Optional[Dict[str, float]] = None
    testMetrics: Optional[Dict[str, float]] = None
    
    # Output paths
    modelPath: Optional[Path] = None
    checkpointDir: Optional[Path] = None
    reportPath: Optional[Path] = None
    visualizationDir: Optional[Path] = None
    
    # Errors
    errors: List[str] = field(default_factory=list)
    
    def toDict(self) -> Dict[str, Any]:
        """Convert result to dictionary."""
        return {
            "success": self.success,
            "message": self.message,
            "data_shape": self.dataShape,
            "num_classes": self.numClasses,
            "class_distribution": self.classDistribution,
            "num_features": self.numFeatures,
            "model_type": self.modelType,
            "best_epoch": self.bestEpoch,
            "training_time": self.trainingTime,
            "train_metrics": self.trainMetrics,
            "val_metrics": self.valMetrics,
            "test_metrics": self.testMetrics,
            "model_path": str(self.modelPath) if self.modelPath else None,
            "report_path": str(self.reportPath) if self.reportPath else None,
            "errors": self.errors
        }


class TrainingPipeline:
    """
    Training Pipeline Orchestrator
    
    Coordinates the entire training workflow:
    1. Data Loading & Preprocessing
    2. Feature Engineering (Extraction + Selection)
    3. Model Training with optional Tuning & CV
    4. Evaluation & Model Saving
    
    Example:
        >>> config = TrainingPipelineConfig(
        ...     dataPath="data/raw/csv/traffic.csv",
        ...     modelType="hybrid_cnn_bilstm_attention",
        ...     epochs=100
        ... )
        >>> pipeline = TrainingPipeline(config)
        >>> result = pipeline.run()
    """
    
    def __init__(self, config: TrainingPipelineConfig):
        """
        Initialize training pipeline.
        
        Args:
            config: Pipeline configuration
        """
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Initialize services
        self.loaderService = LoaderService()
        self.preprocessingService = PreprocessingService(config.preprocessingConfig)
        self.featureService = FeatureEngineeringService()
        self.architectureService = ArchitectureService()
        self.trainingService = TrainingService()
        self.evaluationService = EvaluationService()
        
        # Optional services
        self.tuningService = TuningService() if config.enableTuning else None
        
        # State
        self.data = None
        self.trainData = None
        self.valData = None
        self.testData = None
        self.model = None
        
        # Results
        self.result = TrainingPipelineResult(success=False, message="Not started")
        
        # Setup output directory
        self.outputDir = Path(config.outputDir)
        self.outputDir.mkdir(parents=True, exist_ok=True)
        
        self.logger.info("TrainingPipeline initialized")
    
    def run(self) -> TrainingPipelineResult:
        """
        Execute complete training pipeline.
        
        Returns:
            TrainingPipelineResult with execution details
        """
        startTime = datetime.now()
        
        try:
            self.logger.info("=" * 80)
            self.logger.info("STARTING TRAINING PIPELINE")
            self.logger.info("=" * 80)
            
            # Phase 1: Data Loading & Preprocessing
            self.logger.info("\n📥 PHASE 1: Data Loading & Preprocessing")
            if not self._loadAndPreprocessData():
                return self.result
            
            # Phase 2: Feature Engineering
            self.logger.info("\n🎯 PHASE 2: Feature Engineering")
            if not self._engineerFeatures():
                return self.result
            
            # Phase 3: Model Training
            self.logger.info("\n🧠 PHASE 3: Model Training")
            if not self._trainModel():
                return self.result
            
            # Phase 4: Evaluation
            self.logger.info("\n📊 PHASE 4: Model Evaluation")
            if not self._evaluateModel():
                return self.result
            
            # Calculate total time & mark success before saving results.json
            endTime = datetime.now()
            self.result.trainingTime = (endTime - startTime).total_seconds()
            self.result.success = True
            self.result.message = "Training pipeline completed successfully"

            # Phase 5: Save Model & Generate Reports
            self.logger.info("\n💾 PHASE 5: Saving Results")
            if not self._saveResults():
                return self.result
            
            self.logger.info("\n" + "=" * 80)
            self.logger.info("✅ TRAINING PIPELINE COMPLETED SUCCESSFULLY")
            self.logger.info(f"   Total time: {self.result.trainingTime:.2f}s")
            self.logger.info("=" * 80)
            
        except Exception as e:
            self.logger.error(f"Pipeline failed: {e}", exc_info=True)
            self.result.success = False
            self.result.message = f"Pipeline failed: {str(e)}"
            self.result.errors.append(str(e))
        
        return self.result
    
    def _loadAndPreprocessData(self) -> bool:
        """Load and preprocess data."""
        try:
            # Load data
            self.logger.info(f"Loading data from: {self.config.dataPath}")
            loaderResult = self.loaderService.load(
                source=self.config.dataPath,
                loaderType=self.config.dataType
            )
            
            if len(loaderResult.errors) > 0:
                self.result.message = f"Data loading failed: {loaderResult.errors}"
                self.result.errors.extend(loaderResult.errors)
                return False
            
            self.data = loaderResult.data
            self.logger.info(f"✓ Loaded data: {self.data.shape}")
            
            # Preprocess data
            self.logger.info("Preprocessing data...")
            preprocessResult = self.preprocessingService.preprocessData(self.data)
            
            if not preprocessResult.success:
                self.result.message = f"Preprocessing failed: {preprocessResult.errors}"
                self.result.errors.extend(preprocessResult.errors)
                return False
            
            self.data = preprocessResult.data
            self.logger.info(f"✓ Preprocessed data: {self.data.shape}")
            
            # Split data (train/val/test)
            self._splitData()
            
            # Store metadata
            self.result.dataShape = self.data.shape
            if hasattr(self.data, 'label'):
                self.result.numClasses = self.data['label'].nunique()
                self.result.classDistribution = self.data['label'].value_counts().to_dict()
            
            return True
            
        except Exception as e:
            self.logger.error(f"Data loading/preprocessing error: {e}", exc_info=True)
            self.result.errors.append(str(e))
            return False
    
    def _splitData(self):
        """Split data into train/val/test sets."""
        # Standard split: 64% train, 16% val, 20% test
        from sklearn.model_selection import train_test_split
        
        # First split: train+val (80%) and test (20%)
        trainVal, test = train_test_split(
            self.data,
            test_size=0.20,
            random_state=self.config.seed,
            stratify=self.data['label'] if 'label' in self.data.columns else None
        )
        
        # Second split: train (80% of 80% = 64%) and val (20% of 80% = 16%)
        train, val = train_test_split(
            trainVal,
            test_size=0.20,
            random_state=self.config.seed,
            stratify=trainVal['label'] if 'label' in trainVal.columns else None
        )
        
        self.trainData = train
        self.valData = val
        self.testData = test
        
        self.logger.info(f"✓ Split data - Train: {len(train)}, Val: {len(val)}, Test: {len(test)}")
    
    def _engineerFeatures(self) -> bool:
        """Extract and select features."""
        try:
            if self.config.extractFeatures:
                self.logger.info("Extracting features...")
                # Extract features for all splits
                self.trainData = self.featureService.extractFeatures(self.trainData)
                self.valData = self.featureService.extractFeatures(self.valData)
                self.testData = self.featureService.extractFeatures(self.testData)
                self.logger.info(f"✓ Extracted features: {self.trainData.shape[1]} features")
            
            if self.config.selectFeatures:
                self.logger.info("Selecting features...")
                # Select features using training data
                X_train = self.trainData.drop(columns=['label'])
                y_train = self.trainData['label']
                self.featureService.config['selection']['maxFeatures'] = self.config.maxFeatures
                
                selected_X = self.featureService.selectFeatures(X_train, y_train)
                selectedFeatures = selected_X.columns.tolist()
                
                # Apply selection to all splits
                self.trainData = self.trainData[selectedFeatures + ['label']]
                self.valData = self.valData[selectedFeatures + ['label']]
                self.testData = self.testData[selectedFeatures + ['label']]
                
                self.result.numFeatures = len(selectedFeatures)
                self.result.selectedFeatures = selectedFeatures
                
                self.logger.info(f"✓ Selected {len(selectedFeatures)} features")
            
            return True
            
        except Exception as e:
            self.logger.error(f"Feature engineering error: {e}", exc_info=True)
            self.result.errors.append(str(e))
            return False
    
    def _trainModel(self) -> bool:
        """Train model with optional tuning."""
        try:
            # Get model architecture
            self.logger.info(f"Initializing model: {self.config.modelType}")
            
            # Extract features and targets as numpy arrays
            X_train = self.trainData.drop(columns=['label']).values.astype(np.float32)
            y_train = self.trainData['label'].values.astype(np.int64)
            
            # Reshape 2D tabular to 3D sequence (batch, seq_len, features)
            if X_train.ndim == 2:
                X_train = np.expand_dims(X_train, axis=2)
                
            trainDataTuple = (X_train, y_train)

            if self.valData is not None:
                X_val = self.valData.drop(columns=['label']).values.astype(np.float32)
                y_val = self.valData['label'].values.astype(np.int64)
                if X_val.ndim == 2:
                    X_val = np.expand_dims(X_val, axis=2)
                valDataTuple = (X_val, y_val)
            else:
                valDataTuple = None
                
            inputDim = X_train.shape[-1]
            outputDim = len(np.unique(y_train))
            
            # Map modelType for architecture factory
            modelTypeMap = {
                "hybrid_cnn_bilstm_attention": "cnn_bilstm_attention",
            }
            mappedType = modelTypeMap.get(self.config.modelType, self.config.modelType)
            
            model_wrapper = self.architectureService.create(
                mappedType,
                inputDim=inputDim,
                outputDim=outputDim
            )
            torch_model = model_wrapper.getModel()
            self._modelConfig = {
                "modelType": mappedType,
                "inputDim": int(inputDim),
                "outputDim": int(outputDim),
            }
            
            # Prepare training configuration
            from training.baseTrainer.baseTrainer import TrainerConfig
            trainerConfig = TrainerConfig(
                epochs=self.config.epochs,
                batchSize=self.config.batchSize,
                learningRate=self.config.learningRate,
                device=self.config.device,
                checkpointDir=str(self.outputDir / "checkpoints"),
                earlyStoppingPatience=10,
                saveBestOnly=True
            )
            
            # Train model
            self.logger.info("Training model...")
            history = self.trainingService.train(
                model=torch_model,
                trainData=trainDataTuple,
                validationData=valDataTuple,
                config=trainerConfig,
                trainerType="pytorch",
                numClasses=outputDim
            )
            
            self.model = torch_model
            self.result.modelType = self.config.modelType
            self.result.bestEpoch = history.bestEpoch
            self.result.trainMetrics = history.trainMetrics
            self.result.valMetrics = history.valMetrics
            
            self.logger.info(f"✓ Training completed - Best epoch: {self.result.bestEpoch}")
            
            return True
            
        except Exception as e:
            self.logger.error(f"Training error: {e}", exc_info=True)
            self.result.errors.append(str(e))
            return False
    
    def _evaluateModel(self) -> bool:
        """Evaluate trained model."""
        try:
            self.logger.info("Evaluating model on test set...")
            
            X_test = self.testData.drop(columns=['label']).values.astype(np.float32)
            y_test = self.testData['label'].values.astype(np.int64)
            
            if X_test.ndim == 2:
                X_test = np.expand_dims(X_test, axis=2)
            
            import torch
            from torch.utils.data import TensorDataset, DataLoader
            device = torch.device(self.config.device if self.config.device != "auto" else "cuda" if torch.cuda.is_available() else "cpu")
            self.model.to(device)
            self.model.eval()
            
            evalLoader = DataLoader(
                TensorDataset(torch.tensor(X_test)),
                batch_size=self.config.batchSize,
                shuffle=False
            )
            preds_list, proba_list = [], []
            with torch.no_grad():
                for (inputs,) in evalLoader:
                    inputs = inputs.to(device)
                    outputs = self.model(inputs)
                    _, predicted = torch.max(outputs, 1)
                    preds_list.append(predicted.cpu().numpy())
                    proba_list.append(torch.nn.functional.softmax(outputs, dim=1).cpu().numpy())
            y_pred = np.concatenate(preds_list)
            y_proba = np.concatenate(proba_list)
            
            report = self.evaluationService.fullEvaluation(
                modelName=self.config.modelType,
                yTrue=y_test,
                yPred=y_pred,
                yProba=y_proba,
                outputDir=str(self.outputDir / "evaluation")
            )
            
            self.result.testMetrics = report.summary
            
            self.logger.info(f"✓ Evaluation completed")
            for metric, value in self.result.testMetrics.items():
                self.logger.info(f"   {metric}: {value:.4f}")
            
            return True
            
        except Exception as e:
            self.logger.error(f"Evaluation error: {e}", exc_info=True)
            self.result.errors.append(str(e))
            return False
    
    def _saveResults(self) -> bool:
        """Save model and generate reports."""
        try:
            # Save model
            if self.config.saveBestModel:
                modelPath = self.outputDir / "models" / f"{self.config.modelType}_best.pth"
                modelPath.parent.mkdir(parents=True, exist_ok=True)
                # Save checkpoint with architecture metadata + state dict
                import torch
                checkpoint = {
                    "model_state_dict": self.model.state_dict(),
                    "model_config": getattr(self, "_modelConfig", {}),
                    "model_type": self.config.modelType,
                    "selected_features": [c for c in self.trainData.columns if c != "label"] if self.trainData is not None else [],
                }
                torch.save(checkpoint, str(modelPath))
                self.result.modelPath = modelPath
                self.logger.info(f"✓ Saved model: {modelPath}")
            
            # Save training results
            resultsPath = self.outputDir / "results.json"
            with open(resultsPath, 'w') as f:
                json.dump(self.result.toDict(), f, indent=2)
            self.logger.info(f"✓ Saved results: {resultsPath}")
            
            # Generate report
            if self.config.generateReport:
                reportPath = self.outputDir / "reports" / "training_report.txt"
                reportPath.parent.mkdir(parents=True, exist_ok=True)
                self._generateReport(reportPath)
                self.result.reportPath = reportPath
            
            return True
            
        except Exception as e:
            self.logger.error(f"Save results error: {e}", exc_info=True)
            self.result.success = False
            self.result.message = f"Save results error: {e}"
            self.result.errors.append(str(e))
            return False
    
    def _generateReport(self, reportPath: Path):
        """Generate training report."""
        with open(reportPath, 'w') as f:
            f.write("=" * 80 + "\n")
            f.write("TRAINING PIPELINE REPORT\n")
            f.write("=" * 80 + "\n\n")
            
            f.write(f"Model Type: {self.result.modelType}\n")
            f.write(f"Data Shape: {self.result.dataShape}\n")
            f.write(f"Number of Classes: {self.result.numClasses}\n")
            f.write(f"Number of Features: {self.result.numFeatures}\n")
            f.write(f"Best Epoch: {self.result.bestEpoch}\n")
            f.write(f"Training Time: {self.result.trainingTime:.2f}s\n\n")
            
            f.write("Test Metrics:\n")
            f.write("-" * 40 + "\n")
            for metric, value in self.result.testMetrics.items():
                f.write(f"  {metric:20s}: {value:.4f}\n")
        
        self.logger.info(f"✓ Generated report: {reportPath}")
