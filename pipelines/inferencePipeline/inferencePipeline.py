"""
Inference Pipeline Orchestrator
================================
Implements real-time and batch inference workflow from architecture diagrams.

Follows: 09_inference_pipeline.mmd
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import logging
import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from datetime import datetime
import json
import torch

# Service imports
import sys
from pathlib import Path as PathLib
project_root = PathLib(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from encryptedTrafficIDS.dataLoaders.loaderServices.loaderService import LoaderService
from encryptedTrafficIDS.preprocessing.preprocessingServices.preprocessingService import PreprocessingService
from encryptedTrafficIDS.features.featureServices.featureEngineeringService import FeatureEngineeringService
from encryptedTrafficIDS.models.architectures.architectureService.architectureService import ArchitectureService

logger = logging.getLogger(__name__)


@dataclass
class InferencePipelineConfig:
    """Configuration for inference pipeline."""
    
    # Model configuration
    modelPath: Union[str, Path] = None
    modelType: str = "hybrid_cnn_bilstm_attention"
    
    # Data configuration
    dataPath: Optional[Union[str, Path]] = None
    dataType: Optional[str] = None  # 'csv', 'arff', 'pcap', or None for auto-detect
    
    # Processing configuration
    batchSize: int = 64
    device: str = "auto"  # 'auto', 'cuda', 'cpu'
    
    # Feature configuration
    featureConfig: Optional[Dict[str, Any]] = None
    selectedFeatures: Optional[List[str]] = None
    
    # Output configuration
    outputPath: Optional[Union[str, Path]] = None
    outputFormat: str = "json"  # 'json', 'csv', 'both'
    includeConfidence: bool = True
    confidenceThreshold: float = 0.5
    
    # Misc
    verbose: bool = True


@dataclass
class InferencePipelineResult:
    """Result of inference pipeline execution."""
    
    success: bool
    message: str
    
    # Input information
    numSamples: Optional[int] = None
    dataShape: Optional[Tuple[int, int]] = None
    
    # Predictions
    predictions: Optional[np.ndarray] = None
    confidences: Optional[np.ndarray] = None
    predictedLabels: Optional[List[str]] = None
    
    # Performance
    inferenceTime: Optional[float] = None
    samplesPerSecond: Optional[float] = None
    
    # Output paths
    outputPath: Optional[Path] = None
    
    # Errors
    errors: List[str] = field(default_factory=list)
    
    def toDict(self) -> Dict[str, Any]:
        """Convert result to dictionary."""
        return {
            "success": self.success,
            "message": self.message,
            "num_samples": self.numSamples,
            "data_shape": self.dataShape,
            "inference_time": self.inferenceTime,
            "samples_per_second": self.samplesPerSecond,
            "output_path": str(self.outputPath) if self.outputPath else None,
            "errors": self.errors
        }


class InferencePipeline:
    """
    Inference Pipeline Orchestrator
    
    Coordinates the inference workflow:
    1. Load trained model
    2. Load and preprocess input data
    3. Extract features (if needed)
    4. Run inference (batch or real-time)
    5. Post-process and save predictions
    
    Example:
        >>> config = InferencePipelineConfig(
        ...     modelPath="outputs/models/best_model.pth",
        ...     dataPath="data/test.csv",
        ...     outputPath="outputs/predictions.json"
        ... )
        >>> pipeline = InferencePipeline(config)
        >>> result = pipeline.run()
    """
    
    def __init__(self, config: InferencePipelineConfig):
        """
        Initialize inference pipeline.
        
        Args:
            config: Pipeline configuration
        """
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Initialize services
        self.loaderService = LoaderService()
        self.preprocessingService = PreprocessingService()
        self.featureService = FeatureEngineeringService()
        self.architectureService = ArchitectureService()
        
        # State
        self.model = None
        self.device = None
        self.data = None
        
        # Results
        self.result = InferencePipelineResult(success=False, message="Not started")
        
        self.logger.info("InferencePipeline initialized")
    
    def run(self) -> InferencePipelineResult:
        """
        Execute complete inference pipeline.
        
        Returns:
            InferencePipelineResult with predictions and metadata
        """
        startTime = datetime.now()
        
        try:
            self.logger.info("=" * 80)
            self.logger.info("STARTING INFERENCE PIPELINE")
            self.logger.info("=" * 80)
            
            # Phase 1: Load Model
            self.logger.info("\n🧠 PHASE 1: Loading Model")
            if not self._loadModel():
                return self.result
            
            # Phase 2: Load & Preprocess Data
            self.logger.info("\n📥 PHASE 2: Loading & Preprocessing Data")
            if not self._loadAndPreprocessData():
                return self.result
            
            # Phase 3: Feature Engineering
            self.logger.info("\n🎯 PHASE 3: Feature Engineering")
            if not self._engineerFeatures():
                return self.result
            
            # Phase 4: Run Inference
            self.logger.info("\n🔮 PHASE 4: Running Inference")
            if not self._runInference():
                return self.result
            
            # Calculate performance metrics before saving summary
            endTime = datetime.now()
            self.result.inferenceTime = (endTime - startTime).total_seconds()
            self.result.samplesPerSecond = self.result.numSamples / self.result.inferenceTime if self.result.inferenceTime > 0 else 0
            
            # Phase 5: Save Predictions
            self.logger.info("\n💾 PHASE 5: Saving Predictions")
            if not self._savePredictions():
                return self.result
            
            self.result.success = True
            self.result.message = "Inference pipeline completed successfully"
            
            self.logger.info("\n" + "=" * 80)
            self.logger.info("✅ INFERENCE PIPELINE COMPLETED SUCCESSFULLY")
            self.logger.info(f"   Total time: {self.result.inferenceTime:.2f}s")
            self.logger.info(f"   Throughput: {self.result.samplesPerSecond:.2f} samples/s")
            self.logger.info("=" * 80)
            
        except Exception as e:
            self.logger.error(f"Pipeline failed: {e}", exc_info=True)
            self.result.success = False
            self.result.message = f"Pipeline failed: {str(e)}"
            self.result.errors.append(str(e))
        
        return self.result
    
    def _loadModel(self) -> bool:
        """Load trained model."""
        try:
            modelPath = Path(self.config.modelPath)
            
            if not modelPath.exists():
                self.result.message = f"Model file not found: {modelPath}"
                self.result.errors.append(self.result.message)
                return False
            
            self.logger.info(f"Loading model from: {modelPath}")
            
            # Determine device
            if self.config.device == "auto":
                self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            else:
                self.device = torch.device(self.config.device)
            
            # Load model checkpoint
            checkpoint = torch.load(modelPath, map_location=self.device)
            
            # Build model architecture based on config
            if isinstance(checkpoint, dict) and 'model_config' in checkpoint:
                modelConfig = dict(checkpoint['model_config'])
            else:
                modelConfig = {}
            
            modelTypeMap = {
                "hybrid_cnn_bilstm_attention": "cnn_bilstm_attention",
            }
            rawType = modelConfig.pop("modelType", self.config.modelType)
            mappedType = modelTypeMap.get(rawType, rawType)
            modelConfig.setdefault("inputDim", 1)
            modelConfig.setdefault("outputDim", 2)
            
            # Get model instance from architecture service
            model_wrapper = self.architectureService.create(
                mappedType,
                **modelConfig
            )
            self.model = model_wrapper.getModel()
            
            # Load weights
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'])
            else:
                self.model.load_state_dict(checkpoint)
            
            # Move to device and set to eval mode
            self.model = self.model.to(self.device)
            self.model.eval()
            
            self.logger.info(f"✓ Model loaded successfully on {self.device}")
            
            return True
            
        except Exception as e:
            self.logger.error(f"Model loading error: {e}", exc_info=True)
            self.result.errors.append(str(e))
            return False
    
    def _loadAndPreprocessData(self) -> bool:
        """Load and preprocess input data."""
        try:
            # Load data
            self.logger.info(f"Loading data from: {self.config.dataPath}")
            loaderResult = self.loaderService.load(
                source=self.config.dataPath,
                loaderType=self.config.dataType
            )
            
            if loaderResult.data is None or (hasattr(loaderResult, 'errors') and loaderResult.errors):
                errors = getattr(loaderResult, 'errors', []) or ["Unknown loading error"]
                self.result.message = f"Data loading failed: {errors}"
                self.result.errors.extend(errors)
                return False
            
            self.data = loaderResult.data
            self.result.numSamples = len(self.data)
            self.logger.info(f"✓ Loaded data: {self.data.shape}")
            
            # Preprocess data
            self.logger.info("Preprocessing data...")
            preprocessResult = self.preprocessingService.preprocessData(self.data)
            
            if not preprocessResult.success:
                self.result.message = f"Preprocessing failed: {preprocessResult.errors}"
                self.result.errors.extend(preprocessResult.errors)
                return False
            
            self.data = preprocessResult.data
            self.result.dataShape = self.data.shape
            self.logger.info(f"✓ Preprocessed data: {self.data.shape}")
            
            return True
            
        except Exception as e:
            self.logger.error(f"Data loading/preprocessing error: {e}", exc_info=True)
            self.result.errors.append(str(e))
            return False
    
    def _engineerFeatures(self) -> bool:
        """Extract and select features."""
        try:
            # Extract features
            self.logger.info("Extracting features...")
            self.data = self.featureService.extractFeatures(self.data)
            self.logger.info(f"✓ Extracted features: {self.data.shape[1]} features")
            
            # Apply feature selection if specified
            if self.config.selectedFeatures:
                self.logger.info("Applying feature selection...")
                # Keep only selected features
                availableFeatures = [f for f in self.config.selectedFeatures if f in self.data.columns]
                self.data = self.data[availableFeatures]
                self.logger.info(f"✓ Selected {len(availableFeatures)} features")
            
            return True
            
        except Exception as e:
            self.logger.error(f"Feature engineering error: {e}", exc_info=True)
            self.result.errors.append(str(e))
            return False
    
    def _runInference(self) -> bool:
        """Run model inference."""
        try:
            self.logger.info(f"Running inference on {len(self.data)} samples...")
            
            # Convert data to numpy array (drop label if present, expand 2D -> 3D sequence)
            featureDF = self.data.drop(columns=['label']) if 'label' in self.data.columns else self.data
            X = featureDF.values.astype(np.float32)
            if X.ndim == 2:
                X = np.expand_dims(X, axis=2)
            
            # Create data loader for batch processing
            dataset = torch.utils.data.TensorDataset(
                torch.FloatTensor(X)
            )
            dataLoader = torch.utils.data.DataLoader(
                dataset,
                batch_size=self.config.batchSize,
                shuffle=False
            )
            
            # Run inference
            allPredictions = []
            allConfidences = []
            
            with torch.no_grad():
                for batch in dataLoader:
                    batchData = batch[0].to(self.device)
                    
                    # Forward pass
                    outputs = self.model(batchData)
                    
                    # Get predictions and confidences
                    if isinstance(outputs, tuple):
                        # Model returns (logits, additional_outputs)
                        outputs = outputs[0]
                    
                    # Apply softmax to get probabilities
                    probs = torch.softmax(outputs, dim=1)
                    confidences, predictions = torch.max(probs, dim=1)
                    
                    allPredictions.append(predictions.cpu().numpy())
                    allConfidences.append(confidences.cpu().numpy())
            
            # Concatenate results
            self.result.predictions = np.concatenate(allPredictions)
            self.result.confidences = np.concatenate(allConfidences)
            
            self.logger.info(f"✓ Inference completed: {len(self.result.predictions)} predictions")
            
            # Filter by confidence threshold if specified
            if self.config.confidenceThreshold > 0:
                lowConfMask = self.result.confidences < self.config.confidenceThreshold
                numLowConf = np.sum(lowConfMask)
                if numLowConf > 0:
                    self.logger.warning(f"⚠ {numLowConf} predictions below confidence threshold ({self.config.confidenceThreshold})")
            
            return True
            
        except Exception as e:
            self.logger.error(f"Inference error: {e}", exc_info=True)
            self.result.errors.append(str(e))
            return False
    
    def _savePredictions(self) -> bool:
        """Save predictions to file."""
        try:
            if not self.config.outputPath:
                self.logger.warning("No output path specified, skipping save")
                return True
            
            outputPath = Path(self.config.outputPath)
            outputPath.parent.mkdir(parents=True, exist_ok=True)
            
            # Prepare results DataFrame
            resultsDF = pd.DataFrame({
                'prediction': self.result.predictions,
                'confidence': self.result.confidences
            })
            
            # Add original data if desired
            if len(resultsDF) == len(self.data):
                resultsDF = pd.concat([self.data.reset_index (drop=True), resultsDF], axis=1)
            
            # Save based on format
            if self.config.outputFormat in ['json', 'both']:
                jsonPath = outputPath.with_suffix('.json')
                resultsDF.to_json(jsonPath, orient='records', indent=2)
                self.logger.info(f"✓ Saved predictions (JSON): {jsonPath}")
                self.result.outputPath = jsonPath
            
            if self.config.outputFormat in ['csv', 'both']:
                csvPath = outputPath.with_suffix('.csv')
                resultsDF.to_csv(csvPath, index=False)
                self.logger.info(f"✓ Saved predictions (CSV): {csvPath}")
                if not self.result.outputPath:
                    self.result.outputPath = csvPath
            
            # Save summary statistics
            summaryPath = outputPath.parent / "inference_summary.json"
            summary = {
                "num_samples": int(self.result.numSamples),
                "inference_time": self.result.inferenceTime,
                "samples_per_second": self.result.samplesPerSecond,
                "prediction_distribution": {
                    int(k): int(v) for k, v in 
                    pd.Series(self.result.predictions).value_counts().items()
                },
                "confidence_stats": {
                    "mean": float(np.mean(self.result.confidences)),
                    "std": float(np.std(self.result.confidences)),
                    "min": float(np.min(self.result.confidences)),
                    "max": float(np.max(self.result.confidences))
                }
            }
            
            with open(summaryPath, 'w') as f:
                json.dump(summary, f, indent=2)
            self.logger.info(f"✓ Saved summary: {summaryPath}")
            
            return True
            
        except Exception as e:
            self.logger.error(f"Save predictions error: {e}", exc_info=True)
            self.result.errors.append(str(e))
            return False
    
    def predictSingle(self, data: Union[pd.DataFrame, np.ndarray, Dict[str, Any]]) -> Dict[str, Any]:
        """
        Run inference on a single sample.
        
        Args:
            data: Single data sample
            
        Returns:
            Dictionary with prediction and confidence
        """
        try:
            # Convert to DataFrame if needed
            if isinstance(data, dict):
                data = pd.DataFrame([data])
            elif isinstance(data, np.ndarray):
                data = pd.DataFrame(data.reshape(1, -1))
            
            # Process through pipeline
            data = self.preprocessingService.preprocessData(data).data
            data = self.featureService.extractFeatures(data)
            
            if self.config.selectedFeatures:
                availableFeatures = [f for f in self.config.selectedFeatures if f in data.columns]
                data = data[availableFeatures]
            elif 'label' in data.columns:
                data = data.drop(columns=['label'])
            
            # Convert to tensor (expand 2D -> 3D sequence)
            X_np = data.values.astype(np.float32)
            if X_np.ndim == 2:
                X_np = np.expand_dims(X_np, axis=2)
            X = torch.FloatTensor(X_np).to(self.device)
            
            # Run inference
            with torch.no_grad():
                outputs = self.model(X)
                if isinstance(outputs, tuple):
                    outputs = outputs[0]
                
                probs = torch.softmax(outputs, dim=1)
                confidence, prediction = torch.max(probs, dim=1)
            
            return {
                "prediction": int(prediction.cpu().item()),
                "confidence": float(confidence.cpu().item()),
                "probabilities": probs.cpu().numpy().tolist()[0]
            }
            
        except Exception as e:
            self.logger.error(f"Single prediction error: {e}", exc_info=True)
            return {
                "error": str(e)
            }
