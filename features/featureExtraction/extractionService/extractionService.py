"""
Feature Extraction Service Module
==================================
Orchestrates feature extraction with factory pattern and CLI.
"""

from typing import Any, Dict, List, Optional, Type
import pandas as pd
import numpy as np
from dataclasses import dataclass, field
import time

from ..baseExtractor.baseExtractor import BaseExtractor, ExtractionConfig, ExtractionResult
from ..statisticalExtractor.statisticalExtractor import StatisticalExtractor, FlowStatisticalExtractor, DistributionExtractor
from ..temporalExtractor.temporalExtractor import TemporalExtractor, InterArrivalTimeExtractor, BurstExtractor, SessionExtractor
from ..payloadExtractor.payloadExtractor import PayloadExtractor, EntropyExtractor, TLSFingerprintExtractor, DNSExtractor
from ..flowExtractor.flowExtractor import FlowExtractor, BidirectionalFlowExtractor, TCPFlagsExtractor, ConnectionStateExtractor


@dataclass
class ExtractionPipelineConfig:
    """Configuration for extraction pipeline."""
    
    extractors: List[str] = field(default_factory=list)
    keepOriginal: bool = True
    verbose: bool = True
    columnMappings: Dict[str, str] = field(default_factory=dict)


class ExtractorFactory:
    """
    Factory for creating extractor instances.
    
    Provides centralized creation of feature extractors.
    """
    
    _extractorRegistry: Dict[str, Type[BaseExtractor]] = {
        "statistical": StatisticalExtractor,
        "flow_statistical": FlowStatisticalExtractor,
        "distribution": DistributionExtractor,
        "temporal": TemporalExtractor,
        "iat": InterArrivalTimeExtractor,
        "burst": BurstExtractor,
        "session": SessionExtractor,
        "payload": PayloadExtractor,
        "entropy": EntropyExtractor,
        "tls": TLSFingerprintExtractor,
        "dns": DNSExtractor,
        "flow": FlowExtractor,
        "bidirectional": BidirectionalFlowExtractor,
        "tcp_flags": TCPFlagsExtractor,
        "connection_state": ConnectionStateExtractor
    }
    
    @classmethod
    def create(
        cls,
        extractorType: str,
        config: Optional[ExtractionConfig] = None,
        **kwargs
    ) -> BaseExtractor:
        """
        Create extractor instance.
        
        Args:
            extractorType: Type of extractor
            config: Extraction configuration
            **kwargs: Additional extractor-specific arguments
            
        Returns:
            Extractor instance
        """
        if extractorType not in cls._extractorRegistry:
            raise ValueError(f"Unknown extractor type: {extractorType}")
            
        extractorClass = cls._extractorRegistry[extractorType]
        return extractorClass(config=config, **kwargs)
    
    @classmethod
    def getAvailableExtractors(cls) -> List[str]:
        """Get list of available extractor types."""
        return list(cls._extractorRegistry.keys())
    
    @classmethod
    def register(cls, name: str, extractorClass: Type[BaseExtractor]) -> None:
        """Register a new extractor type."""
        cls._extractorRegistry[name] = extractorClass


class ExtractionPipeline:
    """
    Feature extraction pipeline.
    
    Chains multiple extractors together.
    """
    
    def __init__(self, config: Optional[ExtractionPipelineConfig] = None):
        """
        Initialize extraction pipeline.
        
        Args:
            config: Pipeline configuration
        """
        self.config = config or ExtractionPipelineConfig()
        self._extractors: List[BaseExtractor] = []
        self._extractionResults: List[ExtractionResult] = []
        
    def addExtractor(self, extractor: BaseExtractor) -> "ExtractionPipeline":
        """
        Add extractor to pipeline.
        
        Args:
            extractor: Extractor instance
            
        Returns:
            Self for chaining
        """
        self._extractors.append(extractor)
        return self
    
    def addExtractorByType(
        self,
        extractorType: str,
        **kwargs
    ) -> "ExtractionPipeline":
        """
        Add extractor by type name.
        
        Args:
            extractorType: Type of extractor
            **kwargs: Extractor configuration
            
        Returns:
            Self for chaining
        """
        config = ExtractionConfig(
            keepOriginal=self.config.keepOriginal,
            verbose=self.config.verbose
        )
        extractor = ExtractorFactory.create(extractorType, config, **kwargs)
        self._extractors.append(extractor)
        return self
    
    def extract(self, data: pd.DataFrame) -> ExtractionResult:
        """
        Run extraction pipeline.
        
        Args:
            data: Input DataFrame
            
        Returns:
            Extraction result
        """
        startTime = time.time()
        
        if not self._extractors:
            return ExtractionResult(
                success=False,
                extractedFeatures=None,
                featureNames=[],
                nFeaturesExtracted=0,
                errors=["No extractors configured"]
            )
            
        currentData = data.copy()
        allFeatureNames: List[str] = []
        errors: List[str] = []
        
        for extractor in self._extractors:
            try:
                # Validate input
                isValid, errorMsg = extractor.validateInput(currentData)
                if not isValid:
                    if self.config.verbose:
                        print(f"[{extractor.getName()}] Skipping: {errorMsg}")
                    continue
                    
                # Extract features
                extractedData = extractor.extract(currentData)
                
                if extractedData is not None and not extractedData.empty:
                    # Merge extracted features
                    if self.config.keepOriginal:
                        # Features already merged in extractor
                        currentData = extractedData
                    else:
                        # Append new features
                        newCols = [c for c in extractedData.columns if c not in currentData.columns]
                        if newCols:
                            currentData = pd.concat([currentData, extractedData[newCols]], axis=1)
                            
                    allFeatureNames.extend(extractor.getExtractedFeatureNames())
                    
            except Exception as e:
                errorMsg = f"[{extractor.getName()}] Error: {str(e)}"
                errors.append(errorMsg)
                if self.config.verbose:
                    print(errorMsg)
                    
        extractionTime = time.time() - startTime
        
        # Get unique feature names
        uniqueFeatures = list(set(allFeatureNames))
        
        return ExtractionResult(
            success=len(errors) == 0,
            extractedFeatures=currentData,
            featureNames=uniqueFeatures,
            nFeaturesExtracted=len(uniqueFeatures),
            extractionTime=extractionTime,
            metadata={
                "extractors_used": [e.getName() for e in self._extractors],
                "original_columns": list(data.columns),
                "final_columns": list(currentData.columns)
            },
            errors=errors
        )
    
    def getExtractors(self) -> List[BaseExtractor]:
        """Get list of configured extractors."""
        return self._extractors.copy()


class InteractiveCLI:
    """
    Interactive CLI for extraction configuration.
    
    Guides user through extractor selection.
    """
    
    def __init__(self):
        self._pipelineConfig = ExtractionPipelineConfig()
        self._extractorConfigs: Dict[str, Dict] = {}
        
    def run(self) -> ExtractionPipeline:
        """
        Run interactive CLI.
        
        Returns:
            Configured extraction pipeline
        """
        print("\n" + "=" * 60)
        print("FEATURE EXTRACTION CONFIGURATION")
        print("=" * 60)
        
        # Select extractors
        self._selectExtractors()
        
        # Configure each extractor
        self._configureExtractors()
        
        # Build pipeline
        pipeline = self._buildPipeline()
        
        print("\n" + "=" * 60)
        print(f"Configured {len(pipeline.getExtractors())} extractors")
        print("=" * 60)
        
        return pipeline
    
    def _selectExtractors(self) -> None:
        """Select extractors to use."""
        available = ExtractorFactory.getAvailableExtractors()
        
        print("\nAvailable feature extractors:")
        for i, name in enumerate(available, 1):
            print(f"  {i:2}. {name}")
            
        print("\nEnter extractor numbers (comma-separated) or 'all':")
        print("Recommended for network IDS: 1,4,5,9,12,14")
        
        userInput = input("> ").strip()
        
        if not userInput:
            # Default selection for IDS
            self._pipelineConfig.extractors = [
                "statistical", "temporal", "flow", "entropy"
            ]
        elif userInput.lower() == "all":
            self._pipelineConfig.extractors = available
        else:
            indices = [int(x.strip()) - 1 for x in userInput.split(",")]
            self._pipelineConfig.extractors = [
                available[i] for i in indices if 0 <= i < len(available)
            ]
            
    def _configureExtractors(self) -> None:
        """Configure selected extractors."""
        print("\n--- Column Mappings ---")
        print("Enter column mappings for your dataset (or press Enter to skip)")
        
        # Common column name prompts
        columnPrompts = {
            "timestamp": "Timestamp column",
            "src_ip": "Source IP column",
            "dst_ip": "Destination IP column",
            "src_port": "Source port column",
            "dst_port": "Destination port column",
            "protocol": "Protocol column",
            "payload": "Payload column",
            "bytes": "Bytes column",
            "packets": "Packets column"
        }
        
        for key, prompt in columnPrompts.items():
            userInput = input(f"{prompt} [{key}]: ").strip()
            if userInput:
                self._pipelineConfig.columnMappings[key] = userInput
            else:
                self._pipelineConfig.columnMappings[key] = key
                
    def _buildPipeline(self) -> ExtractionPipeline:
        """Build extraction pipeline from configuration."""
        pipeline = ExtractionPipeline(self._pipelineConfig)
        
        mappings = self._pipelineConfig.columnMappings
        
        for extractorName in self._pipelineConfig.extractors:
            try:
                # Map common parameters based on extractor type
                kwargs = {}
                
                if extractorName in ["temporal", "iat", "burst", "session"]:
                    kwargs["timestampCol"] = mappings.get("timestamp")
                    
                if extractorName in ["flow", "bidirectional"]:
                    kwargs["srcIpCol"] = mappings.get("src_ip")
                    kwargs["dstIpCol"] = mappings.get("dst_ip")
                    kwargs["srcPortCol"] = mappings.get("src_port")
                    kwargs["dstPortCol"] = mappings.get("dst_port")
                    kwargs["protocolCol"] = mappings.get("protocol")
                    kwargs["bytesCol"] = mappings.get("bytes")
                    kwargs["packetsCol"] = mappings.get("packets")
                    
                if extractorName == "payload":
                    kwargs["payloadCol"] = mappings.get("payload", "payload")
                    
                pipeline.addExtractorByType(extractorName, **kwargs)
                
            except Exception as e:
                print(f"Warning: Could not add {extractorName}: {e}")
                
        return pipeline


class ExtractionService:
    """
    Main extraction service.
    
    Provides high-level interface for feature extraction.
    """
    
    def __init__(self, config: Optional[ExtractionPipelineConfig] = None):
        """
        Initialize extraction service.
        
        Args:
            config: Pipeline configuration
        """
        self.config = config
        self._pipeline: Optional[ExtractionPipeline] = None
        
    def extractFeatures(
        self,
        data: pd.DataFrame,
        extractors: Optional[List[str]] = None,
        **kwargs
    ) -> ExtractionResult:
        """
        Extract features using specified extractors.
        
        Args:
            data: Input data
            extractors: List of extractor types
            **kwargs: Column mappings and configurations
            
        Returns:
            Extraction result
        """
        config = ExtractionPipelineConfig(
            extractors=extractors or [],
            keepOriginal=kwargs.get("keepOriginal", True),
            verbose=kwargs.get("verbose", True)
        )
        
        pipeline = ExtractionPipeline(config)
        
        for extractorName in (extractors or []):
            # Filter kwargs for this extractor
            extractorKwargs = {k: v for k, v in kwargs.items() 
                             if k not in ["keepOriginal", "verbose"]}
            pipeline.addExtractorByType(extractorName, **extractorKwargs)
            
        return pipeline.extract(data)
    
    def extractInteractive(self, data: pd.DataFrame) -> ExtractionResult:
        """
        Run interactive extraction.
        
        Args:
            data: Input data
            
        Returns:
            Extraction result
        """
        cli = InteractiveCLI()
        pipeline = cli.run()
        return pipeline.extract(data)
    
    def createPipeline(
        self,
        extractors: Optional[List[str]] = None
    ) -> ExtractionPipeline:
        """
        Create extraction pipeline.
        
        Args:
            extractors: List of extractor types
            
        Returns:
            Extraction pipeline
        """
        config = ExtractionPipelineConfig(extractors=extractors or [])
        return ExtractionPipeline(config)
    
    @staticmethod
    def getAvailableExtractors() -> List[str]:
        """Get available extractor types."""
        return ExtractorFactory.getAvailableExtractors()
    
    @staticmethod
    def getExtractorInfo(extractorType: str) -> Dict[str, Any]:
        """Get information about an extractor."""
        try:
            extractor = ExtractorFactory.create(extractorType)
            return {
                "name": extractor.getName(),
                "required_columns": extractor.getRequiredColumns(),
                "class": type(extractor).__name__
            }
        except Exception as e:
            return {"error": str(e)}
