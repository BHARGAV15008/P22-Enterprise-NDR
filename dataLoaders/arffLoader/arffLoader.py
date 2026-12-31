"""
ARFF Loader Module
==================
Handles loading of ARFF (Attribute-Relation File Format) files.
Common format for WEKA and many IDS datasets.
"""

import time
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import pandas as pd
import numpy as np

from ..baseLoader import BaseLoader, LoaderConfig, LoaderResult


class ArffLoader(BaseLoader):
    """
    ARFF Data Loader for network traffic datasets.
    
    Supports ARFF files commonly used in machine learning research,
    particularly with WEKA and network intrusion detection datasets.
    
    Features:
        - Pure Python ARFF parsing (no scipy dependency)
        - Handles sparse ARFF format
        - Extracts attribute metadata
        - Supports nominal and numeric attributes
        
    Example:
        >>> loader = ArffLoader()
        >>> result = loader.load("path/to/traffic.arff")
        >>> print(result.numRows, result.numColumns)
    """
    
    supportedExtensions = [".arff", ".ARFF"]
    
    def __init__(self, config: Optional[LoaderConfig] = None):
        """
        Initialize ARFF loader.
        
        Args:
            config: Optional loader configuration
        """
        super().__init__(config)
        
    def load(
        self,
        source: Union[str, Path],
        encoding: Optional[str] = None,
        **kwargs
    ) -> LoaderResult:
        """
        Load data from an ARFF file.
        
        Args:
            source: Path to the ARFF file
            encoding: File encoding (auto-detected if None)
            **kwargs: Additional arguments
            
        Returns:
            LoaderResult with loaded data and metadata
            
        Raises:
            FileNotFoundError: If file doesn't exist
            ValueError: If ARFF parsing fails
        """
        startTime = time.time()
        path = Path(source)
        
        if not path.exists():
            raise FileNotFoundError(f"ARFF file not found: {source}")
            
        if not self.canHandle(path):
            raise ValueError(f"Unsupported file type: {path.suffix}")
        
        errors = []
        warnings = []
        
        try:
            # Parse ARFF file
            arffData = self._parseArff(path, encoding or self.config.encoding)
            
            # Convert to DataFrame
            data = pd.DataFrame(arffData["data"], columns=arffData["attributes"])
            
            # Convert types based on attribute definitions
            data = self._convertTypes(data, arffData["attributeTypes"])
            
            # Validate if configured
            if self.config.validateData:
                isValid, validationErrors = self.validate(data)
                if not isValid:
                    warnings.extend(validationErrors)
                    
        except Exception as e:
            self._logger.error(f"Error loading ARFF: {e}")
            raise
            
        loadTime = time.time() - startTime
        
        return LoaderResult(
            data=data,
            metadata={
                "source": str(path.absolute()),
                "relation": arffData.get("relation", ""),
                "attributes": arffData["attributes"],
                "attributeTypes": arffData["attributeTypes"],
                "comments": arffData.get("comments", [])
            },
            fileType="arff",
            numRows=len(data),
            numColumns=len(data.columns),
            columnNames=list(data.columns),
            dtypes={col: str(dtype) for col, dtype in data.dtypes.items()},
            memoryUsage=data.memory_usage(deep=True).sum() / 1024**2,
            loadTime=loadTime,
            errors=errors,
            warnings=warnings
        )
    
    def _parseArff(
        self,
        path: Path,
        encoding: str = "utf-8"
    ) -> Dict[str, Any]:
        """
        Parse ARFF file manually.
        
        Args:
            path: Path to ARFF file
            encoding: File encoding
            
        Returns:
            Dictionary with parsed ARFF data
        """
        attributes = []
        attributeTypes = {}
        data = []
        relation = ""
        comments = []
        inDataSection = False
        
        # Try different encodings
        encodings = [encoding, "utf-8", "latin-1", "iso-8859-1", "cp1252"]
        
        content = None
        for enc in encodings:
            try:
                with open(path, "r", encoding=enc) as f:
                    content = f.readlines()
                break
            except UnicodeDecodeError:
                continue
                
        if content is None:
            raise ValueError(f"Could not decode file with any supported encoding")
        
        for line in content:
            line = line.strip()
            
            # Skip empty lines
            if not line:
                continue
                
            # Comments
            if line.startswith("%"):
                comments.append(line[1:].strip())
                continue
                
            lineLower = line.lower()
            
            # Relation name
            if lineLower.startswith("@relation"):
                relation = line.split(None, 1)[1] if len(line.split()) > 1 else ""
                continue
                
            # Attribute definitions
            if lineLower.startswith("@attribute"):
                attrMatch = re.match(
                    r"@attribute\s+['\"]?([^'\"]+)['\"]?\s+(.+)",
                    line,
                    re.IGNORECASE
                )
                if attrMatch:
                    attrName = attrMatch.group(1).strip()
                    attrType = attrMatch.group(2).strip()
                    attributes.append(attrName)
                    attributeTypes[attrName] = self._parseAttributeType(attrType)
                continue
                
            # Data section marker
            if lineLower.startswith("@data"):
                inDataSection = True
                continue
                
            # Data rows
            if inDataSection and line:
                row = self._parseDataRow(line, len(attributes))
                if row:
                    data.append(row)
        
        return {
            "relation": relation,
            "attributes": attributes,
            "attributeTypes": attributeTypes,
            "data": data,
            "comments": comments
        }
    
    def _parseAttributeType(self, typeStr: str) -> Dict[str, Any]:
        """
        Parse ARFF attribute type string.
        
        Args:
            typeStr: Attribute type string from ARFF
            
        Returns:
            Dictionary with type information
        """
        typeStr = typeStr.strip()
        typeLower = typeStr.lower()
        
        if typeLower in ["numeric", "real", "integer"]:
            return {"type": "numeric", "subtype": typeLower}
            
        elif typeLower == "string":
            return {"type": "string"}
            
        elif typeLower.startswith("date"):
            dateFormat = None
            if " " in typeStr:
                dateFormat = typeStr.split(None, 1)[1].strip("'\"")
            return {"type": "date", "format": dateFormat}
            
        elif typeStr.startswith("{") and typeStr.endswith("}"):
            # Nominal attribute
            values = [v.strip().strip("'\"") for v in typeStr[1:-1].split(",")]
            return {"type": "nominal", "values": values}
            
        else:
            return {"type": "unknown", "raw": typeStr}
    
    def _parseDataRow(self, line: str, numAttributes: int) -> Optional[List[Any]]:
        """
        Parse a single data row from ARFF.
        
        Args:
            line: Data line
            numAttributes: Expected number of attributes
            
        Returns:
            List of values or None if parsing fails
        """
        # Handle sparse format
        if line.startswith("{") and line.endswith("}"):
            return self._parseSparseRow(line, numAttributes)
        
        # Standard CSV-like format
        values = []
        currentValue = ""
        inQuotes = False
        quoteChar = None
        
        for char in line:
            if char in "\"'" and not inQuotes:
                inQuotes = True
                quoteChar = char
            elif char == quoteChar and inQuotes:
                inQuotes = False
                quoteChar = None
            elif char == "," and not inQuotes:
                values.append(self._parseValue(currentValue.strip()))
                currentValue = ""
            else:
                currentValue += char
                
        # Add last value
        if currentValue:
            values.append(self._parseValue(currentValue.strip()))
            
        return values if len(values) == numAttributes else None
    
    def _parseSparseRow(self, line: str, numAttributes: int) -> List[Any]:
        """
        Parse sparse ARFF row format.
        
        Args:
            line: Sparse format line like {0 val1, 2 val2}
            numAttributes: Number of attributes
            
        Returns:
            List of values with 0/None for missing
        """
        row = [0] * numAttributes
        content = line[1:-1]  # Remove braces
        
        if not content:
            return row
            
        pairs = content.split(",")
        for pair in pairs:
            pair = pair.strip()
            if " " in pair:
                idx, value = pair.split(None, 1)
                row[int(idx)] = self._parseValue(value)
                
        return row
    
    def _parseValue(self, value: str) -> Any:
        """
        Parse a single ARFF value.
        
        Args:
            value: String value to parse
            
        Returns:
            Parsed value (number, string, or None)
        """
        value = value.strip().strip("'\"")
        
        if value == "?" or value == "":
            return None
            
        # Try numeric conversion
        try:
            if "." in value:
                return float(value)
            return int(value)
        except ValueError:
            return value
    
    def _convertTypes(
        self,
        data: pd.DataFrame,
        attributeTypes: Dict[str, Dict[str, Any]]
    ) -> pd.DataFrame:
        """
        Convert DataFrame columns to appropriate types.
        
        Args:
            data: DataFrame to convert
            attributeTypes: Attribute type definitions
            
        Returns:
            Type-converted DataFrame
        """
        for col in data.columns:
            if col not in attributeTypes:
                continue
                
            attrType = attributeTypes[col]
            
            if attrType["type"] == "numeric":
                data[col] = pd.to_numeric(data[col], errors="coerce")
                
            elif attrType["type"] == "nominal":
                data[col] = data[col].astype("category")
                
            elif attrType["type"] == "date":
                dateFormat = attrType.get("format")
                data[col] = pd.to_datetime(data[col], format=dateFormat, errors="coerce")
                
        return data
    
    def validate(self, data: pd.DataFrame) -> Tuple[bool, List[str]]:
        """
        Validate loaded ARFF data.
        
        Args:
            data: DataFrame to validate
            
        Returns:
            Tuple of (is_valid, errors)
        """
        errors = []
        
        if data.empty:
            errors.append("DataFrame is empty")
            
        # Check for high missing value percentage
        missingPct = data.isnull().sum() / len(data) * 100
        highMissing = missingPct[missingPct > 50].index.tolist()
        if highMissing:
            errors.append(f"Columns with >50% missing: {highMissing}")
            
        return len(errors) == 0, errors
    
    def getAttributes(self, source: Union[str, Path]) -> List[Dict[str, Any]]:
        """
        Get attribute definitions without loading full data.
        
        Args:
            source: Path to ARFF file
            
        Returns:
            List of attribute definitions
        """
        arffData = self._parseArff(Path(source), self.config.encoding)
        
        return [
            {"name": attr, **arffData["attributeTypes"].get(attr, {})}
            for attr in arffData["attributes"]
        ]
