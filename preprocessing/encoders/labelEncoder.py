"""
Label Encoder
Encodes categorical variables as numerical labels
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional, List
import logging

logger = logging.getLogger(__name__)


class LabelEncoder:
    """
    Label encoder for categorical variables
    Enterprise-level with fit/transform pattern
    """
    
    def __init__(
        self,
        columns: Optional[List[str]] = None,
        handleUnknown: str = 'error'
    ):
        """
        Initialize label encoder
        
        Args:
            columns: List of columns to encode, None for all categorical
            handleUnknown: How to handle unknown categories during transform
                          'error': raise error (default)
                          'unknown': assign a special code (-1)
        """
        self.columns = columns
        self.handleUnknown = handleUnknown
        
        self.labelMappings: Dict[str, Dict] = {}  # col -> {value: code}
        self.inverseMappings: Dict[str, Dict] = {}  # col -> {code: value}
        self.isFitted = False
        
        logger.debug("LabelEncoder initialized")
    
    def fit(self, data: pd.DataFrame) -> 'LabelEncoder':
        """
        Fit encoder by creating label mappings
        
        Args:
            data: Input DataFrame
            
        Returns:
            Self for method chaining
        """
        # Select columns to encode
        if self.columns is None:
            categoricalCols = data.select_dtypes(
                include=['object', 'category']
            ).columns.tolist()
        else:
            categoricalCols = [col for col in self.columns if col in data.columns]
        
        logger.info(f"Fitting label encoder on {len(categoricalCols)} columns")
        
        # Create mappings for each column
        for col in categoricalCols:
            uniqueValues = data[col].dropna().unique()
            
            # Create label mapping (value -> code)
            labelMapping = {value: idx for idx, value in enumerate(sorted(uniqueValues))}
            self.labelMappings[col] = labelMapping
            
            # Create inverse mapping (code -> value)
            self.inverseMappings[col] = {idx: value for value, idx in labelMapping.items()}
            
            logger.debug(
                f"Column '{col}': {len(uniqueValues)} unique values encoded"
            )
        
        self.isFitted = True
        logger.info(f"Label encoder fitted for {len(self.labelMappings)} columns")
        
        return self
    
    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Transform data by encoding categorical values
        
        Args:
            data: Input DataFrame
            
        Returns:
            DataFrame with encoded values
        """
        if not self.isFitted:
            raise ValueError("Encoder not fitted yet. Call fit() first.")
        
        dataTransformed = data.copy()
        
        logger.info("Transforming data with label encoder")
        
        for col, labelMapping in self.labelMappings.items():
            if col in dataTransformed.columns:
                if self.handleUnknown == 'error':
                    # Check for unknown values
                    unknownValues = set(dataTransformed[col].dropna().unique()) - set(labelMapping.keys())
                    if unknownValues:
                        raise ValueError(
                            f"Unknown categories in column '{col}': {unknownValues}"
                        )
                    
                    # Map values to codes
                    dataTransformed[col] = dataTransformed[col].map(labelMapping)
                
                elif self.handleUnknown == 'unknown':
                    # Map known values, unknown -> -1
                    dataTransformed[col] = dataTransformed[col].map(labelMapping).fillna(-1).astype(int)
                
                logger.debug(f"Encoded column '{col}'")
        
        logger.info(f"Encoded {len(self.labelMappings)} columns")
        
        return dataTransformed
    
    def fitTransform(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Fit and transform in one step
        
        Args:
            data: Input DataFrame
            
        Returns:
            Transformed DataFrame
        """
        return self.fit(data).transform(data)
    
    def inverseTransform(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Inverse transform encoded data back to original categories
        
        Args:
            data: Encoded DataFrame
            
        Returns:
            Data with original categorical values
        """
        if not self.isFitted:
            raise ValueError("Encoder not fitted yet. Call fit() first.")
        
        dataInverse = data.copy()
        
        logger.info("Inverse transforming data")
        
        for col, inverseMapping in self.inverseMappings.items():
            if col in dataInverse.columns:
                # Map codes back to values
                dataInverse[col] = dataInverse[col].map(inverseMapping)
                logger.debug(f"Inverse encoded column '{col}'")
        
        return dataInverse
    
    def getLabelMappings(self) -> Dict[str, Dict]:
        """
        Get fitted label mappings
        
        Returns:
            Dictionary of column: {value: code}
        """
        if not self.isFitted:
            raise ValueError("Encoder not fitted yet. Call fit() first.")
        
        return self.labelMappings.copy()
    
    def getNumClasses(self, column: str) -> int:
        """
        Get number of classes for a column
        
        Args:
            column: Column name
            
        Returns:
            Number of unique classes
        """
        if not self.isFitted:
            raise ValueError("Encoder not fitted yet. Call fit() first.")
        
        if column not in self.labelMappings:
            raise ValueError(f"Column '{column}' not found in fitted encoder")
        
        return len(self.labelMappings[column])
