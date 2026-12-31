"""
Data Validator Module
=====================
Validates data quality, schema, and integrity.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Set, Tuple, Union
import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from enum import Enum


class ValidationSeverity(Enum):
    """Severity levels for validation issues."""
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


@dataclass
class ValidationIssue:
    """Represents a single validation issue."""
    
    code: str
    message: str
    severity: ValidationSeverity
    column: Optional[str] = None
    details: Optional[Dict[str, Any]] = None


@dataclass
class ValidationResult:
    """Result of validation operation."""
    
    isValid: bool
    issues: List[ValidationIssue] = field(default_factory=list)
    summary: Dict[str, Any] = field(default_factory=dict)
    
    def hasErrors(self) -> bool:
        """Check if there are error or critical issues."""
        return any(
            i.severity in (ValidationSeverity.ERROR, ValidationSeverity.CRITICAL)
            for i in self.issues
        )
    
    def hasWarnings(self) -> bool:
        """Check if there are warning issues."""
        return any(i.severity == ValidationSeverity.WARNING for i in self.issues)
    
    def getIssuesByColumn(self, column: str) -> List[ValidationIssue]:
        """Get issues for specific column."""
        return [i for i in self.issues if i.column == column]
    
    def getIssuesBySeverity(self, severity: ValidationSeverity) -> List[ValidationIssue]:
        """Get issues by severity."""
        return [i for i in self.issues if i.severity == severity]


@dataclass
class SchemaDefinition:
    """Defines expected schema for data."""
    
    columns: Dict[str, str] = field(default_factory=dict)  # column -> dtype
    requiredColumns: List[str] = field(default_factory=list)
    optionalColumns: List[str] = field(default_factory=list)
    targetColumn: Optional[str] = None
    expectedClasses: Optional[List[Any]] = None


class BaseValidator(ABC):
    """Abstract base class for validators."""
    
    @abstractmethod
    def validate(self, data: pd.DataFrame) -> ValidationResult:
        """Validate data."""
        pass
    
    @abstractmethod
    def getName(self) -> str:
        """Get validator name."""
        pass


class SchemaValidator(BaseValidator):
    """
    Validates data schema.
    
    Checks column presence, types, and structure.
    """
    
    def __init__(self, schema: SchemaDefinition):
        """
        Initialize schema validator.
        
        Args:
            schema: Expected schema definition
        """
        self.schema = schema
        
    def validate(self, data: pd.DataFrame) -> ValidationResult:
        """
        Validate data against schema.
        
        Args:
            data: Input DataFrame
            
        Returns:
            Validation result
        """
        issues: List[ValidationIssue] = []
        
        # Check required columns
        for col in self.schema.requiredColumns:
            if col not in data.columns:
                issues.append(ValidationIssue(
                    code="MISSING_REQUIRED_COLUMN",
                    message=f"Required column '{col}' is missing",
                    severity=ValidationSeverity.ERROR,
                    column=col
                ))
                
        # Check column types
        for col, expectedType in self.schema.columns.items():
            if col in data.columns:
                actualType = str(data[col].dtype)
                if not self._typeMatches(actualType, expectedType):
                    issues.append(ValidationIssue(
                        code="TYPE_MISMATCH",
                        message=f"Column '{col}' has type '{actualType}', expected '{expectedType}'",
                        severity=ValidationSeverity.WARNING,
                        column=col,
                        details={"expected": expectedType, "actual": actualType}
                    ))
                    
        # Check for extra columns
        expectedColumns = set(self.schema.columns.keys()) | set(self.schema.requiredColumns) | set(self.schema.optionalColumns)
        extraColumns = set(data.columns) - expectedColumns
        
        if extraColumns and expectedColumns:
            issues.append(ValidationIssue(
                code="EXTRA_COLUMNS",
                message=f"Unexpected columns found: {extraColumns}",
                severity=ValidationSeverity.INFO,
                details={"extra_columns": list(extraColumns)}
            ))
            
        # Check target column
        if self.schema.targetColumn:
            if self.schema.targetColumn not in data.columns:
                issues.append(ValidationIssue(
                    code="MISSING_TARGET",
                    message=f"Target column '{self.schema.targetColumn}' is missing",
                    severity=ValidationSeverity.ERROR,
                    column=self.schema.targetColumn
                ))
            elif self.schema.expectedClasses:
                actualClasses = set(data[self.schema.targetColumn].unique())
                unexpectedClasses = actualClasses - set(self.schema.expectedClasses)
                if unexpectedClasses:
                    issues.append(ValidationIssue(
                        code="UNEXPECTED_CLASSES",
                        message=f"Unexpected classes in target: {unexpectedClasses}",
                        severity=ValidationSeverity.WARNING,
                        column=self.schema.targetColumn,
                        details={"unexpected": list(unexpectedClasses)}
                    ))
                    
        isValid = not any(i.severity == ValidationSeverity.ERROR for i in issues)
        
        return ValidationResult(
            isValid=isValid,
            issues=issues,
            summary={
                "nColumns": len(data.columns),
                "nRows": len(data),
                "requiredColumnsPresent": len(self.schema.requiredColumns) - 
                    len([i for i in issues if i.code == "MISSING_REQUIRED_COLUMN"])
            }
        )
    
    def _typeMatches(self, actual: str, expected: str) -> bool:
        """Check if actual type matches expected."""
        # Simplified type matching
        typeMapping = {
            "numeric": ["int", "float", "Int", "Float"],
            "int": ["int", "Int"],
            "float": ["float", "Float"],
            "string": ["object", "str", "string"],
            "category": ["category", "object"],
            "bool": ["bool", "boolean"],
            "datetime": ["datetime"]
        }
        
        if expected in typeMapping:
            return any(t in actual for t in typeMapping[expected])
        return expected in actual
    
    def getName(self) -> str:
        return "SchemaValidator"


class DataQualityValidator(BaseValidator):
    """
    Validates data quality.
    
    Checks for missing values, outliers, consistency, etc.
    """
    
    def __init__(
        self,
        maxMissingRatio: float = 0.3,
        maxDuplicateRatio: float = 0.1,
        checkOutliers: bool = True,
        outlierThreshold: float = 3.0
    ):
        """
        Initialize data quality validator.
        
        Args:
            maxMissingRatio: Maximum allowed ratio of missing values per column
            maxDuplicateRatio: Maximum allowed ratio of duplicate rows
            checkOutliers: Whether to check for outliers
            outlierThreshold: Z-score threshold for outliers
        """
        self.maxMissingRatio = maxMissingRatio
        self.maxDuplicateRatio = maxDuplicateRatio
        self.checkOutliers = checkOutliers
        self.outlierThreshold = outlierThreshold
        
    def validate(self, data: pd.DataFrame) -> ValidationResult:
        """
        Validate data quality.
        
        Args:
            data: Input DataFrame
            
        Returns:
            Validation result
        """
        issues: List[ValidationIssue] = []
        nRows = len(data)
        
        # Check empty data
        if nRows == 0:
            issues.append(ValidationIssue(
                code="EMPTY_DATA",
                message="Dataset is empty",
                severity=ValidationSeverity.CRITICAL
            ))
            return ValidationResult(isValid=False, issues=issues)
            
        # Check missing values
        for col in data.columns:
            missingRatio = data[col].isna().sum() / nRows
            if missingRatio > self.maxMissingRatio:
                issues.append(ValidationIssue(
                    code="HIGH_MISSING_RATIO",
                    message=f"Column '{col}' has {missingRatio:.2%} missing values",
                    severity=ValidationSeverity.WARNING,
                    column=col,
                    details={"missing_ratio": missingRatio}
                ))
            elif missingRatio == 1.0:
                issues.append(ValidationIssue(
                    code="ALL_MISSING",
                    message=f"Column '{col}' has all missing values",
                    severity=ValidationSeverity.ERROR,
                    column=col
                ))
                
        # Check duplicates
        duplicateRatio = data.duplicated().sum() / nRows
        if duplicateRatio > self.maxDuplicateRatio:
            issues.append(ValidationIssue(
                code="HIGH_DUPLICATE_RATIO",
                message=f"Dataset has {duplicateRatio:.2%} duplicate rows",
                severity=ValidationSeverity.WARNING,
                details={"duplicate_ratio": duplicateRatio}
            ))
            
        # Check for infinite values
        numericCols = data.select_dtypes(include=[np.number]).columns
        for col in numericCols:
            infCount = np.isinf(data[col]).sum()
            if infCount > 0:
                issues.append(ValidationIssue(
                    code="INFINITE_VALUES",
                    message=f"Column '{col}' has {infCount} infinite values",
                    severity=ValidationSeverity.WARNING,
                    column=col,
                    details={"infinite_count": int(infCount)}
                ))
                
        # Check for outliers
        if self.checkOutliers:
            for col in numericCols:
                colData = data[col].dropna()
                if len(colData) > 0:
                    mean = colData.mean()
                    std = colData.std()
                    if std > 0:
                        zScores = np.abs((colData - mean) / std)
                        outlierRatio = (zScores > self.outlierThreshold).sum() / len(colData)
                        if outlierRatio > 0.05:  # More than 5% outliers
                            issues.append(ValidationIssue(
                                code="HIGH_OUTLIER_RATIO",
                                message=f"Column '{col}' has {outlierRatio:.2%} outliers",
                                severity=ValidationSeverity.INFO,
                                column=col,
                                details={"outlier_ratio": outlierRatio}
                            ))
                            
        # Check for constant columns
        for col in data.columns:
            if data[col].nunique() == 1:
                issues.append(ValidationIssue(
                    code="CONSTANT_COLUMN",
                    message=f"Column '{col}' has constant value",
                    severity=ValidationSeverity.WARNING,
                    column=col
                ))
                
        isValid = not any(
            i.severity in (ValidationSeverity.ERROR, ValidationSeverity.CRITICAL)
            for i in issues
        )
        
        return ValidationResult(
            isValid=isValid,
            issues=issues,
            summary={
                "nRows": nRows,
                "nColumns": len(data.columns),
                "totalMissing": data.isna().sum().sum(),
                "nDuplicates": data.duplicated().sum()
            }
        )
    
    def getName(self) -> str:
        return "DataQualityValidator"


class StatisticalValidator(BaseValidator):
    """
    Validates data using statistical tests.
    
    Checks for distribution anomalies, correlations, etc.
    """
    
    def __init__(
        self,
        correlationThreshold: float = 0.95,
        varianceThreshold: float = 0.01
    ):
        """
        Initialize statistical validator.
        
        Args:
            correlationThreshold: Threshold for high correlation warning
            varianceThreshold: Minimum variance threshold
        """
        self.correlationThreshold = correlationThreshold
        self.varianceThreshold = varianceThreshold
        
    def validate(self, data: pd.DataFrame) -> ValidationResult:
        """
        Validate data statistically.
        
        Args:
            data: Input DataFrame
            
        Returns:
            Validation result
        """
        issues: List[ValidationIssue] = []
        
        numericData = data.select_dtypes(include=[np.number])
        
        if numericData.empty:
            return ValidationResult(
                isValid=True,
                issues=[ValidationIssue(
                    code="NO_NUMERIC_DATA",
                    message="No numeric columns to validate",
                    severity=ValidationSeverity.INFO
                )]
            )
            
        # Check variance
        for col in numericData.columns:
            variance = numericData[col].var()
            if variance < self.varianceThreshold:
                issues.append(ValidationIssue(
                    code="LOW_VARIANCE",
                    message=f"Column '{col}' has very low variance: {variance:.6f}",
                    severity=ValidationSeverity.WARNING,
                    column=col,
                    details={"variance": variance}
                ))
                
        # Check for high correlations
        if len(numericData.columns) > 1:
            try:
                corrMatrix = numericData.corr()
                
                for i, col1 in enumerate(corrMatrix.columns):
                    for col2 in corrMatrix.columns[i+1:]:
                        corr = abs(corrMatrix.loc[col1, col2])
                        if corr > self.correlationThreshold:
                            issues.append(ValidationIssue(
                                code="HIGH_CORRELATION",
                                message=f"Columns '{col1}' and '{col2}' are highly correlated ({corr:.3f})",
                                severity=ValidationSeverity.INFO,
                                details={
                                    "column1": col1,
                                    "column2": col2,
                                    "correlation": corr
                                }
                            ))
            except Exception:
                pass  # Skip correlation check if it fails
                
        return ValidationResult(
            isValid=True,
            issues=issues,
            summary={
                "nNumericColumns": len(numericData.columns),
                "avgVariance": numericData.var().mean()
            }
        )
    
    def getName(self) -> str:
        return "StatisticalValidator"


class DataValidator:
    """
    Main validator orchestrator.
    
    Combines multiple validators for comprehensive data validation.
    """
    
    def __init__(
        self,
        schema: Optional[SchemaDefinition] = None,
        qualityConfig: Optional[Dict[str, Any]] = None,
        statisticalConfig: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize data validator.
        
        Args:
            schema: Optional schema definition
            qualityConfig: Quality validator configuration
            statisticalConfig: Statistical validator configuration
        """
        self._validators: List[BaseValidator] = []
        
        if schema:
            self._validators.append(SchemaValidator(schema))
            
        qualityConfig = qualityConfig or {}
        self._validators.append(DataQualityValidator(**qualityConfig))
        
        statisticalConfig = statisticalConfig or {}
        self._validators.append(StatisticalValidator(**statisticalConfig))
        
    def validate(self, data: pd.DataFrame) -> ValidationResult:
        """
        Run all validators on data.
        
        Args:
            data: Input DataFrame
            
        Returns:
            Combined validation result
        """
        allIssues: List[ValidationIssue] = []
        isValid = True
        combinedSummary: Dict[str, Any] = {}
        
        for validator in self._validators:
            result = validator.validate(data)
            allIssues.extend(result.issues)
            isValid = isValid and result.isValid
            combinedSummary[validator.getName()] = result.summary
            
        return ValidationResult(
            isValid=isValid,
            issues=allIssues,
            summary=combinedSummary
        )
    
    def addValidator(self, validator: BaseValidator) -> None:
        """Add custom validator."""
        self._validators.append(validator)
        
    def quickValidate(self, data: pd.DataFrame) -> bool:
        """
        Quick validation returning only pass/fail.
        
        Args:
            data: Input DataFrame
            
        Returns:
            True if valid, False otherwise
        """
        return self.validate(data).isValid
    
    def getReport(self, data: pd.DataFrame) -> str:
        """
        Generate validation report.
        
        Args:
            data: Input DataFrame
            
        Returns:
            Formatted report string
        """
        result = self.validate(data)
        
        lines = [
            "=" * 60,
            "DATA VALIDATION REPORT",
            "=" * 60,
            f"\nOverall Status: {'PASS' if result.isValid else 'FAIL'}",
            f"Total Issues: {len(result.issues)}",
            ""
        ]
        
        # Group issues by severity
        for severity in ValidationSeverity:
            severityIssues = result.getIssuesBySeverity(severity)
            if severityIssues:
                lines.append(f"\n{severity.value.upper()} ({len(severityIssues)}):")
                for issue in severityIssues:
                    colInfo = f" [{issue.column}]" if issue.column else ""
                    lines.append(f"  - {issue.code}{colInfo}: {issue.message}")
                    
        lines.extend([
            "",
            "=" * 60,
            "Summary:",
            str(result.summary)
        ])
        
        return "\n".join(lines)
