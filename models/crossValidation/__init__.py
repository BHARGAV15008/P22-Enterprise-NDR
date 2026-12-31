"""
Cross-Validation Methods Registry
==================================
All cross-validation methods available for model evaluation.

Available Methods:
- KFoldCV: Standard k-fold cross-validation
- StratifiedKFoldCV: Maintains class distribution
- TimeSeriesSplitCV: Temporal ordering preserved
- LeaveOneOutCV: Leave-one-out validation (small datasets)
- GroupKFoldCV: Keeps groups together (no leakage)
- NestedCV: Hyperparameter tuning + evaluation (unbiased)

User Selection:
    from encryptedTrafficIDS.models.crossValidation import CVRegistry
    
    cv = CVRegistry.get_cv('stratified_kfold', n_splits=5)
    for train_idx, test_idx in cv.split(X, y):
        # train and evaluate
"""

# Import all CV classes
try:
    from .kFold.kFoldCV import KFoldCV
except ImportError:
    KFoldCV = None

try:
    from .stratifiedKFold.stratifiedKFoldCV import StratifiedKFoldCV
except ImportError:
    StratifiedKFoldCV = None

try:
    from .timeSeriesSplit.timeSeriesSplitCV import TimeSeriesSplitCV
except ImportError:
    TimeSeriesSplitCV = None

try:
    from .leaveOneOut.leaveOneOutCV import LeaveOneOutCV
except ImportError:
    LeaveOneOutCV = None

from .groupKFold.groupKFoldCV import GroupKFoldCV
from .nestedCV.nestedCV import NestedCV


class CVRegistry:
    """
    Registry for all cross-validation methods
    Provides factory method for user selection
    """
    
    _registry = {
        'kfold': KFoldCV,
        'k_fold': KFoldCV,
        'stratified': StratifiedKFoldCV,
        'stratified_kfold': StratifiedKFoldCV,
        'timeseries': TimeSeriesSplitCV,
        'time_series': TimeSeriesSplitCV,
        'loo': LeaveOneOutCV,
        'leave_one_out': LeaveOneOutCV,
        'group': GroupKFoldCV,
        'group_kfold': GroupKFoldCV,
        'nested': NestedCV,
        'nested_cv': NestedCV
    }
    
    @classmethod
    def get_cv(cls, method: str, **kwargs):
        """
        Get cross-validation method by name
        
        Args:
            method: CV method name (case-insensitive)
                Options: kfold, stratified_kfold, timeseries, loo, group_kfold, nested_cv
            **kwargs: Parameters for the CV method
                Common: n_splits=5, shuffle=True, random_state=42
                Nested: outer_cv=5, inner_cv=3
                
        Returns:
            Instantiated CV object
            
        Example:
            cv = CVRegistry.get_cv('stratified_kfold', n_splits=10)
            cv = CVRegistry.get_cv('nested', outer_cv=5, inner_cv=3)
        """
        method_lower = method.lower().replace('-', '_')
        
        if method_lower not in cls._registry:
            available = list(set(cls._registry.keys()))
            raise ValueError(
                f"Unknown CV method: {method}. "
                f"Available methods: {', '.join(available)}"
            )
        
        cv_class = cls._registry[method_lower]
        if cv_class is None:
            raise ImportError(f"CV method {method} not properly installed")
        
        return cv_class(**kwargs)
    
    @classmethod
    def list_methods(cls):
        """List all available CV methods"""
        unique_methods = []
        seen_classes = set()
        
        for name, cv_class in cls._registry.items():
            if cv_class not in seen_classes and cv_class is not None:
                unique_methods.append({
                    'name': name,
                    'class': cv_class.__name__,
                    'aliases': [k for k, v in cls._registry.items() if v == cv_class]
                })
                seen_classes.add(cv_class)
        
        return unique_methods


__all__ = [
    'KFoldCV',
    'StratifiedKFoldCV',
    'TimeSeriesSplitCV',
    'LeaveOneOutCV',
    'GroupKFoldCV',
    'NestedCV',
    'CVRegistry'
]
