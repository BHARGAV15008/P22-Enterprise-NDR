"""
Base Selector Package
=====================
Base classes for feature selection.
"""

from .baseSelector import (
    SelectionConfig,
    SelectionResult,
    BaseSelector
)

__all__ = [
    "SelectionConfig",
    "SelectionResult",
    "BaseSelector"
]
