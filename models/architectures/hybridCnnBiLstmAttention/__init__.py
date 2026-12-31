"""
hybridCnnBiLstmAttention package shim
======================================
The authoritative ``HybridCnnBiLstmAttention`` implementation lives in the
sibling module file ``../hybridCnnBiLstmAttention.py``. This package exists to
keep older import paths (``models.architectures.hybridCnnBiLstmAttention.``)
working. It loads that module explicitly and re-exports its public API.
"""

import importlib.util
from pathlib import Path

_modulePath = Path(__file__).resolve().parent.parent / "hybridCnnBiLstmAttention.py"

_spec = importlib.util.spec_from_file_location(
    "encryptedTrafficIDS.models.architectures.hybridCnnBiLstmAttentionModule",
    str(_modulePath),
)
if _spec is None or _spec.loader is None:  # pragma: no cover - defensive
    raise ImportError(f"Cannot load hybrid model module from {_modulePath}")

_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)

HybridCnnBiLstmAttention = _module.HybridCnnBiLstmAttention
HybridModelFactory = _module.HybridModelFactory
DEFAULT_CNN_FILTERS = _module.DEFAULT_CNN_FILTERS
DEFAULT_KERNEL_SIZES = _module.DEFAULT_KERNEL_SIZES
DEFAULT_POOL_SIZES = _module.DEFAULT_POOL_SIZES

__all__ = [
    "HybridCnnBiLstmAttention",
    "HybridModelFactory",
    "DEFAULT_CNN_FILTERS",
    "DEFAULT_KERNEL_SIZES",
    "DEFAULT_POOL_SIZES",
]
