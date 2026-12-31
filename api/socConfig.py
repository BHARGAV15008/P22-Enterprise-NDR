"""
SOC control-plane configuration loader
=======================================
Loads ``configs/enterpriseNdrConfig.yaml`` (YAML) with production-safe
defaults so the platform boots even with a minimal config file.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "enterpriseNdrConfig.yaml"


def loadSocConfig(configPath: Optional[str] = None) -> Dict[str, Any]:
    """Load the NDR control-plane config merged over environment overrides."""
    config: Dict[str, Any] = _defaults()

    path = Path(configPath) if configPath else DEFAULT_CONFIG
    if path.exists():
        try:
            import yaml
            loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            config = _deepMerge(config, loaded)
            logger.info("SOC config loaded from %s", path)
        except Exception as exc:
            logger.warning("SOC config load failed (%s); using defaults", exc)
    else:
        logger.info("SOC config %s not found; using built-in defaults", path)

    # Environment overrides (12-factor)
    env = os.environ
    if env.get("P22_JWT_SECRET"):
        config["jwtSecret"] = env["P22_JWT_SECRET"]
    if env.get("P22_LICENSE_FILE"):
        config["licenseFile"] = env["P22_LICENSE_FILE"]
    if env.get("P22_DEFAULT_TENANT"):
        config["defaultTenantId"] = env["P22_DEFAULT_TENANT"]
    if env.get("P22_MODEL_CHECKPOINT"):
        config.setdefault("router", {})["checkpoint"] = env["P22_MODEL_CHECKPOINT"]
    return config


def _defaults() -> Dict[str, Any]:
    return {
        "defaultTenantId": "default",
        "jwtTtlSeconds": 3600,
        "tenants": {
            "*": {
                "router": {"seqLen": 20, "deepScanThreshold": 0.35},
                "correlation": {"beaconMinEvents": 6, "beaconPeriodicityMin": 0.65},
                "approvedAiProviders": [],
                "soar": {"playbooks": []},
                "siem": {"syslog": []},
            }
        },
    }


def _deepMerge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deepMerge(result[key], value)
        else:
            result[key] = value
    return result
