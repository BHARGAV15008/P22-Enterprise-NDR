"""
Root-Cause Correlation & Alert-Storm Suppression Engine.

Suppresses downstream child-node alerts when an upstream core router/switch
is down, preventing NOC/SOC alert storms.
"""

from __future__ import annotations

from typing import Any, Dict, List

from encryptedTrafficIDS.networkContext.discoveryCrawler import TopologyDiscoveryCrawler


class RootCauseSuppressor:
    """Suppresses downstream outage alerts caused by an upstream parent failure."""

    def __init__(self, topology: TopologyDiscoveryCrawler) -> None:
        self.topology = topology

    def evaluate_alerts(self, raw_alerts: List[Dict[str, Any]]) -> Dict[str, Any]:
        down_devices = {
            d.device_id
            for d in self.topology.devices.values()
            if d.status == "down"
        }

        root_cause_alerts: List[Dict[str, Any]] = []
        suppressed_alerts: List[Dict[str, Any]] = []

        for alert in raw_alerts:
            dev_id = str(alert.get("device_id", ""))
            ancestors = self.topology.get_upstream_ancestors(dev_id)
            down_parent = next((anc for anc in ancestors if anc in down_devices), None)
            if down_parent is not None:
                sup = dict(alert)
                sup["suppressed"] = True
                sup["suppressed_by_root_cause"] = down_parent
                suppressed_alerts.append(sup)
            else:
                rc = dict(alert)
                rc["suppressed"] = False
                root_cause_alerts.append(rc)

        return {
            "root_cause_alerts": root_cause_alerts,
            "suppressed_alerts": suppressed_alerts,
            "suppressed_count": len(suppressed_alerts),
        }
