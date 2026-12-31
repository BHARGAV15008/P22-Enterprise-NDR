"""
Unified NDR Orchestrator combining ETA, UEBA, Lateral Movement,
MITRE ATT&CK, Explainable AI, and SOAR Active Response.
"""

from __future__ import annotations

import time
from collections import deque
from typing import Any, Deque, Dict, List, Optional
import numpy as np

from features.ndr.etaAnalyzer import ETAAnalyzer
from models.ndr.uebaEngine import UEBAEngine
from models.ndr.lateralMovementDetector import LateralMovementDetector
from models.ndr.mitreMapper import MitreAttackMapper
from evaluation.explainability.flowExplainer import FlowExplainer
from services.ndr.soarEngine import SOAREngine


class NDROrchestrator:
    """Single-node Enterprise NDR orchestration engine."""

    def __init__(self, max_alerts: int = 250):
        self.eta = ETAAnalyzer()
        self.ueba = UEBAEngine(min_baseline_flows=5, anomaly_threshold=0.50)
        self.lateral = LateralMovementDetector(fanout_threshold=3)
        self.mitre = MitreAttackMapper()
        self.explainer = FlowExplainer()
        self.soar = SOAREngine()

        self.alerts: Deque[Dict[str, Any]] = deque(maxlen=max_alerts)
        self.total_flows: int = 0
        self.total_threats: int = 0

    @staticmethod
    def _heuristic_ml_score(features: Dict[str, float]) -> float:
        """Fast fallback ML risk scorer when no PyTorch checkpoint is loaded."""
        if not features:
            return 0.12
        vals = np.array(list(features.values()), dtype=np.float32)
        norm = float(np.tanh(np.linalg.norm(vals) / (10.0 * max(1, len(vals)))))
        return min(0.95, max(0.05, norm))

    def analyze_flow(self, flow: Dict[str, Any]) -> Dict[str, Any]:
        self.total_flows += 1
        flow_id = str(flow.get("flow_id", f"flow_{self.total_flows}"))
        src_ip = str(flow.get("src_ip", "0.0.0.0"))
        dst_ip = str(flow.get("dst_ip", "0.0.0.0"))
        dst_port = int(flow.get("dst_port", 0) or 0)
        protocol = str(flow.get("protocol", "TCP"))
        total_bytes = int(flow.get("total_bytes", 0) or 0)
        packet_count = int(flow.get("packet_count", 1) or 1)
        duration_sec = float(flow.get("duration_sec", 0.1) or 0.1)
        hour_of_day = flow.get("hour_of_day")

        # 1. Encrypted Traffic Analysis (JA4/JA4S, QUIC, Certs)
        eta_res = self.eta.analyze_flow(flow)

        # 2. Entity Behavioral Baselining (UEBA)
        ueba_res = self.ueba.evaluate_and_update(
            entity_id=src_ip,
            total_bytes=float(total_bytes),
            packet_count=packet_count,
            duration_sec=duration_sec,
            dst_ip=dst_ip,
            dst_port=dst_port,
            ja4=eta_res.ja4,
            hour_of_day=hour_of_day,
        )

        # 3. ML Score + Explainability (SHAP-style)
        feat_dict: Dict[str, float] = flow.get("features") or {
            "total_bytes": float(total_bytes),
            "packet_count": float(packet_count),
            "dst_port": float(dst_port),
            "eta_risk": eta_res.eta_risk_score,
            "ueba_score": ueba_res.ueba_score,
        }
        feat_names = list(feat_dict.keys())
        feat_vec = np.array([float(feat_dict[k]) for k in feat_names], dtype=np.float32)

        def _score_vec(vec: np.ndarray) -> float:
            d = {feat_names[i]: float(vec[i]) for i in range(len(feat_names))}
            return self._heuristic_ml_score(d)

        ml_score = float(flow.get("ml_score_override")) if "ml_score_override" in flow else _score_vec(feat_vec)
        self.explainer.feature_names = feat_names
        explanation = self.explainer.explain_instance(_score_vec, feat_vec, top_k=5)

        # 4. East-West Lateral Movement & Topology Graph
        lat_alerts = self.lateral.observe_flow(
            src_ip=src_ip,
            dst_ip=dst_ip,
            dst_port=dst_port,
            protocol=protocol,
            total_bytes=total_bytes,
            threat_score=max(ml_score, eta_res.eta_risk_score, ueba_res.ueba_score),
        )
        lat_indicators = [a.indicator for a in lat_alerts]
        max_lat_score = max((a.risk_score for a in lat_alerts), default=0.0)

        # Combined NDR Threat Score
        combined_score = min(
            1.0,
            max(ml_score, eta_res.eta_risk_score, ueba_res.ueba_score, max_lat_score),
        )
        threat_class = str(
            flow.get("threat_class")
            or (
                "C2_Encrypted_Channel" if eta_res.threat_intel_match
                else "Lateral_Movement" if lat_alerts
                else "UEBA_Behavioral_Anomaly" if ueba_res.is_anomalous
                else "Encrypted_Anomaly" if combined_score >= 0.55
                else "Benign"
            )
        )
        risk_level = (
            "critical" if combined_score >= 0.85
            else "high" if combined_score >= 0.65
            else "medium" if combined_score >= 0.40
            else "low"
        )

        # 5. MITRE ATT&CK Mapping
        mitre_techniques = self.mitre.map_detection(
            threat_class=threat_class,
            threat_score=combined_score,
            eta_anomalies=eta_res.anomalies,
            ueba_reasons=ueba_res.reasons,
            lateral_indicators=lat_indicators,
        )

        # 6. Autonomous Response (SOAR)
        soar_actions = self.soar.evaluate_response(
            alert_id=flow_id,
            src_ip=src_ip,
            dst_ip=dst_ip,
            threat_class=threat_class,
            risk_score=combined_score,
            mitre_ids=[t["technique_id"] for t in mitre_techniques],
        )

        result = {
            "flow_id": flow_id,
            "timestamp": time.time(),
            "src_ip": src_ip,
            "dst_ip": dst_ip,
            "dst_port": dst_port,
            "protocol": protocol,
            "total_bytes": total_bytes,
            "threat_score": round(combined_score, 4),
            "threat_class": threat_class,
            "risk_level": risk_level,
            "eta": eta_res.to_dict(),
            "ueba": ueba_res.to_dict(),
            "lateral_movement": [a.to_dict() for a in lat_alerts],
            "mitre_attack": mitre_techniques,
            "explanation": explanation,
            "soar_actions": soar_actions,
        }

        if combined_score >= 0.40 or eta_res.anomalies or ueba_res.is_anomalous or lat_alerts:
            self.total_threats += 1
            self.alerts.appendleft(result)

        return result

    def get_dashboard_state(self) -> Dict[str, Any]:
        return {
            "stats": {
                "total_flows": self.total_flows,
                "total_threats": self.total_threats,
                "quarantined_count": len(self.soar.quarantined_ips),
                "tracked_entities": len(self.ueba.baselines),
            },
            "alerts": list(self.alerts),
            "topology": self.lateral.get_topology_graph(),
            "quarantined_ips": list(self.soar.quarantined_ips.values()),
            "soar_actions": [a.to_dict() for a in self.soar.action_log[-50:]][::-1],
            "cef_logs": self.soar.cef_log[-25:][::-1],
            "ueba_entities": self.ueba.get_entity_summaries(limit=30),
        }
