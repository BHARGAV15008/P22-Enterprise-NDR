"""
Unified Enterprise NDR Engine coordinating Phases 1, 2, and 3:
- Phase 1: TLSFingerprintExtractor (JA4/JA4S/JA4H, QUIC, X.509)
- Phase 2: EntityProfiler, BehavioralBaselineEngine, IncidentCorrelator (MITRE ATT&CK)
- Phase 3: ThreatIntelService, SIEMExporter (CEF/Syslog), ResponseService (SOAR)
"""

from __future__ import annotations

import time
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

import numpy as np
import torch

from encryptedTrafficIDS.analytics.entityProfiler.entityProfiler import EntityProfiler
from encryptedTrafficIDS.analytics.threatCorrelation.incidentCorrelator import IncidentCorrelator
from encryptedTrafficIDS.aiCopilot.incidentNarrator import IncidentNarrator
from encryptedTrafficIDS.aiCopilot.nlQueryEngine import NLQueryEngine
from encryptedTrafficIDS.enterpriseCore.compliance.auditLogger import ImmutableAuditLogger
from encryptedTrafficIDS.evaluation.explainability.flowExplainer import FlowExplainer
from encryptedTrafficIDS.features.featureExtraction.tlsFingerprintExtractor import TLSFingerprintExtractor
from encryptedTrafficIDS.integrations.siemExporter import SIEMExporter
from encryptedTrafficIDS.integrations.threatIntelService import ThreatIntelService
from encryptedTrafficIDS.mlops.activeLearning import ActiveLearningStore
from encryptedTrafficIDS.mlops.driftDetector import DriftDetector
from encryptedTrafficIDS.models.architectures.architectureService.architectureService import ArchitectureService
from encryptedTrafficIDS.models.behavioral.behavioralBaseline import BehavioralBaselineEngine
from encryptedTrafficIDS.networkContext.policyEngine import NetworkPolicyEngine
from encryptedTrafficIDS.networkContext.topologyMapper import NetworkTopologyMapper
from encryptedTrafficIDS.pipelines.inferencePipeline.resilience import InferenceCircuitBreaker
from encryptedTrafficIDS.response.responseService import ResponsePolicy, ResponseService
from encryptedTrafficIDS.utils.configLoader import ConfigLoader


class EnterpriseNDREngine:
    """End-to-end Enterprise NDR analysis & response orchestrator."""

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        if config is None:
            try:
                config = ConfigLoader().loadConfig("enterpriseConfig")
            except Exception:
                config = {}
        self.config = config

        tls_cfg = config.get("tlsFingerprinting", {})
        self.tls_extractor = TLSFingerprintExtractor(
            known_malicious_ja4=tls_cfg.get("knownMaliciousJa4")
        )
        ep_cfg = config.get("entityProfiler", {})
        self.entity_profiler = EntityProfiler(
            internal_cidrs=ep_cfg.get("internalCidrs")
        )
        beh_cfg = config.get("behavioralBaseline", {})
        self.behavioral = BehavioralBaselineEngine(
            windows=beh_cfg.get("windows"),
            min_flows_for_baseline=int(beh_cfg.get("minFlowsForBaseline", 15)),
            contamination=float(beh_cfg.get("isolationForestContamination", 0.05)),
            z_threshold=float(beh_cfg.get("zScoreThreshold", 3.0)),
            beacon_threshold=float(beh_cfg.get("beaconPeriodicityThreshold", 0.85)),
            anomaly_threshold=float(beh_cfg.get("anomalyThreshold", 0.60)),
        )
        tc_cfg = config.get("threatCorrelation", {})
        self.correlator = IncidentCorrelator(
            incident_window_sec=float(tc_cfg.get("incidentWindowSec", 3600.0)),
            min_threat_score=int(tc_cfg.get("minThreatScoreForIncident", 40)),
        )
        self.threat_intel = ThreatIntelService()
        siem_cfg = config.get("integrations", {}).get("siem", {})
        self.siem = SIEMExporter(
            syslog_host=siem_cfg.get("syslogHost"),
            syslog_port=int(siem_cfg.get("syslogPort", 514)),
        )
        self.response = ResponseService(ResponsePolicy.from_enterprise_config(config))
        self.explainer = FlowExplainer()
        self.topology_mapper = NetworkTopologyMapper()
        self.policy_engine = NetworkPolicyEngine()
        self.audit_logger = ImmutableAuditLogger()
        self.narrator = IncidentNarrator()
        self.nl_engine = NLQueryEngine()
        self.drift_detector = DriftDetector()
        self.active_learning = ActiveLearningStore()
        self.circuit_breaker = InferenceCircuitBreaker()

        # Load existing trained pipeline model (CNNBiLSTMAttention) via ArchitectureService
        self.pipeline_model = None
        self.pipeline_model_path: Optional[str] = None
        self._load_existing_pipeline_model()

        self.start_time = time.time()
        self.total_flows: int = 0
        self.encrypted_flows: int = 0
        self.topology_edges: Dict[tuple[str, str], Dict[str, Any]] = {}
        self.recent_events: Deque[Dict[str, Any]] = deque(maxlen=200)

    def _load_existing_pipeline_model(self) -> None:
        pkg_root = Path(__file__).resolve().parent.parent
        candidates = [
            pkg_root / "outputs" / "batch_encrypted_sdn_flows" / "models" / "hybrid_cnn_bilstm_attention_best.pth",
            pkg_root / "outputs" / "models" / "hybrid_cnn_bilstm_attention_best.pth",
        ]
        ckpt_path = next((p for p in candidates if p.exists()), None)
        if ckpt_path is None:
            return
        try:
            state = torch.load(str(ckpt_path), map_location="cpu")
            if isinstance(state, dict) and "model_state_dict" in state:
                cfg = dict(state.get("model_config") or {})
                state_dict = state["model_state_dict"]
                out_dim = int(cfg.get("outputDim", 7))
                in_dim = int(cfg.get("inputDim", 1))
                m_type = str(cfg.get("modelType", "cnn_bilstm_attention"))
            else:
                state_dict = state
                out_dim = int(state_dict["fc3.weight"].shape[0]) if "fc3.weight" in state_dict else 7
                in_dim = 1
                m_type = "cnn_bilstm_attention"
            model = ArchitectureService().create(m_type, inputDim=in_dim, outputDim=out_dim).getModel()
            model.load_state_dict(state_dict)
            model.eval()
            self.pipeline_model = model
            self.pipeline_model_path = str(ckpt_path)
        except Exception:
            self.pipeline_model = None

    def _predict_with_pipeline_model(self, flow: Dict[str, Any], feat_vec: np.ndarray) -> float:
        if self.pipeline_model is None:
            return 0.0
        raw_feats = flow.get("features")
        if isinstance(raw_feats, dict) and raw_feats:
            vec = np.array([float(v) for v in raw_feats.values()], dtype=np.float32)
        else:
            vec = feat_vec
        if len(vec) < 16:
            vec = np.pad(vec, (0, 16 - len(vec)))
        tensor = torch.from_numpy(vec.reshape(1, len(vec), 1))
        with torch.no_grad():
            logits = self.pipeline_model(tensor)
            probs = torch.softmax(logits, dim=1)[0]
            # Class 0 is Benign; threat probability = 1 - P(class 0)
            return float(max(0.0, min(1.0, 1.0 - probs[0].item())))

    def analyze_flow(self, flow: Dict[str, Any]) -> Dict[str, Any]:
        self.total_flows += 1
        src_ip = str(flow.get("src_ip", "0.0.0.0"))
        dst_ip = str(flow.get("dst_ip", "0.0.0.0"))
        dst_port = int(flow.get("dst_port", 0) or 0)
        protocol = str(flow.get("protocol", "TCP")).upper()
        total_bytes = int(flow.get("total_bytes", 0) or 0)

        # Phase 1: TLS/QUIC/X.509 fingerprinting
        fp = self.tls_extractor.extract_flow(flow)
        if fp.ja4 or fp.is_quic or dst_port in (443, 8443, 993, 995):
            self.encrypted_flows += 1

        # Phase 2a: Asset & East-West profiling
        prof_flow = dict(flow)
        if fp.ja4:
            prof_flow["ja4"] = fp.ja4
        prof = self.entity_profiler.profile_flow(prof_flow)

        # Phase 2b: Self-learning behavioral baseline
        beh = self.behavioral.evaluate_flow(flow)

        # Phase 3a: Threat Intel enrichment & Cross-Zone Policy Check
        sni = (flow.get("tls_info") or {}).get("sni")
        ti = self.threat_intel.enrich_flow(src_ip, dst_ip, sni=sni, ja4=fp.ja4)
        zone_violation = self.policy_engine.evaluate_flow(
            src_ip, dst_ip, src_vlan=flow.get("src_vlan"), dst_vlan=flow.get("dst_vlan")
        )
        net_ctx = self.topology_mapper.resolve(src_ip, vlan_hint=flow.get("src_vlan"))

        # Combine signals + existing trained pipeline model inference
        raw_vec_for_model = np.array([float(total_bytes), float(dst_port), float(flow.get("packet_count", 1) or 1), float(fp.tls_risk_score)], dtype=np.float32)
        pipeline_ml_score = self._predict_with_pipeline_model(flow, raw_vec_for_model)
        ml_score = float(flow["ml_score_override"]) if "ml_score_override" in flow else pipeline_ml_score
        signals: List[str] = []
        signals.extend(fp.cert_anomalies)
        if fp.threat_intel_match:
            signals.append(f"ja4_match:{fp.threat_intel_match}")
        signals.extend(beh.reasons)
        signals.extend(ti.tags)
        if zone_violation is not None:
            signals.append(f"zone_violation:{zone_violation.policy_name}")
        if prof["is_east_west"] and dst_port in (22, 135, 139, 445, 3389, 5985, 5986):
            signals.append(f"east_west_lateral_port_{dst_port}")

        raw_risk = max(
            ml_score,
            fp.tls_risk_score,
            beh.anomaly_score,
            ti.reputation_score / 100.0,
            0.90 if (zone_violation and zone_violation.severity == "critical") else (0.70 if zone_violation else 0.0),
            0.65 if (prof["is_east_west"] and dst_port in (445, 3389, 5985)) else 0.0,
        )

        # Phase 2c: Host-centric incident correlation + MITRE ATT&CK
        incident = self.correlator.ingest_signal(
            host_ip=src_ip,
            dst_ip=dst_ip,
            raw_risk_0_to_1=raw_risk,
            signals=signals,
            is_east_west=prof["is_east_west"],
        )

        # SHAP-style explainability
        feat_names = ["total_bytes", "dst_port", "tls_risk", "behavioral_score", "threat_intel_score", "east_west"]
        feat_vec = np.array(
            [
                float(np.log1p(total_bytes)),
                float(dst_port),
                float(fp.tls_risk_score),
                float(beh.anomaly_score),
                float(ti.reputation_score / 100.0),
                1.0 if prof["is_east_west"] else 0.0,
            ],
            dtype=np.float32,
        )
        self.explainer.feature_names = feat_names

        def _score_fn(v: np.ndarray) -> float:
            return float(min(1.0, max(0.0, 0.05 * v[0] / 10.0 + 0.35 * v[2] + 0.35 * v[3] + 0.35 * v[4] + 0.15 * v[5])))

        explanation = self.explainer.explain_instance(_score_fn, feat_vec, top_k=5)

        # Update topology edge
        edge_key = (src_ip, dst_ip)
        edge = self.topology_edges.setdefault(
            edge_key,
            {
                "source": src_ip,
                "target": dst_ip,
                "is_east_west": prof["is_east_west"],
                "flow_count": 0,
                "total_bytes": 0,
                "risk_score": 0,
            },
        )
        edge["flow_count"] += 1
        edge["total_bytes"] += total_bytes
        edge["risk_score"] = max(edge["risk_score"], int(round(raw_risk * 100)))

        # Phase 3b: SIEM CEF & Autonomous Response
        soar_actions: List[Dict[str, Any]] = []
        if incident is not None:
            mitre_ids = [m["technique_id"] for m in incident.mitre_techniques]
            self.siem.export_cef(
                signature_id=incident.incident_id,
                name="NDR_Host_Incident",
                src_ip=src_ip,
                dst_ip=dst_ip,
                threat_score=incident.threat_score,
                mitre_ids=mitre_ids,
            )
            if (
                self.response.policy.enabled
                and incident.threat_score >= self.response.policy.auto_contain_threshold
                and src_ip not in self.response.contained_hosts
            ):
                acts = self.response.contain_host(
                    target_ip=src_ip,
                    reason=f"Auto-containment: ThreatScore={incident.threat_score}",
                    threat_score=incident.threat_score,
                    dst_ip=dst_ip,
                    dst_port=dst_port,
                )
                soar_actions = [a.to_dict() for a in acts]

        event = {
            "flow_id": str(flow.get("flow_id", f"flow_{self.total_flows}")),
            "src_ip": src_ip,
            "dst_ip": dst_ip,
            "dst_port": dst_port,
            "protocol": protocol,
            "total_bytes": total_bytes,
            "direction": prof["direction"],
            "is_east_west": prof["is_east_west"],
            "threat_score": int(round(raw_risk * 100)),
            "fingerprints": fp.to_dict(),
            "behavioral": beh.to_dict(),
            "threat_intel": ti.to_dict(),
            "zone_violation": zone_violation.to_dict() if zone_violation else None,
            "network_context": net_ctx.to_dict(),
            "explanation": explanation,
            "incident_id": incident.incident_id if incident else None,
            "soar_actions": soar_actions,
            "timestamp": time.time(),
        }
        self.recent_events.appendleft(event)
        return event

    def get_executive_overview(self) -> Dict[str, Any]:
        elapsed = max(1.0, time.time() - self.start_time)
        incidents = self.correlator.list_incidents()
        by_sev = {"critical": 0, "high": 0, "medium": 0, "low": 0}
        for inc in incidents:
            sev = inc.get("severity", "low")
            by_sev[sev] = by_sev.get(sev, 0) + 1

        enc_ratio = (self.encrypted_flows / self.total_flows) if self.total_flows > 0 else 0.0
        return {
            "total_flows": self.total_flows,
            "flows_per_sec": round(self.total_flows / elapsed, 2),
            "encrypted_ratio": round(enc_ratio, 4),
            "unencrypted_ratio": round(1.0 - enc_ratio, 4),
            "discovered_assets": len(self.entity_profiler.assets),
            "active_incidents": len(incidents),
            "incidents_by_severity": by_sev,
            "contained_hosts_count": len(self.response.contained_hosts),
            "pipeline_model_loaded": self.pipeline_model is not None,
            "pipeline_model_path": self.pipeline_model_path,
        }

    def get_topology_graph(self) -> Dict[str, Any]:
        nodes = []
        for a in self.entity_profiler.assets.values():
            inc = self.correlator.incidents.get(a.ip)
            nodes.append({
                "id": a.ip,
                "ip": a.ip,
                "role": a.role,
                "is_internal": a.is_internal,
                "subnet": a.subnet,
                "flow_count": a.flow_count,
                "threat_score": inc.threat_score if inc else 0,
            })
        return {"nodes": nodes, "edges": list(self.topology_edges.values())}

    def get_dashboard_bundle(self) -> Dict[str, Any]:
        return {
            "overview": self.get_executive_overview(),
            "incidents": self.correlator.list_incidents(),
            "topology": self.get_topology_graph(),
            "recent_events": list(self.recent_events)[:50],
            "contained_hosts": list(self.response.contained_hosts.values()),
            "response_history": [a.to_dict() for a in self.response.action_history[-30:]][::-1],
            "cef_logs": self.siem.cef_history[-25:][::-1],
            "audit_chain_valid": self.audit_logger.verify_chain(),
        }
