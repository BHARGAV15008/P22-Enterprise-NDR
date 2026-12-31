"""
P22 Enterprise NDR HTTP API Server.

Zero-external-dependency ThreadingHTTPServer with CORS so it runs
out-of-the-box in any Python venv and powers the React SOC Dashboard.
"""

from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List
from urllib.parse import urlparse

PKG_ROOT = Path(__file__).resolve().parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from encryptedTrafficIDS.dataLoaders.liveStreamLoader.streamCollector import StreamCollector
from encryptedTrafficIDS.services.ndr.ndrOrchestrator import NDROrchestrator
from encryptedTrafficIDS.analytics.ndrEngine import EnterpriseNDREngine
from encryptedTrafficIDS.analytics.fileAnalyzer import TrafficFileAnalyzer
from encryptedTrafficIDS.auth.unifiedAuth import UnifiedAuthService
from encryptedTrafficIDS.collectors.snmpPoller import AsyncSNMPPoller
from encryptedTrafficIDS.enterpriseCore.compliance.reportScheduler import ComplianceReportScheduler
from encryptedTrafficIDS.sensors.liveCaptureService import LiveCaptureService
from encryptedTrafficIDS.syncEngine.deltaSync import DeltaSyncService


orchestrator = NDROrchestrator()
enterprise_ndr = EnterpriseNDREngine()
file_analyzer = TrafficFileAnalyzer()
live_capture = LiveCaptureService(on_flow=enterprise_ndr.analyze_flow)
snmp_poller = AsyncSNMPPoller()
report_scheduler = ComplianceReportScheduler()
collector = StreamCollector()
unified_auth = UnifiedAuthService()
delta_sync = DeltaSyncService()


def _seed_demo_scenarios() -> List[Dict[str, Any]]:
    """Generate realistic enterprise NDR flows (benign + C2 JA4 + Lateral Movement + UEBA exfil)."""
    scenarios: List[Dict[str, Any]] = []
    # Establish normal baseline for 10.0.1.15
    for i in range(6):
        scenarios.append({
            "flow_id": f"base_{i}",
            "src_ip": "10.0.1.15",
            "dst_ip": "10.0.2.10",
            "dst_port": 443,
            "protocol": "TCP",
            "total_bytes": 1800 + i * 100,
            "packet_count": 14,
            "hour_of_day": 14,
            "tls_info": {
                "tls_version": "TLSv1.3",
                "sni": "internal-api.corp.local",
                "alpn": "h2",
                "cipher_suites": ["1301", "1302"],
                "extensions": ["0000", "0010", "002b"],
                "selected_cipher": "1301",
            },
        })
    # 1. C2 JA4 + Missing SNI + Self-signed cert
    scenarios.append({
        "flow_id": "atk_c2_ja4",
        "src_ip": "10.0.1.15",
        "dst_ip": "185.220.101.42",
        "dst_port": 443,
        "protocol": "TCP",
        "total_bytes": 950000,
        "packet_count": 420,
        "hour_of_day": 3,
        "threat_class": "C2_Encrypted_Channel",
        "ml_score_override": 0.91,
        "tls_info": {
            "tls_version": "TLSv1.2",
            "sni": "",
            "alpn": "00",
            "cipher_suites": ["000a", "c02f"],
            "extensions": ["000b", "000a"],
            "selected_cipher": "000a",
        },
        "cert_info": {
            "self_signed": True,
            "sni_mismatch": True,
            "signature_algorithm": "sha1WithRSAEncryption",
        },
    })
    # 2. East-West SMB/RDP Lateral Movement fan-out
    for idx, target in enumerate(["10.0.2.20", "10.0.2.21", "10.0.2.22", "10.0.2.23"]):
        scenarios.append({
            "flow_id": f"atk_lat_{idx}",
            "src_ip": "10.0.1.15",
            "dst_ip": target,
            "dst_port": 445 if idx % 2 == 0 else 3389,
            "protocol": "TCP",
            "total_bytes": 12400,
            "packet_count": 64,
            "hour_of_day": 3,
        })
    # 3. QUIC / HTTP3 non-standard port + DNS tunneling suspect
    scenarios.append({
        "flow_id": "atk_dns_tunnel",
        "src_ip": "10.0.1.22",
        "dst_ip": "8.8.4.4",
        "dst_port": 53,
        "protocol": "UDP",
        "total_bytes": 18500,
        "packet_count": 90,
        "threat_class": "Exfiltration_DNS",
        "ml_score_override": 0.78,
    })
    return [
        (enterprise_ndr.analyze_flow(s), orchestrator.analyze_flow(collector.push(s)))[1]
        for s in scenarios
    ]


class NDRRequestHandler(BaseHTTPRequestHandler):
    def _send_json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:
        self._send_json(200, {"ok": True})

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/" or path == "/index.html":
            html_path = Path(__file__).resolve().parent / "static_soc.html"
            if html_path.exists():
                body = html_path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
        if path == "/api/ndr/health":
            self._send_json(200, {"status": "healthy", "service": "P22-Enterprise-NDR", "total_flows": orchestrator.total_flows})
        elif path == "/api/ndr/dashboard":
            self._send_json(200, orchestrator.get_dashboard_state())
        elif path == "/ndr/dashboard":
            self._send_json(200, enterprise_ndr.get_dashboard_bundle())
        elif path == "/ndr/overview":
            self._send_json(200, enterprise_ndr.get_executive_overview())
        elif path == "/ndr/topology":
            self._send_json(200, enterprise_ndr.get_topology_graph())
        elif path == "/ndr/incidents":
            self._send_json(200, {"incidents": enterprise_ndr.correlator.list_incidents()})
        elif path == "/ndr/live-capture/status":
            self._send_json(200, live_capture.status())
        elif path == "/nms/devices":
            self._send_json(200, {"devices": [m.to_dict() for m in snmp_poller.latest_metrics.values()]})
        elif path == "/nms/reports/compliance":
            from urllib.parse import parse_qs
            qs = parse_qs(urlparse(self.path).query)
            fw = qs.get("framework", ["PCI-DSS"])[0]
            rep = report_scheduler.generate_report(
                framework=fw,
                incidents=enterprise_ndr.correlator.list_incidents(),
                audit_chain_valid=enterprise_ndr.audit_logger.verify_chain(),
                devices_count=len(enterprise_ndr.entity_profiler.assets),
            )
            self._send_json(200, rep)
        elif path == "/api/v1/sync/pull":
            from urllib.parse import parse_qs
            qs = parse_qs(urlparse(self.path).query)
            uid = qs.get("user_id", [None])[0]
            since = qs.get("since", [None])[0]
            self._send_json(200, delta_sync.pull_deltas(user_id=uid, since=since))
        else:
            self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        length = int(self.headers.get("Content-Length", "0") or 0)
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            body = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError:
            self._send_json(400, {"error": "Invalid JSON"})
            return

        if path == "/api/ndr/analyze":
            flows = body.get("flows") if isinstance(body, dict) and "flows" in body else [body]
            results = [orchestrator.analyze_flow(collector.push(f)) for f in flows]
            self._send_json(200, {"results": results, "count": len(results)})
        elif path == "/api/ndr/replay":
            mode = body.get("mode", "scenarios")
            if mode == "csv":
                csv_path = PKG_ROOT / "data" / "raw" / "csv" / "encrypted_sdn_flows.csv"
                if csv_path.exists():
                    recs = collector.replay_csv(csv_path, limit=int(body.get("limit", 25)))
                    results = [orchestrator.analyze_flow(r) for r in recs]
                    self._send_json(200, {"mode": "csv", "processed": len(results)})
                    return
            results = _seed_demo_scenarios()
            self._send_json(200, {"mode": "scenarios", "processed": len(results)})
        elif path == "/api/ndr/quarantine":
            ip = str(body.get("ip", "")).strip()
            if not ip:
                self._send_json(400, {"error": "ip is required"})
                return
            act = orchestrator.soar.quarantine_ip(ip, body.get("reason", "Manual SOC containment"), float(body.get("risk_score", 0.9)))
            self._send_json(200, act.to_dict())
        elif path == "/api/ndr/release":
            ip = str(body.get("ip", "")).strip()
            act = orchestrator.soar.release_ip(ip)
            self._send_json(200, {"released": act is not None, "action": act.to_dict() if act else None})
        elif path == "/ndr/analyze":
            res = enterprise_ndr.analyze_flow(body)
            self._send_json(200, res)
        elif path == "/ndr/replay":
            results = _seed_demo_scenarios()
            self._send_json(200, {"mode": "scenarios", "processed": len(results)})
        elif path == "/ndr/contain":
            ip = str(body.get("ip", "")).strip()
            if not ip:
                self._send_json(400, {"error": "ip is required"})
                return
            acts = enterprise_ndr.response.contain_host(
                target_ip=ip,
                reason=body.get("reason", "SOC 1-click containment"),
                threat_score=int(body.get("threat_score", 90)),
                adapters=body.get("adapters"),
            )
            self._send_json(200, {"actions": [a.to_dict() for a in acts]})
        elif path == "/ndr/rollback":
            ip = str(body.get("ip", "")).strip()
            acts = enterprise_ndr.response.rollback_host(ip)
            enterprise_ndr.audit_logger.record("soc_analyst", "ROLLBACK_CONTAINMENT", ip)
            self._send_json(200, {"actions": [a.to_dict() for a in acts]})
        elif path == "/api/v1/copilot/investigate":
            inc_id = str(body.get("incident_id", ""))
            inc = next((i for i in enterprise_ndr.correlator.list_incidents() if i["incident_id"] == inc_id), None)
            if inc is None:
                self._send_json(404, {"error": f"Incident {inc_id} not found"})
                return
            story = enterprise_ndr.narrator.narrate(inc, network_context=body.get("network_context"))
            self._send_json(200, story.to_dict())
        elif path == "/api/v1/copilot/hunt":
            q = str(body.get("question", ""))
            res = enterprise_ndr.nl_engine.translate(q, records=list(enterprise_ndr.recent_events))
            self._send_json(200, res.to_dict())
        elif path == "/api/v1/mlops/feedback":
            fb = enterprise_ndr.active_learning.submit_verdict(
                incident_id=str(body.get("incident_id", "")),
                flow_id=str(body.get("flow_id", "")),
                analyst=str(body.get("analyst", "soc_analyst")),
                verdict=str(body.get("verdict", "True Positive")),
                notes=str(body.get("notes", "")),
            )
            enterprise_ndr.audit_logger.record("soc_analyst", "MLOPS_FEEDBACK", fb.incident_id, {"verdict": fb.verdict})
            self._send_json(200, {"saved": True, "feedback": fb.to_dict()})
        elif path == "/api/v1/auth/login":
            sess = unified_auth.login(
                user_id=str(body.get("user_id", "analyst")),
                role=str(body.get("role", "SOC-Tier2")),
                tenant_id=str(body.get("tenant_id", "default")),
            )
            self._send_json(200, sess.to_dict())
        elif path == "/api/v1/sync/push":
            res = delta_sync.push_deltas(list(body.get("changes", [])))
            self._send_json(200, res)
        elif path == "/ndr/upload-analyze":
            import base64
            filename = str(body.get("filename", "upload.csv"))
            b64 = str(body.get("content_base64", ""))
            try:
                raw_bytes = base64.b64decode(b64)
                report = file_analyzer.analyze_bytes(filename, raw_bytes, max_records=int(body.get("max_records", 500)))
                self._send_json(200, report)
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
        elif path == "/ndr/live-capture/start":
            iface = str(body.get("interface", "any"))
            self._send_json(200, live_capture.start(interface=iface))
        elif path == "/ndr/live-capture/stop":
            self._send_json(200, live_capture.stop())
        else:
            self._send_json(404, {"error": "Not found"})

    def log_message(self, format: str, *args: Any) -> None:
        return


def run_server(host: str = "127.0.0.1", port: int = 8080) -> None:
    # Start clean with zero mock/demo data; auto-start live host capture
    live_capture.start(interface="any")
    server = ThreadingHTTPServer((host, port), NDRRequestHandler)
    print(f"P22 Enterprise NDR API listening on http://{host}:{port} (live capture active, 0 mock flows)")
    server.serve_forever()


if __name__ == "__main__":
    run_server()
