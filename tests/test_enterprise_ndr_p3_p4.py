import json
import sys
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from response import ResponseAdapterRegistry, ResponsePolicy, ResponseService
from integrations import SIEMExporter, ThreatIntelService
from encryptedTrafficIDS.analytics.ndrEngine import EnterpriseNDREngine
from api.ndr_server import NDRRequestHandler, _seed_demo_scenarios


class TestEnterpriseNDRPhase3And4(unittest.TestCase):
    def test_response_registry_allowlist_and_rollback(self):
        adapters = ResponseAdapterRegistry.list_available()
        self.assertIn("iptables", adapters)
        self.assertIn("palo_alto", adapters)
        self.assertIn("fortigate", adapters)
        self.assertIn("tcp_rst", adapters)
        self.assertIn("webhook", adapters)

        svc = ResponseService(ResponsePolicy(dry_run=True, allowlist_cidrs=["10.0.0.1/32"], active_adapters=["iptables", "palo_alto"]))
        # Allowlisted IP must be protected
        guard = svc.contain_host("10.0.0.1", "test", 95)
        self.assertEqual(guard[0].status, "blocked_by_allowlist")
        self.assertNotIn("10.0.0.1", svc.contained_hosts)

        # Non-allowlisted IP should be contained and then rolled back
        acts = svc.contain_host("10.0.1.99", "C2 detected", 92)
        self.assertEqual(len(acts), 2)
        self.assertIn("10.0.1.99", svc.contained_hosts)
        rb = svc.rollback_host("10.0.1.99")
        self.assertEqual(len(rb), 2)
        self.assertNotIn("10.0.1.99", svc.contained_hosts)

    def test_siem_cef_and_threat_intel(self):
        ti = ThreatIntelService()
        hit = ti.enrich_flow("10.0.1.15", "185.220.101.42", ja4="t13d1516h2_8daaf6152771_e5627efa2ab1")
        self.assertTrue(hit.matched)
        self.assertGreaterEqual(hit.reputation_score, 95)

        siem = SIEMExporter()
        cef = siem.export_cef("inc_1", "NDR_Host_Incident", "10.0.1.15", "185.220.101.42", 95, ["T1071", "T1573"])
        self.assertTrue(cef.startswith("CEF:0|P22|EnterpriseNDR|2.0|"))
        self.assertIn("T1071,T1573", cef)

    def test_enterprise_ndr_engine_and_http_endpoints(self):
        eng = EnterpriseNDREngine()
        ev = eng.analyze_flow({
            "flow_id": "f_c2",
            "src_ip": "10.0.5.20",
            "dst_ip": "185.220.101.42",
            "dst_port": 443,
            "protocol": "TCP",
            "total_bytes": 50000,
            "ml_score_override": 0.90,
            "tls_info": {"tls_version": "TLSv1.2", "sni": "", "cipher_suites": ["000a"]},
            "cert_info": {"self_signed": True, "sni_mismatch": True},
        })
        self.assertGreaterEqual(ev["threat_score"], 85)
        self.assertIn("10.0.5.20", eng.response.contained_hosts)
        self.assertGreater(len(eng.siem.cef_history), 0)

        bundle = eng.get_dashboard_bundle()
        self.assertEqual(bundle["overview"]["active_incidents"], 1)
        self.assertGreater(len(bundle["topology"]["nodes"]), 0)

        # Verify HTTP /ndr/* endpoints served by ndr_server
        _seed_demo_scenarios()
        server = ThreadingHTTPServer(("127.0.0.1", 0), NDRRequestHandler)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/ndr/dashboard") as resp:
                dash = json.loads(resp.read().decode())
                self.assertIn("overview", dash)
                self.assertIn("incidents", dash)
                self.assertIn("topology", dash)

            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/ndr/contain",
                data=json.dumps({"ip": "10.0.9.9", "threat_score": 91}).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req) as resp:
                res = json.loads(resp.read().decode())
                self.assertGreater(len(res["actions"]), 0)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
