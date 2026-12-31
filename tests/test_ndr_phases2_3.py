import json
import sys
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pandas as pd

PKG_ROOT = Path(__file__).resolve().parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from encryptedTrafficIDS.features.ndr.etaAnalyzer import ETAAnalyzer
from encryptedTrafficIDS.models.ndr.uebaEngine import UEBAEngine
from encryptedTrafficIDS.models.ndr.lateralMovementDetector import LateralMovementDetector
from encryptedTrafficIDS.models.ndr.mitreMapper import MitreAttackMapper
from encryptedTrafficIDS.services.ndr.ndrOrchestrator import NDROrchestrator
from encryptedTrafficIDS.dataLoaders.liveStreamLoader.streamCollector import StreamCollector
from api.ndr_server import NDRRequestHandler, _seed_demo_scenarios


class TestPhase2And3NDR(unittest.TestCase):
    def test_eta_ja4_quic_and_cert_validation(self):
        eta = ETAAnalyzer()
        res = eta.analyze_flow({
            "protocol": "UDP",
            "dst_port": 443,
            "tls_info": {
                "tls_version": "TLSv1.3",
                "sni": "",
                "alpn": "h3",
                "cipher_suites": ["1301", "000a"],
                "extensions": ["0000", "0010"],
                "selected_cipher": "1301",
            },
            "cert_info": {
                "self_signed": True,
                "sni_mismatch": True,
                "signature_algorithm": "sha1WithRSAEncryption",
            },
        })
        self.assertTrue(res.is_quic)
        self.assertTrue(res.ja4.startswith("q13i"))
        self.assertFalse(res.cert_valid)
        self.assertGreaterEqual(res.eta_risk_score, 0.7)
        self.assertIn("self_signed_certificate", res.anomalies)
        self.assertIn("missing_sni_on_443", res.anomalies)

        df_feats = eta.extract_dataframe_features(pd.DataFrame([
            {"protocol": "UDP", "dst_port": 443, "tls_version": "TLSv1.0", "self_signed": True}
        ]))
        self.assertEqual(df_feats.shape, (1, 3))
        self.assertEqual(float(df_feats["eta_is_quic"].iloc[0]), 1.0)

    def test_ueba_baseline_and_anomaly(self):
        ueba = UEBAEngine(min_baseline_flows=5, anomaly_threshold=0.50)
        for i in range(6):
            r = ueba.evaluate_and_update(
                entity_id="10.0.0.5",
                total_bytes=1000 + (i % 2) * 50,
                packet_count=10,
                dst_ip="10.0.0.10",
                dst_port=443,
                ja4="t13d1516h2_abc_def",
                hour_of_day=10,
            )
            self.assertFalse(r.is_anomalous)

        anom = ueba.evaluate_and_update(
            entity_id="10.0.0.5",
            total_bytes=500000,
            packet_count=800,
            dst_ip="198.51.100.99",
            dst_port=4444,
            ja4="t12i020200_00_000_000",
            hour_of_day=3,
        )
        self.assertTrue(anom.baseline_mature)
        self.assertTrue(anom.is_anomalous)
        self.assertGreaterEqual(anom.ueba_score, 0.5)

    def test_lateral_movement_mitre_and_soar(self):
        orch = NDROrchestrator()
        for target in ["10.0.2.10", "10.0.2.11", "10.0.2.12", "10.0.2.13"]:
            res = orch.analyze_flow({
                "flow_id": f"lat_{target}",
                "src_ip": "10.0.1.50",
                "dst_ip": target,
                "dst_port": 445,
                "protocol": "TCP",
                "total_bytes": 4096,
                "packet_count": 20,
                "ml_score_override": 0.88,
            })
        self.assertTrue(len(res["mitre_attack"]) > 0)
        self.assertIn("10.0.1.50", orch.soar.quarantined_ips)
        self.assertTrue(len(orch.soar.cef_log) > 0)
        graph = orch.lateral.get_topology_graph()
        self.assertGreaterEqual(graph["stats"]["east_west_edges"], 4)

    def test_netflow_normalization_and_http_api(self):
        norm = StreamCollector.normalize_netflow_record({
            "IPV4_SRC_ADDR": "10.1.1.5",
            "IPV4_DST_ADDR": "10.1.1.9",
            "L4_SRC_PORT": 51234,
            "L4_DST_PORT": 445,
            "PROTOCOL": 6,
            "IN_BYTES": 2048,
            "IN_PKTS": 12,
        })
        self.assertEqual(norm["protocol"], "TCP")
        self.assertEqual(norm["dst_port"], 445)

        _seed_demo_scenarios()
        server = ThreadingHTTPServer(("127.0.0.1", 0), NDRRequestHandler)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/ndr/health") as resp:
                health = json.loads(resp.read().decode())
                self.assertEqual(health["status"], "healthy")

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/ndr/dashboard") as resp:
                dash = json.loads(resp.read().decode())
                self.assertGreater(dash["stats"]["total_flows"], 0)
                self.assertGreater(len(dash["alerts"]), 0)
                self.assertGreater(len(dash["topology"]["nodes"]), 0)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
