import ipaddress
import struct
import sys
import time
import unittest
from pathlib import Path

import pandas as pd

PKG_ROOT = Path(__file__).resolve().parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from encryptedTrafficIDS.utils.configLoader import ConfigLoader
from encryptedTrafficIDS.dataLoaders.enterpriseIngestion import (
    EnterpriseIngestionService,
    IPFIXCollector,
    KafkaStreamConfig,
)
from encryptedTrafficIDS.features.featureExtraction.tlsFingerprintExtractor import TLSFingerprintExtractor
from encryptedTrafficIDS.analytics.entityProfiler import EntityProfiler, TrafficDirection
from encryptedTrafficIDS.models.behavioral import BehavioralBaselineEngine
from encryptedTrafficIDS.analytics.threatCorrelation import IncidentCorrelator


class TestEnterpriseNDRPhase1And2(unittest.TestCase):
    def test_enterprise_yaml_config_loads(self):
        cfg = ConfigLoader().loadConfig("enterpriseConfig")
        self.assertTrue(cfg["enterprise"]["enabled"])
        self.assertIn("kafka", cfg["ingestion"])
        self.assertIn("ipfix", cfg["ingestion"])
        self.assertEqual(cfg["behavioralBaseline"]["windows"], ["1h", "24h", "7d"])

    def test_kafka_stream_loader_roundtrip(self):
        cfg = KafkaStreamConfig.from_enterprise_config(ConfigLoader().loadConfig("enterpriseConfig"))
        svc = EnterpriseIngestionService(cfg, use_memory_fallback=True)
        flows = [{"src_ip": "10.0.1.10", "dst_ip": "10.0.2.20", "dst_port": 443}]
        self.assertEqual(svc.ingest_flows(flows), 1)
        seen = []
        processed = svc.stream_batches(lambda batch: seen.extend(batch), max_batches=1)
        self.assertEqual(processed, 1)
        self.assertEqual(seen[0]["src_ip"], "10.0.1.10")

    def test_ipfix_and_netflow_v5_collector(self):
        collector = IPFIXCollector()
        now = int(time.time())
        header = struct.pack("!HHIIIIBBH", 5, 1, 1000, now, 0, 42, 0, 0, 0)
        src_int = int(ipaddress.IPv4Address("10.1.2.3"))
        dst_int = int(ipaddress.IPv4Address("10.1.2.99"))
        record = struct.pack(
            "!IIIHHIIIIHHBBBBHHBBH",
            src_int, dst_int, 0, 1, 2, 15, 9000, 100, 2100, 50123, 445, 0, 0x18, 6, 0, 0, 0, 24, 24, 0,
        )
        recs = collector.parse_netflow_v5_packet(header + record, exporter_ip="10.1.0.1")
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0].src_ip, "10.1.2.3")
        self.assertEqual(recs[0].dst_port, 445)
        self.assertEqual(recs[0].protocol, "TCP")

        ipfix_rec = collector.ingest_ipfix_record({
            "sourceIPv4Address": "192.168.1.5",
            "destinationIPv4Address": "8.8.8.8",
            "sourceTransportPort": 53000,
            "destinationTransportPort": 443,
            "protocolIdentifier": 17,
            "octetDeltaCount": 4096,
            "packetDeltaCount": 12,
        })
        self.assertEqual(ipfix_rec.protocol, "UDP")
        self.assertEqual(len(collector.drain_records()), 2)

    def test_tls_fingerprint_extractor_ja4_ja4s_ja4h_quic_cert(self):
        ext = TLSFingerprintExtractor()
        res = ext.extract_flow({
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
            "http_info": {
                "method": "POST",
                "http_version": "3.0",
                "has_cookie": True,
                "headers": ["host", "user-agent"],
                "accept_language": "en-US",
            },
            "cert_info": {
                "self_signed": True,
                "issuer": "UnknownSelfSignedCA",
                "sni_mismatch": True,
            },
        })
        self.assertTrue(res.is_quic)
        self.assertTrue(res.ja4.startswith("q13i"))
        self.assertIsNotNone(res.ja4s)
        self.assertTrue(res.ja4h.startswith("po30cn"))
        self.assertIn("self_signed_cert", res.cert_anomalies)
        self.assertIn("rare_or_untrusted_issuer", res.cert_anomalies)

        df_out = ext.extract_dataframe_features(pd.DataFrame([
            {"protocol": "UDP", "dst_port": 443, "self_signed": True}
        ]))
        self.assertEqual(float(df_out["tls_fp_is_quic"].iloc[0]), 1.0)

    def test_entity_profiler_behavioral_and_incident_correlator(self):
        profiler = EntityProfiler()
        p1 = profiler.profile_flow({
            "src_ip": "10.0.1.10",
            "dst_ip": "10.0.2.50",
            "dst_port": 445,
            "total_bytes": 5000,
            "dst_hostname": "corp-srv-01",
        })
        self.assertEqual(p1["direction"], TrafficDirection.EAST_WEST.value)
        self.assertEqual(p1["dst_role"], "server")

        p2 = profiler.profile_flow({
            "src_ip": "10.0.1.10",
            "dst_ip": "198.51.100.77",
            "dst_port": 443,
            "total_bytes": 1200,
        })
        self.assertEqual(p2["direction"], TrafficDirection.NORTH_SOUTH_OUTBOUND.value)

        # Train behavioral baseline on 16 normal jittered flows
        beh = BehavioralBaselineEngine(min_flows_for_baseline=15, anomaly_threshold=0.55)
        base_ts = time.time()
        ts_cursor = base_ts
        for i in range(16):
            ts_cursor += 3 + (i % 5) * 9  # realistic jittered inter-arrival times
            res = beh.evaluate_flow({
                "src_ip": "10.0.1.10",
                "dst_ip": "10.0.2.50",
                "dst_port": 443,
                "total_bytes": 1500 + (i % 3) * 100,
                "packet_count": 12,
                "duration_sec": 0.2,
                "timestamp": ts_cursor,
            })
            self.assertFalse(res.is_anomalous)

        # Spike exfiltration flow
        spike = beh.evaluate_flow({
            "src_ip": "10.0.1.10",
            "dst_ip": "198.51.100.77",
            "dst_port": 8443,
            "total_bytes": 5_000_000,
            "packet_count": 4000,
            "duration_sec": 12.0,
            "timestamp": base_ts + 200,
        })
        self.assertTrue(spike.baseline_ready)
        self.assertTrue(spike.is_anomalous)

        # Correlate into Host-Centric Incident
        correlator = IncidentCorrelator(min_threat_score=40)
        inc = correlator.ingest_signal(
            host_ip="10.0.1.10",
            dst_ip="198.51.100.77",
            raw_risk_0_to_1=spike.anomaly_score,
            signals=spike.reasons + ["east_west_smb_lateral"],
            is_east_west=True,
        )
        self.assertIsNotNone(inc)
        self.assertGreaterEqual(inc.threat_score, 55)
        self.assertGreater(len(inc.mitre_techniques), 0)


if __name__ == "__main__":
    unittest.main()
