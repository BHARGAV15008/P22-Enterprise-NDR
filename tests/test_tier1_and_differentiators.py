import ipaddress
import struct
import sys
import time
import unittest
from pathlib import Path

import numpy as np

PKG_ROOT = Path(__file__).resolve().parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from encryptedTrafficIDS.utils.configLoader import ConfigLoader
from sensors import EdgeProbeAgent, RingBufferCaptureEngine, TunnelParser
from networkContext import NetworkPolicyEngine, NetworkTopologyMapper
from api.auth import RBACManager, Role
from enterpriseCore import ImmutableAuditLogger, StorageTier, TieredStorageManager
from encryptedTrafficIDS.pipelines.inferencePipeline.resilience import InferenceCircuitBreaker, ResilienceConfig
from aiCopilot import IncidentNarrator, NLQueryEngine
from mlops import ActiveLearningStore, DriftDetector, ShadowDeploymentManager


def _build_vlan_vxlan_tcp_frame() -> bytes:
    # Outer Ethernet (14 bytes) with 802.1Q tag (0x8100, VLAN=100, next=0x0800)
    outer_eth = b"\x00" * 12 + struct.pack("!HHH", 0x8100, 100, 0x0800)
    # Outer IPv4 (20 bytes, proto=UDP=17)
    outer_ip = struct.pack("!BBHHHBBH4s4s", 0x45, 0, 78, 1, 0, 64, 17, 0, b"\x0a\x00\x00\x01", b"\x0a\x00\x00\x02")
    # Outer UDP (8 bytes, dport=4789 VXLAN) + VXLAN (8 bytes, VNI=4242)
    outer_udp = struct.pack("!HHHH", 50000, 4789, 58, 0)
    vxlan_hdr = struct.pack("!II", 0x08000000, 4242 << 8)
    # Inner Ethernet (14 bytes, IPv4 0x0800)
    inner_eth = b"\x11" * 12 + struct.pack("!H", 0x0800)
    # Inner IPv4 (20 bytes, proto=TCP=6, 10.50.1.12 -> 10.20.1.10)
    inner_ip = struct.pack(
        "!BBHHHBBH4s4s",
        0x45, 0, 40, 2, 0, 64, 6, 0,
        ipaddress.IPv4Address("10.50.1.12").packed,
        ipaddress.IPv4Address("10.20.1.10").packed,
    )
    inner_tcp = struct.pack("!HH", 54321, 445) + b"\x00" * 16
    return outer_eth + outer_ip + outer_udp + vxlan_hdr + inner_eth + inner_ip + inner_tcp


class TestTier1AndDifferentiators(unittest.TestCase):
    def test_configs_load(self):
        loader = ConfigLoader()
        self.assertTrue(loader.loadConfig("enterpriseNetworkConfig")["enterpriseNetwork"]["enabled"])
        self.assertIn("PCI-DSS", loader.loadConfig("networkZones")["zones"])
        self.assertTrue(loader.loadConfig("copilotConfig")["copilot"]["enabled"])
        self.assertTrue(loader.loadConfig("mlopsConfig")["mlops"]["enabled"])

    def test_sensors_tunnel_decapsulation_and_probe(self):
        frame = _build_vlan_vxlan_tcp_frame()
        agent = EdgeProbeAgent(sensor_id="dc-core-01")
        rec = agent.process_raw_frame(frame, tenant_id="corp-east")
        self.assertEqual(rec["vlan_ids"], [100])
        self.assertEqual(rec["vni"], 4242)
        self.assertIn("VXLAN", rec["outer_tunnels"])
        self.assertEqual(rec["src_ip"], "10.50.1.12")
        self.assertEqual(rec["dst_ip"], "10.20.1.10")
        self.assertEqual(rec["dst_port"], 445)
        compressed = agent.flush_compressed_batch()
        self.assertGreater(len(compressed), 0)
        self.assertIn("p22_sensor_packet_drop_rate_percent", agent.health.to_prometheus_text())

    def test_network_context_and_cross_zone_policy(self):
        mapper = NetworkTopologyMapper()
        mapper.register_ad_user_session("10.50.1.12", "jdoe@corp.local")
        mapper.register_dhcp_dns_lease("10.50.1.12", "guest-laptop-09")
        mapper.sync_cloud_vpc("10.20.0.0/16", "aws", "vpc-prod-01")

        ctx_src = mapper.resolve("10.50.1.12", vlan_hint=500)
        ctx_dst = mapper.resolve("10.20.1.10")
        self.assertEqual(ctx_src.ad_user, "jdoe@corp.local")
        self.assertEqual(ctx_dst.cloud_vpc, "vpc-prod-01")

        policy = NetworkPolicyEngine()
        violation = policy.evaluate_flow("10.50.1.12", "10.20.1.10", src_vlan=500, dst_vlan=200)
        self.assertIsNotNone(violation)
        self.assertEqual(violation.src_zone, "Guest")
        self.assertEqual(violation.dst_zone, "Production-DB")
        self.assertEqual(violation.severity, "critical")

    def test_rbac_audit_storage_and_resilience(self):
        rbac = RBACManager(secret_key="test-secret")
        tok = rbac.issue_jwt("alice", Role.SOC_TIER2.value, tenant_id="tenant-a")
        principal = rbac.verify_jwt(tok)
        self.assertTrue(rbac.authorize(principal, "copilot:hunt", target_tenant_id="tenant-a"))
        self.assertFalse(rbac.authorize(principal, "response:contain", target_tenant_id="tenant-a"))
        self.assertFalse(rbac.authorize(principal, "copilot:hunt", target_tenant_id="tenant-b"))

        audit = ImmutableAuditLogger()
        audit.record("alice", "VIEW_ALERT", "inc_1")
        audit.record("bob", "CONTAIN_HOST", "10.50.1.12")
        self.assertTrue(audit.verify_chain())

        storage = TieredStorageManager(anonymize_pii_ips=True)
        prep = storage.prepare_for_storage({"src_ip": "10.50.1.12", "timestamp": time.time() - 10 * 86400})
        self.assertTrue(prep["src_ip"].startswith("anon_"))
        self.assertEqual(prep["storage_tier"], StorageTier.WARM.value)

        breaker = InferenceCircuitBreaker(ResilienceConfig(max_queue_depth=10))
        fb = breaker.execute(lambda f: {"threat_score": 0.1}, {"dst_port": 445}, queue_depth=50)
        self.assertIn("fail_open_heuristic", fb["inference_mode"])

    def test_copilot_and_mlops(self):
        narrator = IncidentNarrator()
        story = narrator.narrate(
            {"incident_id": "inc_99", "host_ip": "10.50.1.12", "threat_score": 92, "certainty_score": 90, "severity": "critical", "targeted_peers": ["10.20.1.10"], "signals": ["self_signed_cert"], "mitre_techniques": [{"technique_id": "T1021", "technique": "Remote Services"}]},
            network_context={"ad_user": "jdoe", "hostname": "guest-09", "vlan_id": 500},
        )
        self.assertIn("guest-09", story.executive_summary)
        self.assertEqual(len(story.remediation_steps), 3)

        nl = NLQueryEngine()
        q = nl.translate("Show all East-West TLS flows from Guest VLAN to DB servers with high JA4 entropy in the last 24h")
        self.assertIn("is_east_west = 1", q.clickhouse_sql)
        self.assertIn("src_zone = 'Guest'", q.clickhouse_sql)

        drift = DriftDetector()
        rng = np.random.default_rng(7)
        drift.set_reference("tls_entropy", rng.normal(6.0, 0.2, 500))
        rep = drift.evaluate_all({"tls_entropy": rng.normal(7.5, 0.2, 500)})
        self.assertEqual(rep["overall_status"], "critical")

        shadow = ShadowDeploymentManager()
        y_true = np.array([0] * 100 + [1] * 20)
        active = np.array([0] * 100 + [1] * 18 + [0] * 2)
        bad_shadow = np.array([1] * 10 + [0] * 90 + [1] * 20)  # 10% FAR > 2%
        ev = shadow.evaluate_shadow("v2.0", y_true, active, bad_shadow)
        self.assertEqual(ev.decision, "rollback")

        al = ActiveLearningStore()
        fb = al.submit_verdict("inc_99", "f_1", "alice", "Benign False Positive")
        self.assertEqual(fb.to_dict()["label"], 0)


if __name__ == "__main__":
    unittest.main()
