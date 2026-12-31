import asyncio
import ipaddress
import struct
import sys
import tempfile
import unittest
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from collectors import AsyncSNMPPoller, ICMPProbe, SFlowV5Parser, SNMPCredential, SyslogReceiver
from encryptedTrafficIDS.sensors.sensorManager.diskWalBuffer import DiskWALBuffer
from encryptedTrafficIDS.networkContext.discoveryCrawler import TopologyDiscoveryCrawler
from encryptedTrafficIDS.analytics.threatCorrelation.rootCauseSuppressor import RootCauseSuppressor
from encryptedTrafficIDS.enterpriseCore.security.credentialVault import EncryptedCredentialVault
from encryptedTrafficIDS.analytics.alerting.alertManager import EnterpriseAlertManager
from encryptedTrafficIDS.enterpriseCore.storage.timeSeriesWriter import TimeSeriesBatchWriter
from encryptedTrafficIDS.enterpriseCore.compliance.reportScheduler import ComplianceReportScheduler


class TestNMSPhasesABCD(unittest.TestCase):
    def test_phase_a_collectors_and_wal_buffer(self):
        poller = AsyncSNMPPoller(max_concurrency=64)
        poller.register_device("10.0.0.1", "core-rtr-01", SNMPCredential(version="v3", username="noc"))
        poller.register_device("10.0.0.2", "dist-sw-01")
        metrics = asyncio.run(poller.poll_all())
        self.assertEqual(len(metrics), 2)
        self.assertEqual(metrics[0].status, "up")

        # sFlow v5 binary header
        agent = ipaddress.IPv4Address("10.0.0.1").packed
        sflow_pkt = struct.pack("!II4sIIII", 5, 1, agent, 0, 101, 50000, 2)
        parsed = SFlowV5Parser().parse_datagram(sflow_pkt)
        self.assertEqual(parsed["agent_ip"], "10.0.0.1")
        self.assertEqual(parsed["num_samples"], 2)

        icmp = ICMPProbe()
        self.assertTrue(icmp.record_probe("10.0.0.1", True, 1.4)["reachable"])

        syslog = SyslogReceiver()
        ev = syslog.ingest_message("<134>Interface Gi0/1 changed state to down", source_ip="10.0.0.1")
        self.assertEqual(ev["severity"], 6)

        with tempfile.TemporaryDirectory() as tmpdir:
            wal = DiskWALBuffer(Path(tmpdir) / "wal.db")
            wal.enqueue_batch([{"flow_id": "f1"}])
            res1 = wal.flush_with_retry(lambda _b: False)
            self.assertEqual(res1["deferred_batches"], 1)
            wal.conn.execute("UPDATE wal_batches SET next_retry_at = 0")
            res2 = wal.flush_with_retry(lambda _b: True)
            self.assertEqual(res2["sent_batches"], 1)
            self.assertEqual(res2["remaining"], 0)
            wal.close()

    def test_phase_b_l2_l3_discovery_and_storm_suppression(self):
        topo = TopologyDiscoveryCrawler()
        topo.register_device("core-sw-01", "10.0.0.1", "core_router", status="down")
        topo.register_device("dist-sw-01", "10.0.1.1", "distribution_switch", parent_id="core-sw-01", status="down")
        topo.register_device("srv-01", "10.0.1.50", "server", parent_id="dist-sw-01", status="down")

        suppressor = RootCauseSuppressor(topo)
        out = suppressor.evaluate_alerts([
            {"device_id": "core-sw-01", "msg": "unreachable"},
            {"device_id": "dist-sw-01", "msg": "unreachable"},
            {"device_id": "srv-01", "msg": "unreachable"},
        ])
        self.assertEqual(len(out["root_cause_alerts"]), 1)
        self.assertEqual(out["root_cause_alerts"][0]["device_id"], "core-sw-01")
        self.assertEqual(out["suppressed_count"], 2)

    def test_phase_c_and_d_vault_alerts_storage_and_reports(self):
        vault = EncryptedCredentialVault("master-secret")
        vault.store_secret("snmp_core", {"username": "noc_v3", "auth_key": "s3cr3t"})
        self.assertEqual(vault.get_secret("snmp_core")["auth_key"], "s3cr3t")

        am = EnterpriseAlertManager(dedup_window_sec=300)
        am.add_escalation_target("pagerduty", "https://events.pagerduty.com/v2/enqueue", min_severity="high")
        am.add_maintenance_host("10.0.9.99")

        r1 = am.process_alert("fp1", "10.0.1.50", "critical", "Core Down", now_ts=1000.0)
        r2 = am.process_alert("fp1", "10.0.1.50", "critical", "Core Down", now_ts=1010.0)
        r3 = am.process_alert("fp2", "10.0.9.99", "critical", "Maint", now_ts=1010.0)
        self.assertEqual(r1["status"], "dispatched")
        self.assertEqual(r2["status"], "deduplicated")
        self.assertEqual(r3["status"], "suppressed_maintenance")

        writer = TimeSeriesBatchWriter(batch_size=2)
        writer.write("snmp", {"cpu": 20})
        writer.write("snmp", {"cpu": 25})
        self.assertEqual(writer.total_flushed, 2)
        writer.close()

        rep = ComplianceReportScheduler().generate_report(
            "PCI-DSS",
            [{"incident_id": "inc_1", "host_ip": "10.0.1.50", "severity": "high", "threat_score": 82, "status": "open", "mitre_techniques": [{"technique_id": "T1021"}]}],
            audit_chain_valid=True,
            devices_count=12,
        )
        self.assertIn("PCI-DSS Compliance Report", rep["html_content"])
        self.assertIn("inc_1", rep["csv_content"])


if __name__ == "__main__":
    unittest.main()
