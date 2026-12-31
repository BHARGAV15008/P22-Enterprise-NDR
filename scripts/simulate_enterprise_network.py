#!/usr/bin/env python3
"""
Enterprise Network Simulator — end-to-end detection validation
===============================================================
Replays a realistic multi-subnet enterprise day against the P22 NDR platform:

    Normal:    corp TLS (workstations -> SaaS/CDN), backups, DNS, NTP
    Attack 1:  QUIC/ECH C2 beaconing (encrypted SNI, 30s periodic callbacks)
    Attack 2:  East-west lateral movement (workstation -> SMB/RDP fan-out)
    Attack 3:  Shadow AI exfiltration (steady prompt upload + bursty SSE
               token streaming to an unapproved LLM endpoint)
    Attack 4:  Quantum-vulnerable crypto posture (static RSA TLS host)
    Attack 5:  Internal service scanning

Modes:
    --api http://localhost:8000   push through the live control plane
                                  (authenticates, ingests, prints console URLs)
    (no --api)                    run fully in-process through SocHub and
                                  print the detection report

The simulator uses ONLY public metadata (no real payloads) so it is safe to
run anywhere and doubles as the product acceptance test.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT.parent))

SCENARIO_VERSION = "2.0"

CORP_SUBNETS = ["10.20.1.", "10.20.2.", "10.20.3."]   # workstations / servers / infra
CDN_SNIS = ["cdn.jsdelivr.net", "fonts.gstatic.com", "cdn.akamaiedge.net"]
SAAS_SNIS = ["teams.microsoft.com", "outlook.office365.com", "app.slack.com", "github.com"]
UPDATE_SNIS = ["windowsupdate.com", "apt.ubuntu.com"]


def _mkPackets(sizes: List[int], iat: float, startTs: float) -> List[Dict[str, Any]]:
    packets = []
    ts = startTs
    for i, size in enumerate(sizes):
        packets.append({
            "timestamp": round(ts, 4),
            "size": size,
            "direction": "client_to_server" if i % 3 else "server_to_client",
        })
        ts += iat * (1.25 if i % 2 else 0.8)
    return packets


class EnterpriseSimulator:
    """Generates the synthetic enterprise flow day (deterministic seed)."""

    def __init__(self, seed: int = 1337) -> None:
        self.rng = random.Random(seed)
        self.flowCounter = 0

    # ------------------------------------------------------------------ #
    def normalTraffic(self, count: int = 60, startTs: float = 0.0) -> List[Dict[str, Any]]:
        flows = []
        for _ in range(count):
            subnet = self.rng.choice(CORP_SUBNETS)
            srcIp = f"{subnet}{self.rng.randint(20, 200)}"
            sni = self.rng.choice(CDN_SNIS + SAAS_SNIS)
            sizes = [self.rng.choice([1400, 1380, 1210, 640, 520]) for _ in range(self.rng.randint(14, 30))]
            flows.append(self._flow(
                srcIp=srcIp, dstIp=f"151.101.{self.rng.randint(1, 60)}.{self.rng.randint(1, 250)}",
                dstPort=443, sni=sni, sizes=sizes, iat=round(self.rng.uniform(0.01, 0.09), 4),
                startTs=startTs + self.rng.uniform(0, 60),
            ))
        return flows

    def backupTraffic(self, count: int = 3, startTs: float = 0.0) -> List[Dict[str, Any]]:
        flows = []
        for _ in range(count):
            flows.append(self._flow(
                srcIp=f"{CORP_SUBNETS[1]}50", dstIp=f"{CORP_SUBNETS[1]}10",
                dstPort=445, sni="", sizes=[1400] * 40, iat=0.02,
                startTs=startTs + self.rng.uniform(0, 30),
                dstInternal=True, flowMeta={"backup": True, "assetRole": "backup_server"},
            ))
        return flows

    # ------------------------------------------------------------------ #
    # Attacks
    # ------------------------------------------------------------------ #
    def quicC2Beaconing(self, srcIp: str = "10.20.1.66", dstIp: str = "203.0.113.9",
                        startTs: float = 0.0) -> List[Dict[str, Any]]:
        """Encrypted-SNI QUIC C2: 12 periodic 30s callbacks, tiny symmetric bursts."""
        flows = []
        for i in range(12):
            jitter = 0.3 * ((-1) ** i)
            flows.append(self._flow(
                srcIp=srcIp, dstIp=dstIp, dstPort=443,
                sni="", sizes=[120, 40, 120, 40, 120], iat=30.0 + jitter,
                startTs=startTs + i * 30.0,
                quic=True, ech=True,
                ja4="t13d1516h2_8daaf6152771_e5627efa2ab1",
                ja4Verdict="malicious",
                ja4Reason="JA4 matches known threat signature: CobaltStrike-TLS-Default",
            ))
        return flows

    def lateralMovement(self, srcIp: str = "10.20.1.66", startTs: float = 0.0) -> List[Dict[str, Any]]:
        """Workstation fans out SMB/RDP to internal servers with elevated scores."""
        flows = []
        targets = [f"{CORP_SUBNETS[1]}{n}" for n in (11, 12, 13, 14, 15, 16)]
        for i, dstIp in enumerate(targets):
            for port in (445, 3389):
                flows.append(self._flow(
                    srcIp=srcIp, dstIp=dstIp, dstPort=port,
                    sni="", sizes=[400, 900, 500, 1200, 300], iat=0.05,
                    startTs=startTs + i * 20 + (8 if port == 3389 else 0),
                    dstInternal=True,
                ))
        return flows

    def shadowAiExfiltration(self, srcIp: str = "10.20.1.88",
                             startTs: float = 0.0) -> List[Dict[str, Any]]:
        """Unapproved LLM endpoint: big steady prompt upload + bursty SSE response."""
        sizes = [1350] * 24                       # ~32KB prompt/document chunks out
        flows = [self._flow(
            srcIp=srcIp, dstIp="104.18.32.47", dstPort=443,
            sni="api.perplexity.ai", sizes=sizes, iat=0.012,
            startTs=startTs,
            s2cSizes=[80, 120, 90, 110, 95] * 12,   # small chunked SSE tokens
            s2cIats=[0.08 + 0.01 * ((-1) ** j) for j in range(40)],
        )]
        return flows

    def internalScanning(self, srcIp: str = "10.20.2.99", startTs: float = 0.0) -> List[Dict[str, Any]]:
        flows = []
        for i, port in enumerate([21, 22, 23, 25, 53, 80, 110, 135, 139, 443, 445, 1433, 3306, 3389, 5900, 6379]):
            flows.append(self._flow(
                srcIp=srcIp, dstIp=f"{CORP_SUBNETS[1]}{20 + (i % 5)}",
                dstPort=port, sni="", sizes=[60, 52], iat=0.004,
                startTs=startTs + i * 0.3, dstInternal=True,
            ))
        return flows

    def weakCryptoServer(self, srcIp: str = "10.20.1.77", startTs: float = 0.0) -> List[Dict[str, Any]]:
        """Static-RSA TLS host → crypto posture VULNERABLE + PQC finding."""
        flows = [self._flow(
            srcIp=srcIp, dstIp="198.51.100.20", dstPort=443,
            sni="legacy-app.corp.internal", sizes=[300, 900, 300, 900], iat=0.03,
            startTs=startTs,
            tlsMeta={
                "tlsVersion": "TLSv1.2",
                "cipherSuite": "TLS_RSA_WITH_AES_128_CBC_SHA",
                "keyExchange": "RSA",
                "serverCertificate": {
                    "subject": "CN=legacy-app.corp.internal",
                    "selfSigned": True,
                    "notAfter": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + 20 * 86400)),
                },
            },
        )]
        return flows

    # ------------------------------------------------------------------ #
    def _flow(self, srcIp: str, dstIp: str, dstPort: int, sni: str, sizes: List[int],
              iat: float, startTs: float, quic: bool = False, ech: bool = False,
              ja4: str = "", ja4Verdict: str = "", ja4Reason: str = "",
              dstInternal: bool = False, s2cSizes: List[int] = None,
              s2cIats: List[float] = None, tlsMeta: Dict[str, Any] = None,
              flowMeta: Dict[str, Any] = None) -> Dict[str, Any]:
        self.flowCounter += 1
        pkts = _mkPackets(sizes, iat, startTs or time.time())
        flow: Dict[str, Any] = {
            "flowId": f"sim-{self.flowCounter:05d}",
            "timestamp": round(startTs, 3),
            "srcIp": srcIp, "dstIp": dstIp, "dstPort": dstPort,
            "srcPort": 40000 + (self.flowCounter % 20000),
            "protocol": "udp" if quic else "tcp",
            "packets": pkts,
            "sni": sni,
            "ja4": ja4, "ja4Verdict": ja4Verdict, "ja4Reason": ja4Reason,
            "pktsC2S": len(sizes),
            "pktsS2C": len(s2cSizes or []) or len(pkts) // 3,
            "bytesC2S": sum(sizes),
            "bytesS2C": sum(s2cSizes or []) or int(sum(sizes) * 0.4),
            "durationSec": round(len(sizes) * iat, 3),
            "c2sIats": [round(iat * (1.25 if i % 2 else 0.8), 4) for i in range(min(24, len(sizes)))],
            "s2cIats": [round(x, 4) for x in (s2cIats or [])],
            "tenantId": "simcorp",
            "srcInternal": True,
            "dstInternal": dstInternal,
            "siteId": "hq",
        }
        if quic:
            flow["isQuic"] = True
            flow["ech"] = ech
            flow["quic"] = {"isQuic": True, "version": "0x1", "echPresent": ech,
                            "sni": sni, "isHttp3": True}
        if tlsMeta:
            flow["tls"] = tlsMeta
            flow["tlsVersion"] = tlsMeta.get("tlsVersion", "")
        if flowMeta:
            flow.update(flowMeta)
        return flow


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
SECTIONS = [
    ("normal_tls", "Normal enterprise TLS (should stay quiet)"),
    ("backup", "Approved backup traffic (should suppress)"),
    ("quic_c2", "ATTACK: QUIC/ECH C2 beaconing"),
    ("lateral", "ATTACK: east-west lateral movement"),
    ("shadow_ai", "ATTACK: Shadow AI exfiltration"),
    ("scan", "ATTACK: internal service scanning"),
    ("weak_crypto", "ATTACK: quantum-vulnerable crypto posture"),
]


def computeVerdicts(sectionResults: Dict[str, Dict[str, Any]],
                    incidents: List[Dict[str, Any]],
                    crypto: Dict[str, Any]) -> Dict[str, str]:
    """Pass/fail per class: attacks must surface (alerts or incidents),
    benign traffic must stay quiet, weak crypto must raise a posture finding."""
    incByText: Dict[str, int] = {}
    for inc in incidents:
        title = str(inc.get("title", "")).lower()
        entity = str(inc.get("entityKey", ""))
        for key in ("quic_c2", "lateral", "shadow_ai", "scan"):
            keywords = {
                "quic_c2": ("beacon", "c2", "command-and-control"),
                "lateral": ("lateral", "east-west", "remote services"),
                "shadow_ai": ("ai/llm", "shadow", "ai service"),
                "scan": ("scanning", "service discovery"),
            }[key]
            if any(k in title for k in keywords):
                incByText[key] = incByText.get(key, 0) + 1
    pqVulnerable = int(crypto.get("pqReadiness", {}).get("vulnerable", 0))

    verdicts: Dict[str, str] = {}
    for key, title in SECTIONS:
        r = sectionResults.get(key, {})
        alerts = "alert" in str(r.get("status", ""))
        newInc = int(r.get("newIncidents", 0))
        if key in ("normal_tls", "backup"):
            verdicts[key] = "PASS" if (not alerts and newInc == 0) else "FAIL"
        elif key == "weak_crypto":
            verdicts[key] = "PASS" if pqVulnerable >= 1 else "FAIL"
        else:
            verdicts[key] = "PASS" if (newInc > 0 or incByText.get(key, 0) > 0) else "FAIL"
    return verdicts


def printReport(sectionResults: Dict[str, Dict[str, Any]], incidents: List[Dict[str, Any]],
                crypto: Dict[str, Any], shadow: Dict[str, Any]) -> Dict[str, str]:
    verdicts = computeVerdicts(sectionResults, incidents, crypto)
    print("\n" + "=" * 78)
    print(" P22 ENTERPRISE NDR — SIMULATION DETECTION REPORT")
    print("=" * 78)
    for key, title in SECTIONS:
        r = sectionResults.get(key, {})
        status = r.get("status", "—")
        detail = r.get("detail", "")
        verdict = verdicts.get(key, "—")
        print(f"  {title:<48} [{status:<5}] [{verdict}] {detail}")

    print("-" * 78)
    print(f" Correlated incidents: {len(incidents)}")
    for inc in incidents[:8]:
        mitre = ", ".join(m["techniqueId"] for m in inc.get("mitre", [])[:3])
        print(f"   [{inc['severity'].upper():<8}] {inc['incidentId']}  {inc['title']}")
        print(f"             entity={inc['entityKey']}  MITRE={mitre}  conf={inc['confidence']:.2f}")

    pq = crypto.get("pqReadiness", {})
    print("-" * 78)
    print(f" Crypto posture: assets={crypto.get('totalAssets', 0)} "
          f"PQ vulnerable={pq.get('vulnerable', 0)} ready={pq.get('ready', 0)} "
          f"avgScore={crypto.get('averageComplianceScore', 0)}")
    print(f" Shadow AI: detections={shadow.get('totalDetections', 0)} "
          f"providers={list((shadow.get('byProvider') or {}).keys())}")
    overall = "PASS" if all(v == "PASS" for v in verdicts.values()) else "FAIL"
    print("=" * 78)
    print(f" OVERALL: {overall}   " + "  ".join(f"{k}={v}" for k, v in verdicts.items()))
    print("=" * 78)
    return verdicts


def writeJsonReport(sectionResults: Dict[str, Dict[str, Any]], incidents: List[Dict[str, Any]],
                    crypto: Dict[str, Any], shadow: Dict[str, Any],
                    verdicts: Dict[str, str]) -> Path:
    from datetime import datetime, timezone
    outDir = PROJECT_ROOT / "outputs"
    outDir.mkdir(exist_ok=True)
    outPath = outDir / "enterprise_network_sim_report.json"
    report = {
        "scenarioVersion": SCENARIO_VERSION,
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "verdicts": verdicts,
        "overall": "PASS" if all(v == "PASS" for v in verdicts.values()) else "FAIL",
        "sections": {k: dict(v) for k, v in sectionResults.items()},
        "incidents": [
            {"incidentId": i.get("incidentId"), "title": i.get("title"),
             "severity": i.get("severity"), "entity": i.get("entityKey"),
             "mitre": [m.get("techniqueId") for m in i.get("mitre", [])],
             "confidence": i.get("confidence")}
            for i in incidents
        ],
        "cryptoPosture": {k: crypto.get(k) for k in
                          ("totalAssets", "averageComplianceScore", "pqReadiness")},
        "shadowAi": {"totalDetections": shadow.get("totalDetections", 0),
                     "providers": list((shadow.get("byProvider") or {}).keys())},
    }
    outPath.write_text(json.dumps(report, indent=2))
    return outPath


# --------------------------------------------------------------------------- #
# In-process run (no API required)
# --------------------------------------------------------------------------- #
def runInProcess(simulator: EnterpriseSimulator) -> int:
    from encryptedTrafficIDS.api.socHub import buildHub

    hub = buildHub()
    tenant = "simcorp"
    now = time.time()
    sectionResults: Dict[str, Dict[str, Any]] = {}

    sections = [
        ("normal_tls", simulator.normalTraffic(60, now - 600)),
        ("backup", simulator.backupTraffic(3, now - 120)),
        ("quic_c2", simulator.quicC2Beaconing(startTs=now - 380)),
        ("lateral", simulator.lateralMovement(startTs=now - 100)),
        ("shadow_ai", simulator.shadowAiExfiltration(startTs=now - 60)),
        ("scan", simulator.internalScanning(startTs=now - 40)),
        ("weak_crypto", simulator.weakCryptoServer(startTs=now - 30)),
    ]

    allIncidents: List[Dict[str, Any]] = []
    for key, flows in sections:
        summary = hub.processTelemetryBatch(flows)
        stack = hub.getTenantStack(tenant)
        incidents = stack.riskEngine.listIncidents(limit=20)
        newIncidents = [i for i in incidents if i["incidentId"] not in
                        {x["incidentId"] for x in allIncidents}]
        allIncidents.extend(newIncidents)
        sectionResults[key] = {
            "status": "alert" if summary["alerts"] else "quiet",
            "detail": f"{summary['flows']} flows -> {summary['alerts']} alerts, "
                      f"{len(newIncidents)} new incidents",
            "flows": summary["flows"], "alerts": summary["alerts"],
            "newIncidents": len(newIncidents),
        }

    stack = hub.getTenantStack(tenant)
    crypto = stack.cryptoAuditor.getDashboard()
    shadow = hub.shadowAiMonitor(tenant)
    verdicts = printReport(sectionResults, allIncidents, crypto, shadow)
    outPath = writeJsonReport(sectionResults, allIncidents, crypto, shadow, verdicts)
    print(f" JSON report: {outPath}")

    print("\n SOC console data available via API:")
    print(f"   GET /api/v1/soc/dashboard?tenantId={tenant}")
    print(f"   GET /api/v1/soc/attack-graph?tenantId={tenant}")
    print(f"   GET /api/v1/soc/incidents?tenantId={tenant}")
    return 0 if all(v == "PASS" for v in verdicts.values()) else 1


# --------------------------------------------------------------------------- #
# Live API run
# --------------------------------------------------------------------------- #
def runAgainstApi(simulator: EnterpriseSimulator, api: str, tenant: str,
                  userId: str = "soc-admin", role: str = "TenantAdmin") -> int:
    base = api.rstrip("/")

    def call(method: str, path: str, payload: Any = None, token: str = None,
             expectOk: bool = True) -> Any:
        headers = {"Content-Type": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        req = urllib.request.Request(
            base + path, data=json.dumps(payload).encode() if payload is not None else None,
            headers=headers, method=method,
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read().decode())

    print(f"[sim] logging into {base} as {userId}/{role}")
    login = call("POST", "/api/v1/soc/auth/login",
                 {"userId": userId, "role": role, "tenantId": tenant})
    token = login["access_token"]

    now = time.time()
    sections = [
        ("normal_tls", simulator.normalTraffic(60, now - 600)),
        ("backup", simulator.backupTraffic(3, now - 120)),
        ("quic_c2", simulator.quicC2Beaconing(startTs=now - 380)),
        ("lateral", simulator.lateralMovement(startTs=now - 100)),
        ("shadow_ai", simulator.shadowAiExfiltration(startTs=now - 60)),
        ("scan", simulator.internalScanning(startTs=now - 40)),
        ("weak_crypto", simulator.weakCryptoServer(startTs=now - 30)),
    ]

    sectionResults: Dict[str, Dict[str, Any]] = {}
    for key, flows in sections:
        print(f"[sim] replaying {key}: {len(flows)} flows")
        summary = call("POST",
                       f"/api/v1/soc/ingest/events?tenantId={tenant}&siteId=hq&sensorId=simulator",
                       flows, token=token)
        sectionResults[key] = {
            "status": "alert" if summary.get("alerts") else "quiet",
            "detail": f"{summary['flows']} flows -> {summary['alerts']} alerts, "
                      f"{summary['incidents']} incidents",
            "flows": summary.get("flows", 0), "alerts": summary.get("alerts", 0),
            "newIncidents": summary.get("incidents", 0),
        }
        time.sleep(0.4)

    dashboard = call("GET", f"/api/v1/soc/dashboard?tenantId={tenant}", token=token)
    incidents = call("GET", f"/api/v1/soc/incidents?tenantId={tenant}&limit=20", token=token)["incidents"]
    crypto = call("GET", f"/api/v1/soc/crypto-posture?tenantId={tenant}", token=token)
    shadow = call("GET", f"/api/v1/soc/shadow-ai?tenantId={tenant}", token=token)

    verdicts = printReport(sectionResults, incidents, crypto, shadow)
    outPath = writeJsonReport(sectionResults, incidents, crypto, shadow, verdicts)
    print(f" JSON report: {outPath}")
    print(f"\n Open the SOC console:  http://localhost:3000  (tenant {tenant})")
    print(f" API dashboard:         {base}/api/v1/soc/dashboard?tenantId={tenant}")
    return 0 if all(v == "PASS" for v in verdicts.values()) else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="P22 enterprise network simulator")
    parser.add_argument("--api", default=None, help="run against a live NDR API")
    parser.add_argument("--tenant", default="simcorp")
    parser.add_argument("--user", default="soc-admin")
    parser.add_argument("--role", default="TenantAdmin")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--in-process", action="store_true", help="force local pipeline run")
    args = parser.parse_args()

    simulator = EnterpriseSimulator(seed=args.seed)
    if args.api and not args.in_process:
        return runAgainstApi(simulator, args.api, args.tenant, args.user, args.role)
    return runInProcess(simulator)


if __name__ == "__main__":
    sys.exit(main())
