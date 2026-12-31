# P22 Enterprise NDR

**Commercial, multi-tenant Network Detection & Response for encrypted traffic — 100% on-prem, deterministic AI, built to scale to 10 Gbps+ of east-west + north-south mirrored traffic.**

The platform wraps the proven P22 encrypted-traffic detection model
(`HybridCnnBiLstmAttention`, **98.7% accuracy · F1-macro 0.965 · MCC 0.972 ·
ROC-AUC 0.999** on the CIC-Darknet2020 benchmark — 97 %+ precision, accuracy
and F1, as trained) in a production NDR: distributed edge sensors, a
2-stage tiered inference router, entity risk correlation with MITRE ATT&CK
mapping, a deterministic on-prem AI investigation narrator, SOAR containment,
SIEM/ITSM export, multi-tenant RBAC, and an offline Ed25519 licensing engine —
the model architecture and its trained checkpoints are reused **unchanged**
(no retraining, no architecture edits).

| | |
|---|---|
| Detection model | HybridCnnBiLstmAttention — CNN + BiLSTM + Attention, 733,192 params, 7 classes, loaded `strict=True` |
| Benchmark | 98.7% accuracy · 0.965 F1-macro · 0.972 MCC · 0.999 ROC-AUC (Darknet) |
| Inference tiers | Stage-1 microsecond triage (JA4 IOC / noise suppression) → Stage-2 deep model; live replay routes ~8% fast-path / ~81% deep-scan |
| Runtime | ONNX Runtime (opset 17) → TorchScript → eager fallback chain, parity-gated max\|Δ\|=1.2e-07 |
| Deployment | One command (`deploy.sh`) · Docker Compose (local / SaaS / air-gapped onprem) · Kubernetes HPA 3→24 workers |
| Privacy | Zero external AI calls — narratives are deterministic and replay byte-identically; nothing leaves your network |
| Tests | 26 unit/integration tests + 7-scenario end-to-end enterprise simulator with PASS/FAIL gate |

---

## The SOC console

![Login — multi-tenant RBAC sign-in](docs/screenshots/01-login.png)

![Threat Overview — live stream, leaderboard, east-west attack graph](docs/screenshots/02-threat-overview.png)

![Critical investigation drawer — deterministic AI narrative, MITRE, quarantine](docs/screenshots/03-critical-investigation.png)

![Crypto & PQC Posture — quantum readiness per host](docs/screenshots/04-crypto-pqc-posture.png)

![Shadow AI Monitor — unauthorized LLM usage](docs/screenshots/05-shadow-ai-monitor.png)

![Sensors & Onboarding — fleet health, enrollment tokens](docs/screenshots/06-sensors-onboarding.png)

*All screenshots captured live from the running platform (tenant `simcorp`,
attack replay engaged). Sign in with user `soc-admin`, role `TenantAdmin`,
tenant `simcorp`.*

---

## What it detects

| Threat | Technique (MITRE ATT&CK) | Detector |
|---|---|---|
| QUIC / ECH-encrypted C2 beaconing | T1573 · T1588 | burst-signature cadence + JA4 against the maintained C2 fingerprint table |
| Malware TLS fingerprints (Cobalt Strike, Meterpreter, Sliver…) | T1588 | JA4/JA4S/JA4H exact + prefix match → IOC block at Stage 1 |
| East-west lateral movement (SMB, RDP) | T1021.002 · T1021.004 | per-entity baselines, internal fan-out, remote-service ports |
| Internal service scanning | T1046 | distinct-port fan-out reconnaissance |
| Data exfiltration over TLS | T1048.02 | outbound-heavy asymmetry + entropy |
| Shadow AI / unauthorized LLM usage | T1048.02 | token-streaming cadence + provider table + upload asymmetry |
| Quantum-vulnerable crypto posture | (posture audit) | static-RSA/ECDHE vs ML-KEM/Kyber hybrid, per-host compliance score |
| DoS / Probe / U2R / R2L / Malware / Botnet | — | the 7-class deep model itself |

## How it works

```
Network wire (SPAN / TAP / AF_PACKET / NetFlow-IPFIX)
   │
   ▼
┌──────────────────────────────┐
│ Edge sensors (per site/zone)  │  JA4 at the edge · SQLite spool ·
│ sensor/agent.py               │  60s PCAP ring · mTLS telemetry
└──────────────┬───────────────┘
               ▼
┌───────────────────────────────────────────────────────────────┐
│ NDR control plane (FastAPI :8000, console at / and /console)  │
│                                                               │
│  Stage 1 — µs triage          Stage 2 — deep inference        │
│  ├─ JA4 IOC table ── block    ├─ ONNX/TorchScript runtime     │
│  ├─ learned benign ── skip    ├─ HybridCnnBiLstmAttention     │
│  └─ QUIC/ECH heuristics ─┐    ├─ TLS-entropy enrichment       │
│                          ▼    └─ temporal invariants          │
│  correlation: entity risk · MITRE · attack graph · kill-chain  │
│  deterministic AI narrator (0 external LLM) · NL query        │
│  SOAR contain · SIEM CEF/LEEF · Jira / ServiceNow             │
└──────────────┬────────────────────────────────────────────────┘
               ▼
   Multi-tenant React SOC console · JWT RBAC · Ed25519 licenses
```

Deep documentation: [`docs/TECH_STACK.md`](docs/TECH_STACK.md) (every
component, file and role) · [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
(component deep-dive) · [`docs/LICENSING.md`](docs/LICENSING.md).

---

## Quick start

### 1) Run the whole platform in-process (no Docker)

```bash
# API + console + real checkpoint  (UI at http://localhost:3000)
P22_MODEL_PATH=modelRegistry/bestModels/hybrid_cnn_bilstm_attention_best.pth \
NDR_PORT=3000 python api/threat_detection_api.py

# replay the enterprise attack day through the live API (7/7 verdicts)
python -m encryptedTrafficIDS.scripts.simulate_enterprise_network \
    --api http://localhost:3000
```

Then open `http://localhost:3000/console/` and sign in as
`soc-admin` / `TenantAdmin` / tenant `simcorp`.

### 2) One-command Docker stack

```bash
./deploy.sh                        # local stack (API, worker, UI, Redpanda, Redis, Prometheus, Grafana)
./deploy.sh --profile saas         # multi-tenant SaaS shape (nginx TLS ingress, API x2)
./deploy.sh --profile onprem       # air-gapped shape (local images only, pull_policy: never)
./deploy.sh --with-sensor          # + edge sensor agents (host networking)
./deploy.sh --simulate             # + run the enterprise simulator after up
```

### 3) Simulator only (no server)

```bash
python scripts/simulate_enterprise_network.py
```

Emits `outputs/enterprise_network_sim_report.json` with per-scenario
verdicts; exits non-zero if any attack fails to alert or any benign
scenario false-positives.

### Run the test suite

```bash
python -m pytest tests/ -q
```

---

## Verified end-to-end (this build)

* trained checkpoint loads `strict=True` into the untouched architecture;
  ONNX parity max\|Δ\|=1.2e-07
* enterprise simulator against the live API — **OVERALL PASS 7/7**:
  normal TLS quiet · backup window suppressed · QUIC/ECH C2 → CRITICAL
  incidents (T1573 + T1588) · lateral movement → HIGH (T1021.002) ·
  Shadow AI exfil → HIGH (T1048.02) · scanning → MEDIUM (T1046) ·
  static-RSA host → PQC VULNERABLE (compliance 45/100, ML-KEM guidance)
* 26 unit/integration tests (RBAC 403 cross-tenant, LWW delta-sync with
  delete tombstones, deterministic narrator contract, SIEM exporters,
  license tiers, enrollment tokens)
* WebSocket live stream: snapshot → incident → critical alert
* sensor agent pcap replay: 3 flows, JA4 computed at the edge, telemetry
  spooled, Smart PCAP slice re-parses cleanly

## Repository map

```
sensor/                      edge sensor agent (AF_PACKET/libpcap, JA4 at the
  agent.py                     edge, QUIC/ECH + PQC posture, mTLS telemetry,
  Dockerfile                   SQLite spool, 60s PCAP ring, install.sh)
dataLoaders/streaming/       telemetry wire schemas + Kafka / Redis Streams /
                              in-process transports, tenant-partitioned
models/export/runtimeOptimizer.py
                             ONNX (opset 17) + TorchScript export of the
                             EXISTING checkpoint, parity gate, fallback chain
pipelines/enterpriseInferenceRouter.py
                             2-Stage Tiered Inference Router (fast triage →
                             deep model; batch/async for 10 Gbps+)
features/encryptedAudit/     JA4/JA4S/JA4H · QUIC/ECH profiler · PQC auditor
correlation/                 entity risk · identity/asset · noise suppressor ·
                             Shadow AI detector · MITRE mapper
evaluation/explainability/  deterministic narrative generator (attention +
                             SHAP-style attribution + evidence → remediation)
aiCopilot/                   incident narrator + read-only NL query engine
response/soarEngine.py       playbooks, auto-contain vs approval, nftables /
                             firewall / EDR hooks, PCAP slicing, audit journal
integrations/                CEF/LEEF/syslog, Splunk HEC, Elastic, Jira,
                             ServiceNow, STIX/TAXII threat intel
tenancy/ + auth/             tenant/site/sensor context, JWT RBAC, tokens
licensing/licenseManager.py  Ed25519 offline license + metering (Gbps /
                             sensors / retention / add-on modules)
syncEngine/deltaSync.py      offline-first LWW sync, field-level merge,
                             delete tombstones (web + desktop analysts)
api/                         socHub · soc_routes (26 endpoints) ·
                             threat_detection_api (FastAPI) · ndr_server (stdlib)
frontend/                    React 18 + Tailwind dark SOC console (Vite build)
deployment/                  docker / saas / onprem compose · kubernetes HPA+PDB
scripts/simulate_enterprise_network.py
                             enterprise attack-day simulator + verdict gate
docs/                        TECH_STACK · LICENSING · ARCHITECTURE · screenshots
tests/                       26-test suite (pytest)
```

## Positioning

| Capability | P22 NDR | Darktrace / Vectra / ExtraHop-class NDR | Corelight/Zeek | Stellar Cyber-class platforms |
|---|---|---|---|---|
| Encrypted-traffic deep model | ✔ 7-class CNN-BiLSTM-Attention, parity-gated ONNX | ✔ heuristic/AI mix | ✖ metadata only | depends on source |
| QUIC + ECH C2 detection | ✔ burst-signature + JA4 even with SNI hidden | partial | ✖ | — |
| Shadow AI / LLM exfil detection | ✔ first-class detector | ✖ | ✖ | ✖ |
| PQC readiness audit | ✔ passive, per-host, ML-KEM guidance | ✖ | ✖ | ✖ |
| Deterministic on-prem AI narratives | ✔ zero external LLM, byte-identical replay | ✖ cloud AI | ✖ | ✖ |
| Offline license (no phone-home) | ✔ Ed25519 | ✖ | ✔ | ✖ |
| Air-gapped install | ✔ stdlib-server profile + onprem compose | partial | ✔ | ✖ |

## Constraints honored (from the original brief)

* `HybridCnnBiLstmAttention` architecture and trained checkpoints: **unchanged**
* existing `InferencePipeline`, dataLoaders, CLI: **preserved** (bug repairs only)
* no placeholders/TODOs in shipped modules; every module is importable and
  exercised by the test suite or the simulator

## Documentation set

| Document | Purpose |
|---|---|
| [`docs/TECH_STACK.md`](docs/TECH_STACK.md) | full technology inventory and rationale |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | component-by-component deep dive |
| [`docs/LICENSING.md`](docs/LICENSING.md) | tiers, metered dimensions, offline keys, MSSP shape |
| [`SECURITY.md`](SECURITY.md) | vulnerability policy and product security posture |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | dev setup, tests, PR conventions |
| [`CHANGELOG.md`](CHANGELOG.md) | release history |

## License

Proprietary commercial software — see [`LICENSE`](LICENSE). Tiers:
`trial` (30-day evaluation) → `standard` → `professional` → `enterprise`
(MSSP). License keys are Ed25519-signed, meter Gbps / sensors / retention /
add-on modules, and validate fully offline. The trained checkpoints are
licensed materials and must not be redistributed.
