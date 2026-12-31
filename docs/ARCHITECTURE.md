# P22 Enterprise NDR — Architecture

Component-by-component deep dive. Every claim below is grounded in the
shipped source; file paths are given so you can follow along.

## 1. The one design rule

The trained `HybridCnnBiLstmAttention` checkpoint (98.7% Darknet
accuracy, 733,192 parameters) is the platform's most valuable asset —
so everything around it is built to **reuse it unchanged**:

* the architecture file is never edited, the checkpoint never retrained;
* scaling happens by deciding **which flows deserve** the model
  (tiered routing), and by running the same weights through faster
  runtimes (ONNX/TorchScript);
* new detections land in deterministic engines *around* the model
  (JA4 tables, heuristics, correlation), never in the weights.

Input contract (from `pipelines/inferencePipeline/inferencePipeline.py`):
a flow becomes a `(batch, seqLen=20, inputDim=1)` tensor — 20 sequential
behavioral steps — and the 7-class head returns
`Normal / DoS / Probe / U2R / R2L / Malware / Botnet`.

## 2. Edge sensor fleet — `sensor/agent.py`

Passive capture (SPAN/TAP mirror, AF_PACKET/libpcap), then:

1. **JA4 computed at the edge** — the sensor parses ClientHello
   metadata and ships fingerprints, not payload bytes;
2. **SQLite spooling** — telemetry survives sensor reboots and broker
   outages;
3. **60-second PCAP ring buffer** — raw packets exist only in memory and
   on-sensor for one minute; when an incident fires, Smart PCAP Slicing
   cuts just the evidence window and re-parses it cleanly;
4. **mTLS telemetry** with per-sensor enrollment tokens minted by the
   control plane (capped by the license).

## 3. Stage-1 triage — microseconds per flow

`pipelines/enterpriseInferenceRouter.py` runs three cheap verdicts
before anything reaches the GPU/CPU-heavy path:

| Check | Outcome | Cost |
|---|---|---|
| JA4 exact or prefix match against the C2 table (`ja4Fingerprinter.KNOWN_MALICIOUS_JA4`) | `ioc_block` — alert raised, model skipped | 1 hash lookup |
| Learned benign pattern (CDN, update servers, backup windows — `correlation/noiseSuppressor.py`) | `fast_benign` — dropped | dict lookup |
| QUIC/ECH burst-signature heuristics (`quicEchProfiler.py`) or statistical outliers | `deep_scan` | small feature math |

Live replay routing: **~8% of flows exit at Stage 1 as benign**,
**~81% are deep-scanned** (the remainder are IOC blocks) — and the
noise-suppression share grows as the SOC clicks "Mark Benign", because
feedback updates the suppressor (no retraining anywhere).

### Why JA4 works through encryption

The ClientHello is plaintext and every TLS stack picks ciphers,
extensions and signature algorithms in a characteristic way. JA4
compresses those choices into a stable, sortable fingerprint:

```
t13d1516h2_8daaf6152771_e5627efa2ab1
│ │ │  │  │      │          └─ sha256(sorted sig_algs + extensions)[:12]
│ │ │  │  │      └──────────── sha256(sorted cipher list)[:12]
│ │ │  │  └─────────────────── ALPN (h2 = HTTP/2)
│ │ │  │  └──────────────────── 16 extensions
│ │ │  └───────────────────────── 15 cipher suites offered
│ │ └──────────────────────────── SNI present as domain
│ └────────────────────────────── TLS 1.3
└──────────────────────────────── transport (t = TCP, q = QUIC)
```

Sorting before hashing makes the fingerprint stable across cipher
reordering; matching runs against the full string **and** the first two
parts as a prefix, so a malleable-C2 profile tweak still trips the wire.
ECH hides the SNI (the `d` becomes `00`) but not the client's handshake
choices — QUIC/ECH C2 is still detectable.

## 4. Stage-2 deep inference

For `deep_scan` flows the router:

1. encodes the packet sequence to `(1, 20, 1)`;
2. runs the **ONNX Runtime** (opset-17 export, parity max|Δ|=1.2e-07),
   falling back to TorchScript, then eager PyTorch;
3. takes `threatScore = 1 − P(Normal)` from the 7-class head;
4. enriches with **TLS entropy** (cipher/cert/extension entropy,
   handshake duration — `tls_entropy_analyzer.py`) and **temporal
   invariants** (IAT CV, burst/idle ratios, size autocorrelation,
   periodicity strength, Hurst exponent, fractal dimension —
   `temporal_invariant_features.py`);
5. emits a normalized alert consumed by every downstream engine.

## 5. Correlation — from alerts to an incident

`correlation/entityRiskEngine.py` keeps per-entity behavioral baselines
(Redis-backed) and detects:

* **C2 beaconing** — inter-arrival-time autocorrelation and periodicity
  strength (machine-driven callbacks have abnormally regular jitter);
* **east-west lateral movement** — remote-service ports (SMB 445, RDP
  3389) against internal peers with fan-out (T1021.002 / T1021.004);
* **internal scanning** — distinct-port fan-out (T1046);
* **exfiltration** — outbound-heavy byte asymmetry with high entropy
  (T1048.02).

Signals are fused into entity risk scores, an **attack graph** and a
**kill-chain timeline**, and every signal is mapped to MITRE ATT&CK by
`correlation/mitreMapper.py`. `assetIdentityEngine.py` attaches passive
identity (hostname, OS, AD user, asset role) so alerts read
"BR-WKS-014 operated by j.doe" instead of an IP.

**Shadow AI** (`correlation/shadowAiDetector.py`) is a first-class
detector: LLM endpoints have a distinctive token-streaming response
cadence and prompt-upload asymmetry; the provider table flags
unapproved services and separates harmless chat from document/code
exfiltration.

## 6. Deterministic AI narrator — the explanation layer

`evaluation/explainability/narrativeGenerator.py` +
`aiCopilot/incidentNarrator.py` fuse, with **zero external LLM calls**:

* model verdict + **attention weights** (which of the 20 sequence
  positions drove the decision — `runtime.attentionWeights()`);
* **SHAP-style feature attribution** (baseline perturbation in
  `flowExplainer.py`: contribution = original score − score with the
  feature zeroed; signed, ranked, challengeable);
* JA4 verdicts, PQC posture findings, identity context, MITRE mapping.

The output is a structured SOC narrative — headline, ordered evidence
paragraphs with real computed numbers, key findings, remediation guide
with exactly three steps — flagged `deterministic: true`: **identical
inputs replay byte-identically**, which is the audit requirement for
regulated enterprises and the reason nothing is "generated" prose.

The **NL query engine** (`aiCopilot/nlQueryEngine.py`) takes the same
approach to questions: keyword rules compile "show east-west traffic
from Guest zone" into a read-only ClickHouse `SELECT` — never free-form
SQL, never a hallucinated query.

## 7. Response — SOAR + SIEM/ITSM

* `response/soarEngine.py` — playbooks with two safety modes
  (auto-contain vs analyst-approval), quarantine via edge-sensor
  nftables/iptables or firewall/EDR hooks, automatic PCAP slicing,
  Slack/Teams/PagerDuty paging, append-only audit journal, rollback.
* `integrations/siemExporters.py` — CEF / LEEF / RFC5424 syslog,
  Splunk HEC, Elastic HTTP collectors, Jira + ServiceNow tickets.
* Threat intel: STIX/TAXII ingest feeding the IOC tables of Stage 1.

## 8. Multi-tenancy, sync, licensing

* **Tenancy** — every record carries `tenant_id`; the SOC API enforces
  RBAC roles (SuperAdmin / TenantAdmin / SOCAnalyst / Auditor) and
  returns 403 on cross-tenant access (test-covered).
* **DeltaSync** (`syncEngine/deltaSync.py`) — web and desktop analyst
  clients sync offline-first: Last-Writer-Wins on **client event time**
  + field-level merge (no side's keys are lost) + delete tombstones
  (an offline delete can never be resurrected by a stale push).
* **Licensing** (`licensing/licenseManager.py`) — Ed25519-signed
  canonical-JSON keys metering Gbps / sensors / retention / modules,
  validated 100% offline; see `docs/LICENSING.md`.

## 9. Scale topology

```
sensors (host-net, per zone)
   │ mTLS telemetry
   ▼
Redpanda (tenant-partitioned topics) ──▶ worker tier (HPA 3→24)
                                          │  Stage-1 triage
                                          │  Stage-2 deep scan (ONNX)
                                          ▼
FastAPI control plane (x2 in SaaS) ◀──── Redis (baselines)
   │  socHub · correlation · narrator · SOAR
   ├──▶ ClickHouse (warm analytics, NL queries)
   ├──▶ SIEM (CEF/LEEF) · Jira / ServiceNow
   └──▶ React SOC console (WS live stream)
```

Bench-shaped for 10 Gbps+ per site: Stage-1 triage keeps model work off
the bulk of flows, workers scale horizontally on Kafka partitions, and
per-entity baselines live in Redis so correlation is O(entity), not
O(flow).

## 10. Failure modes and how they degrade

| Failure | Behavior |
|---|---|
| ONNX runtime unavailable | TorchScript, then eager PyTorch — same weights, same verdicts |
| broker down | sensors spool to SQLite and replay |
| Redis down | correlation falls back to window-local baselines; API stays up (health reports `cache: disconnected`) |
| ClickHouse down | console dashboards stay live; NL query returns a clean error |
| license expired/over-capacity | gated endpoints return 402/403; detection core keeps running for the licensed scope |
