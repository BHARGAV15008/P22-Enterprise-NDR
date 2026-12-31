# Changelog

All notable changes to P22 Enterprise NDR. Dates are UTC.

## [2.0.0] — 2026-12-30

Commercial multi-tenant NDR release — the P22 encrypted-traffic IDS
upgraded to an enterprise platform **without retraining or touching the
flagship model**.

### Added — enterprise detection plane
- **2-Stage Tiered Inference Router** (`pipelines/enterpriseInferenceRouter.py`):
  Stage-1 microsecond triage (JA4 IOC block, learned benign suppression,
  QUIC/ECH heuristics) feeding Stage-2 deep inference through the
  ONNX/TorchScript optimized runtime; batch/async execution for
  10 Gbps+ mirrored traffic.
- **Encrypted-audit engines** (`features/encryptedAudit/`): JA4/JA4S/JA4H
  fingerprinting (FoxIO spec) with a maintained C2 fingerprint table;
  QUIC/HTTP3 + Encrypted-Client-Hello profiler with burst-signature C2
  heuristics that work with SNI hidden; passive **post-quantum crypto
  posture auditor** (static-RSA/ECDHE vs ML-KEM/Kyber hybrid, per-host
  compliance score).
- **Correlation suite** (`correlation/`): per-entity risk engine (C2
  beaconing via IAT autocorrelation, east-west lateral movement,
  internal scanning, exfiltration), passive identity/asset attribution
  (DHCP/DNS/Kerberos/LDAP/syslog), learned noise suppression with SOC
  analyst feedback loop, **Shadow AI detector** (unauthorized LLM usage:
  token-streaming cadence, upload asymmetry, provider table), MITRE
  ATT&CK mapper, attack graph + kill-chain timeline.
- **Deterministic AI incident narrator** (`evaluation/explainability/`,
  `aiCopilot/`): 100% on-prem investigation narratives from attention
  weights + SHAP-style gradient attribution + JA4/PQC/identity evidence,
  with a remediation guide; byte-identical replay for audits, zero
  external LLM calls. Plus a read-only **natural-language query engine**
  that compiles keyword questions into ClickHouse SELECTs.
- **SOAR engine** (`response/soarEngine.py`): playbooks with
  auto-contain vs analyst-approval modes, edge nftables/iptables host
  quarantine, firewall/EDR hooks, chat paging, automatic PCAP slicing,
  append-only audit journal, rollback.

### Added — platform
- **Distributed edge sensors** (`sensor/`): passive AF_PACKET/libpcap
  capture, JA4 computed at the edge, SQLite spooling, 60-second PCAP
  ring buffer, mTLS telemetry, one-line install with enrollment tokens.
- **Streaming data plane** (`dataLoaders/streaming/`): versioned
  tenant-partitioned telemetry schemas; Kafka (Redpanda), Redis Streams
  and in-process transports; worker-tier container entry point.
- **Runtime optimizer** (`models/export/runtimeOptimizer.py`): ONNX
  opset-17 + TorchScript export of the existing checkpoint with a
  numerical parity gate (max|Δ|=1.2e-07) and fallback chain.
- **Multi-tenancy & licensing**: JWT RBAC roles, tenant/site/sensor
  context, **Ed25519 offline license keys** metering Gbps / sensors /
  retention / add-on modules.
- **Integrations** (`integrations/`): CEF/LEEF/RFC5424 SIEM export,
  Splunk HEC, Elastic HTTP, Jira + ServiceNow ticketing, STIX/TAXII
  threat-intel ingest.
- **SOC console** (`frontend/`): React 18 + Tailwind dark UI — live
  threat stream, host leaderboard, east-west attack graph, investigation
  drawer (AI narrative + MITRE + one-click quarantine + PCAP download),
  Crypto & PQC posture, Shadow AI monitor, sensor fleet + onboarding,
  license meter; WebSocket live updates.
- **DeltaSync engine** (`syncEngine/`): offline-first LWW + field-level
  merge + delete tombstones for web/desktop analyst clients.
- **Deployment**: `deploy.sh` one-command with local / SaaS / air-gapped
  onprem profiles; Kubernetes HPA (3→24 workers) + PDB; simulator
  `scripts/simulate_enterprise_network.py` with a 7-scenario PASS/FAIL
  verdict gate and JSON report.

### Fixed
- Model loader in `api/threat_detection_api.py`: loads raw state_dict
  checkpoints `strict=True` into the correct
  `HybridCnnBiLstmAttention` architecture (733,192 params) and reshapes
  features per the InferencePipeline schema (`unsqueeze(2)` →
  `(batch, seq, 1)`).
- `syncEngine/deltaSync.py`: LWW now stamps **client event time** on
  record creation so late-arriving delete tombstones are never swallowed
  by server receive time.
- `aiCopilot/incidentNarrator.py`: rewritten to the narrative contract
  (executive summary, exactly-three remediation steps, MITRE
  normalization, ClickHouse SQL emission).
- `integrations/__init__.py`: missing `SIEMExporter` /
  `ThreatIntelMatch` / `ThreatIntelService` exports restored.

### Documentation & release assets (this build)
- `README.md` rewritten (live screenshots, quick start, verified
  results, positioning, repo map).
- Added `LICENSE` (commercial EULA), `docs/LICENSING.md`,
  `docs/TECH_STACK.md`, `docs/ARCHITECTURE.md`, `SECURITY.md`,
  `CONTRIBUTING.md`, `.gitignore`, refreshed `deployment/saas/` and
  `deployment/onprem/` compose profiles.
- Fresh console screenshot set (`docs/screenshots/`).

## [1.5.0] — 2026-12-05
- Initial enterprise upgrade pass: 7-component productization
  (tiered router, JA4 engine, narrator, SOAR stubs, licensing, console).

## [1.0.0] — 2025 (P22 research baseline)
- `HybridCnnBiLstmAttention` flagship model trained on CIC-Darknet2020:
  98.7% accuracy, F1-macro 0.965, MCC 0.972, ROC-AUC 0.999.
- InferencePipeline, dataLoaders, feature engineering (TLS entropy,
  temporal invariants), CLI, training pipeline, notebooks.
