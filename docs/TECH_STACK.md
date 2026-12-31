# P22 Enterprise NDR — Technology Stack

Complete inventory of languages, frameworks, model architecture, storage,
transport and tooling used across the platform, with the role each plays.

## 1. At a glance

| Layer | Technology | Version target |
|---|---|---|
| Core language | Python | 3.10 – 3.12 |
| Deep learning | PyTorch (CPU/CUDA) | ≥ 2.2 |
| Optimized inference | ONNX Runtime (opset 17) + TorchScript | ≥ 1.17 |
| Web framework | FastAPI + Uvicorn | ≥ 0.110 / ≥ 0.29 |
| SOC console | React + Vite + Tailwind CSS | 18.3 / 5.4 / 3.4 |
| Classic stack (air-gapped mode) | Python stdlib ThreadingHTTPServer | 3.12 |
| Streaming bus | Kafka-compatible (Redpanda) + Redis Streams + in-process bus | Redpanda ≥ 24.x |
| Hot store | Redis | ≥ 7 |
| Warm analytics | ClickHouse | ≥ 24.3 |
| Forensics index | OpenSearch (optional in compose) | 2.13 |
| Relational/spool | SQLite | stdlib |
| Packaging | Docker / Docker Compose / Kubernetes (HPA+PDB) | Compose v2, K8s ≥ 1.27 |
| Testing | pytest / unittest | ≥ 7 |

## 2. Detection core (reused, unmodified — STRICT constraint)

| Component | File | Notes |
|---|---|---|
| Flagship model | `models/architectures/hybridCnnBiLstmAttention.py` | CNN → BiLSTM → Attention, 733,192 params; input `(batch, 20, 1)`; 7 classes (Normal, DoS, Probe, U2R, R2L, Malware, Botnet) |
| Trained checkpoint | `modelRegistry/bestModels/hybrid_cnn_bilstm_attention_best.pth` | raw state_dict, loaded `strict=True`; Darknet: 98.7% accuracy, F1-macro 0.965, MCC 0.972, ROC-AUC 0.999 |
| Reference pipeline | `pipelines/inferencePipeline/inferencePipeline.py` | schema authority for feature reshape (`unsqueeze(2)` → `(batch, seq, 1)`) |
| Runtime optimizer | `models/export/runtimeOptimizer.py` | ONNX (opset 17) + TorchScript export, numerical parity gate (max\|Δ\|=1.2e-07), fallback chain `onnxruntime → torchscript → eager` |

## 3. Scaling layer (wraps the model — never replaces it)

| Component | File | Role |
|---|---|---|
| 2-Stage Tiered Router | `pipelines/enterpriseInferenceRouter.py` | Stage 1 microsecond triage (JA4 IOC block, learned benign suppression, QUIC/ECH heuristics) → `fast_benign / ioc_block / deep_scan`; Stage 2 deep inference only for the remainder. Live replay: ~8% fast-path, ~81% deep-scan |
| TLS entropy features | `features/featureEngineering/tls_entropy_analyzer.py` | cipher/cert/extension entropy, handshake duration |
| Temporal invariants | `features/featureEngineering/temporal_invariant_features.py` | IAT CV, burst/idle ratios, size autocorrelation, periodicity, Hurst, fractal dimension |
| Noise suppressor | `correlation/noiseSuppressor.py` | learned benign patterns + analyst feedback loop, no retraining |

## 4. Encrypted-audit engines

| Engine | File | Capability |
|---|---|---|
| JA4 / JA4S / JA4H | `features/encryptedAudit/ja4Fingerprinter.py` | FoxIO-spec TLS + HTTP fingerprints from parsed metadata; known-C2 fingerprint table (Cobalt Strike, Meterpreter, Sliver seeds) |
| QUIC / ECH profiler | `features/encryptedAudit/quicEchProfiler.py` | HTTP/3 + Encrypted Client Hello detection; burst-signature C2 heuristics that work with SNI hidden |
| PQC posture auditor | `features/encryptedAudit/cryptoPostureAuditor.py` | passive crypto posture: static-RSA/ECDHE (quantum-vulnerable) vs ML-KEM/Kyber hybrid readiness, per-host compliance score |

## 5. Detection plane

| Engine | File | Capability |
|---|---|---|
| Entity risk | `correlation/entityRiskEngine.py` | per-entity baselines; C2 beaconing (IAT autocorrelation), east-west lateral movement, internal scanning, exfiltration; MITRE mapping |
| Identity/asset | `correlation/assetIdentityEngine.py` | passive attribution from DHCP/DNS/Kerberos/LDAP/syslog → hostname, OS, AD user, role |
| Shadow AI | `correlation/shadowAiDetector.py` | unauthorized LLM/GenAI usage: token-streaming cadence, upload asymmetry, provider table |
| MITRE mapper | `correlation/mitreMapper.py` | signal → ATT&CK technique/tactic |
| SOAR | `response/soarEngine.py` | playbooks, auto-contain vs approval, edge nftables/iptables isolation, firewall/EDR hooks, chat paging, PCAP slicing, append-only audit journal |
| Deterministic narrator | `evaluation/explainability/narrativeGenerator.py` + `aiCopilot/incidentNarrator.py` | 100% on-prem incident narratives from attention + SHAP-style attribution + JA4 + PQC + identity — zero external LLM |
| NL query | `aiCopilot/nlQueryEngine.py` | keyword-rules → read-only ClickHouse SELECT (no LLM, no hallucination) |

## 6. Data plane

| Component | File | Role |
|---|---|---|
| Edge sensor agent | `sensor/agent.py` | AF_PACKET/libpcap passive capture, JA4 at the edge, SQLite spool, 60s PCAP ring buffer, mTLS telemetry |
| Telemetry schemas | `dataLoaders/streaming/telemetrySchemas.py` | versioned wire schemas, tenant-partitioned topics |
| Kafka consumer worker | `dataLoaders/streaming/kafkaTelemetryConsumerWorker.py` | container entry point for the scale-out worker tier |
| Redis Streams / local bus | `dataLoaders/streaming/redisStreamConsumer.py`, `LocalTelemetryBus` | lighter transports for single-node/small sites |
| DeltaSync | `syncEngine/deltaSync.py` | offline-first LWW + field-level merge + delete tombstones (SQLite-backed) for web/desktop analyst clients |

## 7. Control plane & console

| Component | File | Role |
|---|---|---|
| SOC hub | `api/socHub.py` | tenant-stack orchestration singleton, license gates, WebSocket broadcast |
| SOC routes | `api/soc_routes.py` | 26 multi-tenant endpoints under `/api/v1/soc/*` (RBAC: SuperAdmin / TenantAdmin / SOCAnalyst / Auditor) |
| Detection API | `api/threat_detection_api.py` | FastAPI app; strict-loads the checkpoint; mounts the built console at `/` and `/console` |
| Zero-dep server | `api/ndr_server.py` | stdlib ThreadingHTTPServer variant for air-gapped installs |
| Auth | `auth/unifiedAuth.py`, `tenancy/` | JWT RBAC, tenant/site/sensor context, enrollment tokens |
| Licensing | `licensing/licenseManager.py` | Ed25519 offline keys: Gbps / sensors / retention / modules |
| Console | `frontend/src/*` | React 18 dark SOC console: live threat stream, attack graph, investigation drawer (AI narrative + MITRE + 1-click quarantine + PCAP), Crypto & PQC, Shadow AI, sensors |
| SIEM/ITSM | `integrations/siemExporters.py`, `integrations/` | CEF/LEEF/RFC5424, Splunk HEC, Elastic HTTP, Jira, ServiceNow |
| Threat intel | `integrations/` | STIX/TAXII ingest, IOC matching |

## 8. Observability & operations

* **Prometheus + Grafana** — API/worker/sensor metrics (deployment/docker/monitoring)
* **Health surface** — `GET /health` (model loaded, cache, latency, memory), sensor heartbeats
* **Drift & active learning** — `mlops/driftDetector.py`, `mlops/activeLearning.py`
* **Simulator** — `scripts/simulate_enterprise_network.py` (standalone or `--api` against a live server; 7-scenario verdict gate, JSON report)
* **One-command deploy** — `deploy.sh` (local / `--profile saas` / `--profile onprem` / `--with-sensor` / `--simulate`)
* **Kubernetes** — `deployment/kubernetes/` (HPA 3→24 workers, PDB for 10 Gbps+)

## 9. Why these choices

* **PyTorch + ONNX Runtime** — the trained checkpoint stays the single source of truth; ONNX gives 2-4x CPU inference for the deep-scan tier with a TorchScript fallback, and export is parity-gated so behavior never changes.
* **Redpanda over classic Kafka** — Kafka-API compatible, single binary, no ZooKeeper/JVM tuning in customer environments; `LocalTelemetryBus` and Redis Streams cover small sites without a broker.
* **SQLite at the edge** — zero-config spooling that survives sensor reboots; everything upstream is replaceable.
* **ClickHouse for analytics** — columnar scans over per-tenant partitions for the NL query engine and 90-day dashboards.
* **stdlib HTTP fallback** (`ndr_server.py`) — even a no-Docker regulated host can run the console.
* **Deterministic narrator instead of a hosted LLM** — auditability for regulated customers, zero data egress, and narratives that replay byte-identically in court.

## 10. Requirements

Core runtime dependencies are in `requirements.txt` (torch, numpy, pandas,
scikit-learn, fastapi, uvicorn, redis, confluent-kafka, cryptography,
scapy, stix2, …). The console build needs Node ≥ 20 (`frontend/`).
Optional extras (pyshark, h5py, geopandas) enable niche ingest and
geo-enrichment paths.
