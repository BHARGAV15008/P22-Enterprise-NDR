# Contributing to P22 Enterprise NDR

Thanks for helping harden and extend the platform. This repo has one hard
rule up front: **the trained model is frozen.**

## Non-negotiable constraints

1. `models/architectures/hybridCnnBiLstmAttention.py` — the flagship
   architecture is **never modified**.
2. `modelRegistry/bestModels/*.pth` — trained checkpoints are **never
   retrained or replaced** in a PR. Detection improvements land in the
   engines *around* the model (JA4 tables, heuristics, correlation,
   suppression), not in the weights.
3. `pipelines/inferencePipeline/inferencePipeline.py` is the schema
   authority — any new feature path must produce the same
   `(batch, seqLen=20, inputDim=1)` input contract.
4. No placeholders, no TODO/FIXME comments, no stubbed functions in
   shipped modules. Every module must import cleanly and be exercised
   by a test or the simulator.

## Development setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# console (Node >= 20)
cd frontend && npm install && npm run build   # base path is /console/

# run the test suite — must be green before any PR
python -m pytest tests/ -q

# end-to-end sanity — must print OVERALL: PASS
python scripts/simulate_enterprise_network.py
```

## Where things live

| I want to… | Touch |
|---|---|
| add a detector / correlation signal | `correlation/`, keep MITRE mapping in `mitreMapper.py` |
| extend JA4 threat tables | `features/encryptedAudit/ja4Fingerprinter.py` (`KNOWN_MALICIOUS_JA4`) |
| add a SOAR playbook / integration | `response/soarEngine.py`, `integrations/` |
| change console UI | `frontend/src/` (React + Tailwind, dark theme) |
| add an API endpoint | `api/soc_routes.py` (must be tenant-scoped + RBAC-gated) |
| tune deployment | `deployment/`, `deploy.sh` |
| update detection *display* only | `evaluation/explainability/` (narrative must stay deterministic — same input ⇒ byte-identical output) |

## Pull-request checklist

- [ ] `pytest tests/ -q` — 26/26 green
- [ ] simulator verdict gate: `OVERALL: PASS` (7/7)
- [ ] new code has no placeholders; imports verified
- [ ] console changes: `npm run build` succeeds and screenshots updated in `docs/screenshots/` if views changed
- [ ] docs touched where behavior changed (`README.md`, `docs/*.md`)
- [ ] security-relevant changes described in `SECURITY.md` terms (authz, transport, containment)
- [ ] commits follow `type(scope): summary` (e.g. `feat(correlation): cryptomining pool cadence detector`)

## Testing expectations

* **Unit** — every engine gets at least one behavior test
  (`tests/test_*`). Correlation detectors must include both a
  true-positive attack replay and a benign suppression case.
* **Contract** — the deterministic narrator and the SOC REST endpoints
  have schema contracts (`executive_summary`, `remediation_steps`,
  `clickhouse_sql`, tenant scoping); don't break them silently.
* **End-to-end** — the simulator is the acceptance gate; a PR that makes
  any scenario FAIL will not merge.

## Code style

* Python: type hints on public functions, dataclasses for payloads,
  `camelCase` for wire/JSON fields (matches the existing telemetry
  schemas), `snake_case` for Python identifiers.
* Keep modules importable standalone — no import-time network or GPU
  initialization at module scope.
* Prefer deterministic code paths; anything nondeterministic (random
  seeds, time-based tests) must be pinned.
