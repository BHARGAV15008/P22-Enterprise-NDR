# Licensing Model & License Key Guide

P22 Enterprise NDR is commercial software licensed under the proprietary
EULA in the repository root (`LICENSE`). This guide explains the tiers,
what a license key meters, and how the offline validation works.

## 1. Tiers

| Tier | Aimed at | Typical scope |
|---|---|---|
| `trial` | Evaluations, POCs | 30-day evaluation key, SOAR auto-containment disabled by default |
| `standard` | Single-site mid-market | 1 site, ≤ 5 sensors, ≤ 2 Gbps, core modules |
| `professional` | Multi-site enterprise | Multi-site, ≤ 25 sensors, ≤ 10 Gbps, add-on modules |
| `enterprise` | MSSP / large estate | Per-end-customer tenants, 10 Gbps+ per site, all modules, MSSP terms |

## 2. What a license key meters

Every key is an Ed25519-signed JSON document that caps four dimensions
(see `licensing/licenseManager.py`):

```python
ALL_MODULES = ("core", "pqc_audit", "shadow_ai", "soar", "siem_export", "attack_graph")
ALL_TIERS   = ("trial", "standard", "professional", "enterprise")
```

| Dimension | Field | Enforcement point |
|---|---|---|
| Bandwidth | `maxThroughputGbps` | SOC hub rejects telemetry beyond licensed Gbps (`_estimateGbps`) |
| Sensor fleet | `maxSensors` | Sensor enrollment-token minting is capped per tenant |
| Retention | `retentionDays` | ClickHouse/OpenSearch TTL configuration at deploy time |
| Add-on modules | `modules` | `requireModule()` gate on PQC audit, Shadow AI monitor, SOAR automation, SIEM export, attack graph |

## 3. How offline validation works

```
configs/licensing/license_signing_key.pem        (PRIVATE — stays with you, the vendor)
configs/licensing/license_signing_public.pem    (public — ships inside the product)

generateLicense(...)  ──sign──▶  { "license": {...}, "signature": base64 }
verifyLicenseDocument(...)     ──verify──▶  OK / LicenseError (tampered, expired, over-capacity)
```

* **Ed25519** (RFC 8032) — small, fast signatures; verification takes
  microseconds and runs entirely on the customer's host.
* **Canonical JSON payload** — the signed bytes are a canonical
  re-serialization, so any edit of a field (e.g. bumping the Gbps cap)
  breaks the signature.
* **No phone-home.** The product never contacts a license server;
  air-gapped deployments validate keys locally. Expiry is checked
  against the host clock with a strict mode for regulated audits.
* **Key rotation** — issue new keys signed with the new key pair and
  ship the new public PEM in a product update; old keys remain valid
  until their own expiry.

## 4. Issuing and verifying a key

```bash
# One-time: create the signing key pair
python -m encryptedTrafficIDS.licensing.licenseManager init-keys

# Issue a 10 Gbps / 25-sensor / 365-day professional key for tenant acme
python -m encryptedTrafficIDS.licensing.licenseManager issue \
    --tenant acme --tier professional \
    --gbps 10 --sensors 25 --days 365 \
    --modules pqc_audit,shadow_ai,soar,siem_export \
    --out acme.license

# Verify (customer-side, offline)
python -m encryptedTrafficIDS.licensing.licenseManager verify --file acme.license
```

Runtime enforcement in the API is automatic: the SOC hub calls
`verifyLicenseDocument` on startup and `requireModule` /
`requireTenantScope` on every gated endpoint, so a tenant without the
`shadow_ai` module gets a clean HTTP 402/403 rather than a broken page.

## 5. Selling to other companies (MSSP shape)

1. Sign an **MSSP license** (see EULA §4) — it legally permits operating
   the platform for third parties and meters per-end-customer tenants.
2. Deploy the `saas` profile (`./deploy.sh --profile saas`) — multi-tenant
   control plane with per-tenant namespacing on every record.
3. Issue one license per end customer; onboard each with its own
   `tenantId`, JWT RBAC roles, and sensor enrollment tokens.
4. Each end customer's data stays namespaced and exportable
   (`deltaSync` tombstone-safe records) — required for GDPR-style
   "right to erasure" requests against a shared deployment.

## 6. What is NOT license-restricted

The deterministic AI narrative engine, the SOC console, and the
detection model itself are **core** — every tier gets them. There is no
per-alert or per-incident pricing, and no telemetry ever leaves the
licensed deployment.
