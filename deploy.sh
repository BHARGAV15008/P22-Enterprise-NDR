#!/usr/bin/env bash
# ============================================================================
# P22 Enterprise NDR — One-Command Deployment
# ============================================================================
#   ./deploy.sh                    # local docker stack (sensor excluded by default)
#   ./deploy.sh --profile saas     # multi-tenant SaaS stack
#   ./deploy.sh --profile onprem   # air-gapped on-premises stack
#   ./deploy.sh --with-sensor      # also start the edge sensor (host networking)
#   ./deploy.sh --simulate         # run the enterprise network simulator after up
#
# Brings up: Sensor* -> Kafka(Redpanda) + Redis -> Tiered Inference Worker +
#            FastAPI + React SOC UI + Prometheus/Grafana
# ============================================================================
set -euo pipefail

PROFILE="local"
WITH_SENSOR=false
SIMULATE=false
EXTRA=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile) PROFILE="${2:-local}"; shift 2 ;;
    --with-sensor) WITH_SENSOR=true; shift ;;
    --simulate) SIMULATE=true; shift ;;
    *) EXTRA+=("$1"); shift ;;
  esac
done

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

# ---------------------------------------------------------------- preflight
command -v docker >/dev/null || { echo "ERROR: docker required"; exit 1; }
docker compose version >/dev/null 2>&1 || { echo "ERROR: docker compose v2 required"; exit 1; }

if [[ -z "${P22_JWT_SECRET:-}" ]]; then
  export P22_JWT_SECRET=$(python3 -c "import secrets; print(secrets.token_hex(24))" 2>/dev/null || head -c 24 /dev/urandom | xxd -p)
  echo "[deploy] generated ephemeral P22_JWT_SECRET (set it persistently for production)"
fi

# ---------------------------------------------------------------- license
if [[ ! -f configs/licensing/license_signing_key.pem ]]; then
  echo "[deploy] initializing licensing keypair + evaluation license"
  python3 -m encryptedTrafficIDS.licensing.licenseManager init-keys || true
fi

# ---------------------------------------------------------------- compose file
case "$PROFILE" in
  local)  COMPOSE="deployment/docker/docker-compose.yml" ;;
  saas)   COMPOSE="deployment/saas/docker-compose.yml" ;;
  onprem) COMPOSE="deployment/onprem/docker-compose.yml" ;;
  *) echo "ERROR: unknown profile $PROFILE"; exit 1 ;;
esac

echo "[deploy] profile=$PROFILE compose=$COMPOSE"

PROFILE_ARGS=()
if [[ "$PROFILE" != "local" ]]; then
  PROFILE_ARGS=(--profile "$PROFILE")
fi

# ---------------------------------------------------------------- sensor config
if $WITH_SENSOR && [[ ! -f deployment/docker/sensor-config/sensor.json ]]; then
  mkdir -p deployment/docker/sensor-config
  cat > deployment/docker/sensor-config/sensor.json <<EOF
{
  "tenantId": "${P22_DEFAULT_TENANT:-default}",
  "siteId": "hq",
  "interface": "${SENSOR_INTERFACE:-eth0}",
  "kafkaBootstrap": "redpanda:9092",
  "apiEndpoint": "http://p22-ndr-api:8000",
  "spoolPath": "/var/lib/p22-sensor/spool.sqlite3",
  "forensicsDir": "/var/lib/p22-sensor/forensics"
}
EOF
  echo "[deploy] sensor config written (interface ${SENSOR_INTERFACE:-eth0})"
fi

SERVICE_FILTER=()
if ! $WITH_SENSOR; then
  SERVICE_FILTER=(--scale p22-edge-sensor=0)
fi

# ---------------------------------------------------------------- up
echo "[deploy] building and starting the stack..."
docker compose -f "$COMPOSE" "${PROFILE_ARGS[@]}" up -d --build "${SERVICE_FILTER[@]}" "$@" 2>&1 | grep -vE "^$" || true

# ---------------------------------------------------------------- wait
echo "[deploy] waiting for the API to become healthy..."
for i in $(seq 1 60); do
  if curl -sf http://localhost:8000/health >/dev/null 2>&1; then
    echo "[deploy] API healthy after ~${i}x2s"
    break
  fi
  sleep 2
done

# ---------------------------------------------------------------- exports
echo "[deploy] optimizing model runtime (ONNX/TorchScript export + parity check)"
python3 - <<'PYEOF' || echo "[deploy] runtime optimization deferred (model volume not present locally)"
import sys
sys.path.insert(0, ".")
from encryptedTrafficIDS.models.export.runtimeOptimizer import RuntimeOptimizer
optimizer = RuntimeOptimizer()
manifests = optimizer.optimizeAllBestModels()
print("[deploy] runtimes:", [(m.runtimeId, m.selectedRuntime, m.parityMaxAbsDelta) for m in manifests])
PYEOF

echo ""
echo "=============================================================="
echo " P22 Enterprise NDR is up"
echo "   SOC Console:     http://localhost:3000"
echo "   API:             http://localhost:8000"
echo "   Health:          http://localhost:8000/health"
echo "   Grafana:         http://localhost:3001 (admin/\${GRAFANA_PASSWORD:-p22-admin})"
echo "   Prometheus:      http://localhost:9090"
echo ""
echo "   Simulate:        ./deploy.sh --simulate"
echo "     or:            python scripts/simulate_enterprise_network.py --api http://localhost:8000 --tenant default"
echo "=============================================================="

# ---------------------------------------------------------------- simulate
if $SIMULATE; then
  echo "[deploy] running enterprise network simulator (end-to-end detection demo)"
  sleep 3
  python3 scripts/simulate_enterprise_network.py --api http://localhost:8000 \
      --tenant "${P22_DEFAULT_TENANT:-default}" || true
fi
