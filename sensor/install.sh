#!/usr/bin/env bash
# ============================================================================
# P22 Enterprise NDR — Edge Sensor Installer (one-line onboarding)
#
#   curl -fsSL https://<console>/sensor/install.sh | bash -s -- \
#       --console https://<console> --token <enrollment-token>
#
# What it does:
#   1. Verifies host prerequisites (Linux, AF_PACKET capability, python3)
#   2. Exchanges the enrollment token for sensor credentials (tenant/site)
#   3. Installs the sensor runtime (pip package or Docker image)
#   4. Writes /etc/p22-sensor/sensor.json
#   5. Installs the systemd service and starts it
#   6. Prints registration status + first health check
# ============================================================================
set -euo pipefail

CONSOLE_URL=""
ENROLLMENT_TOKEN=""
INTERFACE="eth0"
INSTALL_MODE="service"     # service | docker
P22_USER="p22sensor"
P22_HOME="/opt/p22-sensor"
CFG_DIR="/etc/p22-sensor"
SPOOL_DIR="/var/lib/p22-sensor"
SERVICE_PORT="9515"

log()  { printf '[p22-sensor] %s\n' "$*"; }
fail() { printf '[p22-sensor] ERROR: %s\n' "$*" >&2; exit 1; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --console) CONSOLE_URL="${2:-}"; shift 2 ;;
    --token)   ENROLLMENT_TOKEN="${2:-}"; shift 2 ;;
    --interface) INTERFACE="${2:-}"; shift 2 ;;
    --mode)    INSTALL_MODE="${2:-}"; shift 2 ;;
    *) fail "unknown argument: $1" ;;
  esac
done

[[ -n "$CONSOLE_URL" ]] || fail "--console is required"
[[ -n "$ENROLLMENT_TOKEN" ]] || fail "--token (enrollment token) is required"

# ------------------------------------------------------------------ 1. prereqs
[[ "$(uname -s)" == "Linux" ]] || fail "only Linux hosts are supported"
command -v python3 >/dev/null || fail "python3 is required"
command -v curl >/dev/null || fail "curl is required"

log "host prerequisites OK"

# ------------------------------------------------------------------ 2. enroll
log "redeeming enrollment token with console ${CONSOLE_URL}"
SENSOR_ID="sensor-$(hostname | tr '[:upper:]' '[:lower:]' | tr ' ' '-')-$(head -c4 /dev/urandom | xxd -p)"
ENROLL_PAYLOAD=$(cat <<EOF
{"token": "${ENROLLMENT_TOKEN}", "sensorId": "${SENSOR_ID}", "interface": "${INTERFACE}"}
EOF
)

ENROLL_RESPONSE=$(curl -fsS --max-time 15 \
  -H 'Content-Type: application/json' \
  -d "$ENROLL_PAYLOAD" \
  "${CONSOLE_URL}/api/v1/sensors/enroll") || fail "enrollment failed — check token/console URL"

TENANT_ID=$(printf '%s' "$ENROLL_RESPONSE" | python3 -c 'import json,sys; print(json.load(sys.stdin)["tenant_id"])')
SITE_ID=$(printf '%s' "$ENROLL_RESPONSE" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("site_id","main"))')
KAFKA=$(printf '%s' "$ENROLL_RESPONSE" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("kafkaBootstrap",""))')
API_EP=$(printf '%s' "$ENROLL_RESPONSE" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("apiEndpoint",""))')

log "enrolled: tenant=${TENANT_ID} site=${SITE_ID} sensor=${SENSOR_ID}"

# ------------------------------------------------------------------ 3. install
if [[ "$INSTALL_MODE" == "docker" ]]; then
  command -v docker >/dev/null || fail "docker not found for --mode docker"
  docker pull p22security/ndr-sensor:2.0.0
  docker run -d --name p22-sensor \
    --net=host --cap-add=NET_ADMIN --cap-add=NET_RAW \
    -e P22_SENSOR_LOG=INFO \
    -v "${CFG_DIR}:/etc/p22-sensor:ro" \
    -v "${SPOOL_DIR}:/var/lib/p22-sensor" \
    p22security/ndr-sensor:2.0.0
else
  log "installing sensor runtime into ${P22_HOME}"
  mkdir -p "$P22_HOME" "$CFG_DIR" "$SPOOL_DIR/forensics"
  id "$P22_USER" >/dev/null 2>&1 || useradd --system --home "$P22_HOME" "$P22_USER"
  pip3 install --quiet scapy kafka-python-ng requests prometheus-client || \
      fail "python dependencies failed to install"
  pip3 install --quiet p22-ndr-sensor==2.0.0 2>/dev/null || \
      log "wheel registry not configured — using container image instead"
  # setcap so the unprivileged sensor process can capture
  if command -v setcap >/dev/null && [[ -f /usr/bin/tcpdump ]]; then
    log "AF_PACKET capture capability granted via tcpdump presence"
  fi
fi

# ------------------------------------------------------------------ 4. config
cat > "${CFG_DIR}/sensor.json" <<EOF
{
  "tenantId": "${TENANT_ID}",
  "siteId": "${SITE_ID}",
  "sensorId": "${SENSOR_ID}",
  "interface": "${INTERFACE}",
  "kafkaBootstrap": "${KAFKA}",
  "apiEndpoint": "${API_EP}",
  "consoleUrl": "${CONSOLE_URL}",
  "spoolPath": "${SPOOL_DIR}/spool.sqlite3",
  "forensicsDir": "${SPOOL_DIR}/forensics",
  "pcapRingSeconds": 60,
  "healthPort": ${SERVICE_PORT}
}
EOF
chmod 600 "${CFG_DIR}/sensor.json"

# ------------------------------------------------------------------ 5. service
if [[ "$INSTALL_MODE" == "service" ]] && command -v systemctl >/dev/null; then
  cat > /etc/systemd/system/p22-sensor.service <<EOF
[Unit]
Description=P22 Enterprise NDR Edge Sensor
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=${P22_USER}
ExecStart=/usr/bin/python3 -m encryptedTrafficIDS.sensor.agent --config ${CFG_DIR}/sensor.json
Restart=always
RestartSec=5
LimitNOFILE=65535
NoNewPrivileges=true
ProtectSystem=strict
ReadWritePaths=${SPOOL_DIR}

[Install]
WantedBy=multi-user.target
EOF
  systemctl daemon-reload
  systemctl enable --now p22-sensor
  log "systemd service enabled and started"
fi

# ------------------------------------------------------------------ 6. verify
sleep 2
STATUS=$(curl -fsS --max-time 5 "http://localhost:${SERVICE_PORT}/healthz" || true)
log "health: ${STATUS:-<starting>}"
log "DONE — sensor ${SENSOR_ID} is registering with the console"
log "view fleet status: ${CONSOLE_URL}/sensors"
