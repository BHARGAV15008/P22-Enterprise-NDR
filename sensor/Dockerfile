# P22 Enterprise NDR — Edge Sensor Container
# Runs the capture agent with AF_PACKET access to the SPAN/TAP interface.
FROM python:3.12-slim

LABEL org.opencontainers.image.title="P22 NDR Edge Sensor" \
      org.opencontainers.image.vendor="P22 Security" \
      org.opencontainers.image.version="2.0.0" \
      org.opencontainers.image.description="Edge capture agent for the P22 Enterprise NDR platform"

ENV PYTHONUNBUFFERED=1 \
    P22_SENSOR_LOG=INFO \
    SPOOL_DIR=/var/lib/p22-sensor \
    FORENSICS_DIR=/var/lib/p22-sensor/forensics

# libpcap for AF_PACKET capture; curl for health checks
RUN apt-get update && apt-get install -y --no-install-recommends \
        libpcap0.8 tcpdump curl tini \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install only the sensor's runtime dependencies (kept deliberately light)
RUN pip install --no-cache-dir scapy kafka-python-ng requests prometheus-client

# Copy the minimal sensor runtime from the product repository
COPY encryptedTrafficIDS/__init__.py            /app/encryptedTrafficIDS/__init__.py
COPY encryptedTrafficIDS/sensor/                /app/encryptedTrafficIDS/sensor/
COPY encryptedTrafficIDS/features/              /app/encryptedTrafficIDS/features/
COPY encryptedTrafficIDS/tenancy/               /app/encryptedTrafficIDS/tenancy/
COPY encryptedTrafficIDS/correlation/__init__.py /app/encryptedTrafficIDS/correlation/__init__.py

# Non-root cannot bind AF_PACKET; we use a dedicated group + setcap at install.
RUN useradd --system --uid 20010 --create-home p22sensor \
    && mkdir -p /var/lib/p22-sensor/forensics /etc/p22-sensor \
    && chown -R p22sensor:p22sensor /var/lib/p22-sensor

USER root
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD curl -sf http://localhost:9515/healthz || exit 1

ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["python", "-m", "encryptedTrafficIDS.sensor.agent", "--config", "/etc/p22-sensor/sensor.json"]
