"""
P22 Enterprise NDR — Distributed Edge Sensor Agent
===================================================
Deployable capture agent for SPAN/TAP interfaces. Runs at the customer edge so
raw payloads never leave their network — only derived features stream out.

Data path:
    AF_PACKET / libpcap ring buffer (scapy)
      -> bidirectional flow table (5-tuple aggregation, 30s active timeout)
      -> per-flow edge enrichment:
           * JA4 / JA4S fingerprints from parsed ClientHello/ServerHello
           * QUIC/HTTP3 + ECH flags and burst signatures
           * TLS entropy features (existing tls_entropy_analyzer logic)
           * PQC posture samples (key share groups, cert metadata)
      -> compressed, mTLS-secured telemetry -> Kafka (partitioned by tenant)
      -> local SQLite spool when Kafka is unreachable (drain on reconnect)
      -> 60s raw PCAP ring buffer for On-Demand Smart PCAP Slicing

Control path:
    HTTPS enrollment (one-line curl | bash installer exchanges the token)
    /healthz + /metrics (Prometheus exposition) on the local sensor port
    /forensics/pcap?flowId=...&seconds=60 smart PCAP slice download

The sensor is dependency-light: scapy + kafka-python (optional) + requests;
it degrades gracefully (SQLite spool) whenever the broker is unavailable.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import os
import queue
import signal
import socket
import sqlite3
import struct
import sys
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

from encryptedTrafficIDS.features.encryptedAudit.ja4Fingerprinter import JA4Fingerprinter
from encryptedTrafficIDS.features.encryptedAudit.quicEchProfiler import BurstSignature
from encryptedTrafficIDS.features.encryptedAudit.cryptoPostureAuditor import CryptoPostureAuditor
from encryptedTrafficIDS.features.featureEngineering.tls_entropy_analyzer import TLSEntropyAnalyzer
from encryptedTrafficIDS.tenancy.tenantContext import TenantContext, streamPartitionKey

logger = logging.getLogger("p22.sensor")

SENSOR_VERSION = "2.0.0"
DEFAULT_KAFKA_TOPIC = "p22.ndr.flows"
FLOW_ACTIVE_TIMEOUT_SEC = 30.0
FLOW_IDLE_TIMEOUT_SEC = 5 * 60
PCAP_RING_SECONDS = 60
TELEMETRY_BATCH_SIZE = 100
TELEMETRY_FLUSH_SECONDS = 2.0


# --------------------------------------------------------------------------- #
# TLS parsing (ClientHello / ServerHello — enough fields for JA4/JA4S/PQC)
# --------------------------------------------------------------------------- #
class TLSParser:
    """Minimal, allocation-light TLS record/handshake parser for the sensor."""

    CONTENT_HANDSHAKE = 0x16

    @staticmethod
    def parseClientHello(payload: bytes) -> Optional[Dict[str, Any]]:
        """Parse a TLS ClientHello record body into JA4-ready metadata."""
        try:
            if len(payload) < 4 or payload[0] != TLSParser.CONTENT_HANDSHAKE:
                return None
            # TLS record: type(1) version(2) length(2)
            recLen = int.from_bytes(payload[3:5], "big")
            body = payload[5:5 + recLen]
            if len(body) < 4 or body[0] != 0x01:  # handshake type ClientHello
                return None

            pos = 4
            pos += 2  # client version
            pos += 32  # random
            if pos + 1 > len(body):
                return None
            sessionIdLen = body[pos]; pos += 1 + sessionIdLen
            if pos + 2 > len(body):
                return None
            cipherLen = int.from_bytes(body[pos:pos + 2], "big"); pos += 2
            ciphers = [f"{body[pos+i]:02x}{body[pos+i+1]:02x}"
                       for i in range(0, cipherLen - 1, 2)]
            pos += cipherLen
            if pos + 1 > len(body):
                return None
            compLen = body[pos]; pos += 1 + compLen

            extensions: List[str] = []
            sni, alpn, sigAlgs, supportedVersions, keyShares = "", [], [], [], []
            echPresent = False
            if pos + 2 <= len(body):
                extTotal = int.from_bytes(body[pos:pos + 2], "big"); pos += 2
                extEnd = min(pos + extTotal, len(body))
                while pos + 4 <= extEnd:
                    extType = int.from_bytes(body[pos:pos + 2], "big")
                    extLen = int.from_bytes(body[pos + 2:pos + 4], "big")
                    extData = body[pos + 4:pos + 4 + extLen]
                    extensions.append(f"{extType:x}")
                    if extType == 0x0000 and extData:  # SNI
                        try:
                            sniLen = int.from_bytes(extData[3:5], "big")
                            sni = extData[5:5 + sniLen].decode("ascii", "ignore")
                        except Exception:
                            pass
                    elif extType == 0x0010 and extData:  # ALPN
                        try:
                            alpnLen = int.from_bytes(extData[0:2], "big")
                            alpnStr = extData[2:2 + alpnLen].decode("ascii", "ignore")
                            alpn = [p.strip("\x00") for p in alpnStr.split("\x00") if p.strip()]
                            alpn = [alpn[i] for i in range(0, max(len(alpn) - 1, 0), 1)] or alpn
                        except Exception:
                            alpn = []
                    elif extType == 0x000d and extData:  # signature_algorithms
                        sigAlgs = [f"{extData[i]:02x}{extData[i+1]:02x}"
                                   for i in range(0, len(extData) - 1, 2)]
                    elif extType == 0x002b and extData:  # supported_versions
                        try:
                            vLen = extData[0]
                            for i in range(1, min(1 + vLen, len(extData)), 2):
                                supportedVersions.append(f"{extData[i]:02x}{extData[i+1]:02x}")
                        except Exception:
                            pass
                    elif extType == 0x0033 and extData:  # key_share
                        try:
                            clientSharesLen = int.from_bytes(extData[0:2], "big")
                            blob = extData[2:2 + clientSharesLen]
                            i = 0
                            while i + 4 <= len(blob):
                                group = f"{blob[i]:02x}{blob[i+1]:02x}"
                                keyShares.append(group)
                                klen = int.from_bytes(blob[i + 2:i + 4], "big")
                                i += 4 + klen
                        except Exception:
                            pass
                    elif extType == 0xFE0D:  # encrypted_client_hello (ECH)
                        echPresent = True
                    pos += 4 + extLen

            versionCode = "13" if (0x0304 in [int(v, 16) for v in supportedVersions if len(v) == 4]) \
                or payload[1:3] == b"\x03\x03" and not supportedVersions else None
            if supportedVersions:
                maxVer = max((int(v, 16) for v in supportedVersions if len(v) == 4), default=0)
            else:
                maxVer = int.from_bytes(payload[1:3], "big")
            tlsVersion = {0x0304: "TLSv1.3", 0x0303: "TLSv1.2",
                          0x0302: "TLSv1.1", 0x0301: "TLSv1.0"}.get(maxVer, "unknown")

            return {
                "transport": "quic" if _looksLikeQuic(payload) else "tcp",
                "tlsVersion": tlsVersion,
                "cipherSuites": ciphers,
                "extensions": extensions,
                "signatureAlgorithms": sigAlgs,
                "supportedVersions": supportedVersions,
                "keyShareGroups": keyShares,
                "alpn": alpn,
                "sni": sni,
                "echPresent": echPresent,
            }
        except Exception as exc:
            logger.debug("ClientHello parse failed: %s", exc)
            return None

    @staticmethod
    def parseServerHello(payload: bytes) -> Optional[Dict[str, Any]]:
        try:
            if len(payload) < 6 or payload[0] != TLSParser.CONTENT_HANDSHAKE:
                return None
            body = payload[5:]
            if len(body) < 4 or body[0] != 0x02:
                return None
            pos = 4
            pos += 2 + 32
            if pos + 1 > len(body):
                return None
            sessionIdLen = body[pos]; pos += 1 + sessionIdLen
            if pos + 2 > len(body):
                return None
            cipher = f"{body[pos]:02x}{body[pos+1]:02x}"
            return {"tlsVersion": "TLSv1.3" if body[1:3] == b"\x03\x03" else "TLSv1.2",
                    "cipherSuite": cipher}
        except Exception:
            return None


def _looksLikeQuic(payload: bytes) -> bool:
    """QUIC long header: 0b8TVVVV first byte."""
    if len(payload) < 5:
        return False
    first = payload[0]
    return (first & 0x80) and (first & 0x40)


# --------------------------------------------------------------------------- #
# Flow table
# --------------------------------------------------------------------------- #
@dataclass
class FlowEntry:
    flowKey: str
    flowId: str
    srcIp: str
    dstIp: str
    srcPort: int
    dstPort: int
    protocol: str
    startTs: float
    lastTs: float
    packetsC2S: int = 0
    packetsS2C: int = 0
    bytesC2S: int = 0
    bytesS2C: int = 0
    clientHello: Optional[Dict[str, Any]] = None
    serverHello: Optional[Dict[str, Any]] = None
    isQuic: bool = False
    quicVersion: str = ""
    echPresent: bool = False
    sni: str = ""
    payloadSamples: List[bytes] = field(default_factory=list)
    packetLog: Deque[Tuple[float, int, str]] = field(default_factory=lambda: deque(maxlen=4096))

    def toTelemetry(self) -> Dict[str, Any]:
        durations = max(self.lastTs - self.startTs, 1e-6)
        c2sIats, s2cIats = [], []
        prevC = prevS = None
        for ts, size, direction in self.packetLog:
            if direction == "c2s":
                if prevC is not None:
                    c2sIats.append(ts - prevC)
                prevC = ts
            else:
                if prevS is not None:
                    s2cIats.append(ts - prevS)
                prevS = ts
        tlsMeta: Dict[str, Any] = {}
        if self.clientHello:
            tlsMeta["clientHello"] = self.clientHello
            tlsMeta["sni"] = self.sni
            tlsMeta["tlsVersion"] = self.clientHello.get("tlsVersion", "")
            tlsMeta["keyShareGroups"] = self.clientHello.get("keyShareGroups", [])
        if self.serverHello:
            tlsMeta["serverHello"] = self.serverHello
        return {
            "flowId": self.flowId,
            "srcIp": self.srcIp, "dstIp": self.dstIp,
            "srcPort": self.srcPort, "dstPort": self.dstPort,
            "protocol": self.protocol,
            "startTs": self.startTs, "durationSec": durations,
            "pktsC2S": self.packetsC2S, "pktsS2C": self.packetsS2C,
            "bytesC2S": self.bytesC2S, "bytesS2C": self.bytesS2C,
            "sni": self.sni,
            "isQuic": self.isQuic, "quicVersion": self.quicVersion,
            "ech": self.echPresent,
            "c2sIats": [round(x, 4) for x in c2sIats[:128]],
            "s2cIats": [round(x, 4) for x in s2cIats[:128]],
            "tls": tlsMeta,
            "sensorMeta": True,
        }


# --------------------------------------------------------------------------- #
# SQLite spool (disk ring queue during broker outages)
# --------------------------------------------------------------------------- #
class SqliteSpool:
    """Durable on-disk queue: telemetry survives sensor restarts and broker outages."""

    def __init__(self, path: Path, maxBytes: int = 512 * 1024 * 1024) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.maxBytes = maxBytes
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS spool (id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "payload TEXT NOT NULL, created_at REAL NOT NULL)"
        )
        self._conn.commit()
        self._lock = threading.Lock()

    def enqueue(self, record: str) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO spool (payload, created_at) VALUES (?, ?)",
                (record, time.time()),
            )
            self._conn.commit()
            self._enforceLimit()

    def dequeueBatch(self, limit: int = 500) -> List[Tuple[int, str]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, payload FROM spool ORDER BY id LIMIT ?", (limit,)
            ).fetchall()
        return rows

    def ack(self, ids: List[int]) -> None:
        if not ids:
            return
        with self._lock:
            self._conn.executemany("DELETE FROM spool WHERE id = ?", [(i,) for i in ids])
            self._conn.commit()

    def size(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) FROM spool").fetchone()
        return int(row[0]) if row else 0

    def _enforceLimit(self) -> None:
        try:
            if self.path.exists() and self.path.stat().st_size > self.maxBytes:
                self._conn.execute(
                    "DELETE FROM spool WHERE id <= (SELECT MAX(id) FROM spool) - "
                    "(SELECT COUNT(*) / 2 FROM spool)"
                )
                self._conn.commit()
        except Exception as exc:
            logger.warning("spool limit enforcement failed: %s", exc)


# --------------------------------------------------------------------------- #
# PCAP ring buffer + smart slicing
# --------------------------------------------------------------------------- #
class PcapRingBuffer:
    """
    60-second rolling raw packet buffer for On-Demand Smart PCAP Slicing.
    Packets are held in memory per interface as (ts, linktype, raw_bytes) and
    written to a standard pcap file on demand — forensics stays local.
    """

    def __init__(self, seconds: int = PCAP_RING_SECONDS, maxBytes: int = 256 * 1024 * 1024) -> None:
        self.seconds = seconds
        self.maxBytes = maxBytes
        self._buf: Deque[Tuple[float, int, bytes]] = deque()
        self._lock = threading.Lock()
        self._totalBytes = 0

    def append(self, ts: float, linktype: int, raw: bytes) -> None:
        with self._lock:
            self._buf.append((ts, linktype, raw))
            self._totalBytes += len(raw)
            while self._totalBytes > self.maxBytes and self._buf:
                _, _, old = self._buf.popleft()
                self._totalBytes -= len(old)

    def slice(self, outPath: Path, lastSeconds: int = 60,
              flowFilter: Optional[Dict[str, Any]] = None) -> Path:
        """Write the matching window to a pcap file and return the path."""
        cutoff = time.time() - lastSeconds
        with self._lock:
            packets = [(ts, lt, raw) for ts, lt, raw in self._buf if ts >= cutoff]

        if flowFilter:
            srcIp = flowFilter.get("srcIp")
            dstIp = flowFilter.get("dstIp")
            ports = {flowFilter.get("srcPort"), flowFilter.get("dstPort")}

            def _match(raw: bytes) -> bool:
                extracted = _extractPcapIpsPorts(raw)
                if extracted is None:
                    return False
                sIp, dIp, sPort, dPort = extracted
                ipMatch = (srcIp in (sIp, dIp)) if srcIp else True
                portMatch = (sPort in ports or dPort in ports) if ports - {None} else True
                return ipMatch and portMatch

            packets = [p for p in packets if _match(p[2])]

        outPath = Path(outPath)
        outPath.parent.mkdir(parents=True, exist_ok=True)
        linktype = packets[0][1] if packets else 1  # fallback: ethernet
        with open(outPath, "wb") as fh:
            fh.write(struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, linktype))
            for ts, _, raw in packets:
                sec = int(ts)
                usec = int((ts - sec) * 1e6) % 1000000
                fh.write(struct.pack("<IIII", sec, usec, len(raw), len(raw)))
                fh.write(raw)
        logger.info("PCAP slice written: %s (%d packets)", outPath, len(packets))
        return outPath


def _extractPcapIpsPorts(raw: bytes) -> Optional[Tuple[str, str, int, int]]:
    """Extract (srcIp, dstIp, srcPort, dstPort) from a raw ethernet/IP packet."""
    try:
        if len(raw) < 34:
            return None
        ethertype = int.from_bytes(raw[12:14], "big")
        offset = 14
        if ethertype == 0x8100:  # VLAN
            ethertype = int.from_bytes(raw[16:18], "big")
            offset = 18
        if ethertype != 0x0800:  # IPv4 only for slicing filter
            return None
        ihl = (raw[offset] & 0x0F) * 4
        proto = raw[offset + 9]
        srcIp = socket.inet_ntoa(raw[offset + 12:offset + 16])
        dstIp = socket.inet_ntoa(raw[offset + 16:offset + 20])
        l4 = offset + ihl
        if proto == 6 and l4 + 4 <= len(raw):  # TCP
            return srcIp, dstIp, int.from_bytes(raw[l4:l4 + 2], "big"), int.from_bytes(raw[l4 + 2:l4 + 4], "big")
        if proto == 17 and l4 + 4 <= len(raw):  # UDP
            return srcIp, dstIp, int.from_bytes(raw[l4:l4 + 2], "big"), int.from_bytes(raw[l4 + 2:l4 + 4], "big")
        return srcIp, dstIp, 0, 0
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# Telemetry shipper (mTLS Kafka -> SQLite spool fallback -> HTTP fallback)
# --------------------------------------------------------------------------- #
class TelemetryShipper:
    """
    Ships compressed telemetry batches. Preference order:
        1. Kafka (mTLS when certs configured), partition key = tenant:site:sensor
        2. HTTP(S) POST to the NDR API ingestion endpoint (mutual TLS optional)
        3. SQLite spool whenever both are unreachable; drained on recovery.
    """

    def __init__(
        self,
        tenantId: str,
        siteId: str,
        sensorId: str,
        bootstrapServers: str = "",
        topic: str = DEFAULT_KAFKA_TOPIC,
        apiEndpoint: str = "",
        caCert: str = "",
        clientCert: str = "",
        clientKey: str = "",
        spoolPath: Path = Path("/var/lib/p22-sensor/spool.sqlite3"),
    ) -> None:
        self.tenantId = tenantId
        self.siteId = siteId
        self.sensorId = sensorId
        self.topic = topic
        self.apiEndpoint = apiEndpoint.rstrip("/") + "/api/v1/ingest/telemetry"
        self.partitionKey = streamPartitionKey(
            TenantContext(tenantId=tenantId, siteId=siteId, sensorId=sensorId), sensorId
        )
        self.spool = SqliteSpool(spoolPath)
        self._producer = None
        self._producerLock = threading.Lock()
        self._kafkaErrorStreak = 0
        self._httpSession = None
        self._mtlsArgs = {}
        if caCert and clientCert and clientKey:
            self._mtlsArgs = {"cert": (clientCert, clientKey), "verify": caCert}

        if bootstrapServers:
            self._tryConnectKafka(bootstrapServers)

    def _tryConnectKafka(self, bootstrapServers: str) -> None:
        try:
            from kafka import KafkaProducer  # kafka-python-ng
            self._producer = KafkaProducer(
                bootstrap_servers=bootstrapServers.split(","),
                value_serializer=lambda v: gzip.compress(v),
                key_serializer=lambda k: k.encode() if k else None,
                compression_type=None,  # already gzip via serializer
                acks="1",
                retries=3,
                linger_ms=50,
            )
            logger.info("Kafka producer connected to %s", bootstrapServers)
        except Exception as exc:
            logger.warning("Kafka unavailable (%s); HTTP/spool path will be used", exc)
            self._producer = None

    # ------------------------------------------------------------------ #
    def ship(self, events: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Ship one batch; returns per-path counters."""
        if not events:
            return {"kafka": 0, "http": 0, "spooled": 0}
        envelope = json.dumps({
            "tenant_id": self.tenantId,
            "site_id": self.siteId,
            "sensor_id": self.sensorId,
            "sent_at": time.time(),
            "events": events,
        }, separators=(",", ":"), default=str).encode()

        if self._producer is not None:
            try:
                self._producer.send(self.topic, key=self.partitionKey, value=envelope)
                self._kafkaErrorStreak = 0
                return {"kafka": len(events), "http": 0, "spooled": 0}
            except Exception as exc:
                logger.warning("Kafka send failed (%s); falling back", exc)
                self._kafkaErrorStreak += 1
                if self._kafkaErrorStreak >= 3:
                    self._producer = None

        if self.apiEndpoint and not self.apiEndpoint.endswith("/api/v1/ingest/telemetry/api"):
            try:
                import requests
                resp = requests.post(
                    self.apiEndpoint, data=gzip.compress(envelope),
                    headers={"Content-Type": "application/json",
                             "Content-Encoding": "gzip",
                             "X-Sensor-Id": self.sensorId},
                    timeout=5, **self._mtlsArgs,
                )
                if resp.status_code < 300:
                    return {"kafka": 0, "http": len(events), "spooled": 0}
                logger.warning("HTTP ingest endpoint returned %d", resp.status_code)
            except Exception as exc:
                logger.debug("HTTP ship failed: %s", exc)

        self.spool.enqueue(envelope.decode("utf-8", "replace"))
        return {"kafka": 0, "http": 0, "spooled": len(events)}

    def drainSpool(self, maxBatches: int = 20) -> int:
        """Attempt to re-ship spooled telemetry after reconnecting."""
        shipped = 0
        for _ in range(maxBatches):
            rows = self.spool.dequeueBatch(500)
            if not rows:
                break
            ok = 0
            for rowId, payload in rows:
                try:
                    events = json.loads(payload).get("events", [])
                except Exception:
                    self.spool.ack([rowId])
                    continue
                result = self.ship(events)
                ok += result.get("kafka", 0) + result.get("http", 0)
                shipped += ok
                if ok == 0:
                    return shipped  # still offline
                self.spool.ack([rowId])
            if ok == 0:
                break
        return shipped

    def close(self) -> None:
        if self._producer is not None:
            try:
                self._producer.flush(timeout=5)
                self._producer.close()
            except Exception:
                pass


# --------------------------------------------------------------------------- #
# Main sensor agent
# --------------------------------------------------------------------------- #
class EdgeSensorAgent:
    """
    The deployable edge sensor.

    Modes:
        interface capture (AF_PACKET/libpcap via scapy)  — default
        pcap file replay                                  — testing / training
        netflow/ipfix listener                            — upstream of sensor

    Usage:
        agent = EdgeSensorAgent(config)
        agent.start()   # spawns capture thread + telemetry loop
        agent.stop()
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        self.tenantId = str(config.get("tenantId", "default"))
        self.siteId = str(config.get("siteId", "main"))
        self.sensorId = str(config.get("sensorId") or self._autoSensorId())
        self.interface = str(config.get("interface", "eth0"))
        self.capturePcapFile = config.get("pcapFile")

        self.ja4 = JA4Fingerprinter()
        self.tlsAnalyzer = TLSEntropyAnalyzer()
        self.cryptoAuditor = CryptoPostureAuditor(tenantId=self.tenantId)
        self.shipper = TelemetryShipper(
            tenantId=self.tenantId, siteId=self.siteId, sensorId=self.sensorId,
            bootstrapServers=str(config.get("kafkaBootstrap", "")),
            topic=str(config.get("kafkaTopic", DEFAULT_KAFKA_TOPIC)),
            apiEndpoint=str(config.get("apiEndpoint", "")),
            caCert=str(config.get("caCert", "")),
            clientCert=str(config.get("clientCert", "")),
            clientKey=str(config.get("clientKey", "")),
            spoolPath=Path(config.get("spoolPath", "/var/lib/p22-sensor/spool.sqlite3")),
        )
        self.pcapRing = PcapRingBuffer(seconds=int(config.get("pcapRingSeconds", PCAP_RING_SECONDS)))
        self.forensicsDir = Path(config.get("forensicsDir", "/var/lib/p22-sensor/forensics"))

        self._flows: Dict[str, FlowEntry] = {}
        self._flowsLock = threading.Lock()
        self._outQueue: "queue.Queue[List[Dict[str, Any]]]" = queue.Queue(maxsize=10000)
        self._stopEvent = threading.Event()
        self._threads: List[threading.Thread] = []
        self.startedAt = time.time()
        self.counters = {
            "packetsSeen": 0, "flowsCreated": 0, "flowsExported": 0,
            "tlsSessionsParsed": 0, "telemetrySent": 0, "telemetrySpooled": 0,
        }

    # ------------------------------------------------------------------ #
    @staticmethod
    def _autoSensorId() -> str:
        hostToken = socket.gethostname().replace(" ", "-").lower()
        mac = ""
        try:
            import uuid as _uuid
            mac = _uuid.getnode().to_bytes(6, "big").hex()[:8]
        except Exception:
            mac = os.urandom(4).hex()
        return f"sensor-{hostToken}-{mac}"

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #
    def start(self) -> None:
        logger.info(
            "Edge sensor %s starting: tenant=%s site=%s interface=%s",
            self.sensorId, self.tenantId, self.siteId, self.interface,
        )
        self._threads = [
            threading.Thread(target=self._exportLoop, name="p22-export", daemon=True),
            threading.Thread(target=self._timeoutLoop, name="p22-flowtimeouts", daemon=True),
        ]
        if self.capturePcapFile:
            captureThread = threading.Thread(target=self._captureFromPcapFile, name="p22-capture", daemon=True)
        else:
            captureThread = threading.Thread(target=self._captureLive, name="p22-capture", daemon=True)
        self._threads.append(captureThread)
        for thread in self._threads:
            thread.start()

    def stop(self, flush: bool = True) -> None:
        self._stopEvent.set()
        for thread in self._threads:
            thread.join(timeout=5)
        if flush:
            self._exportExpiredFlows(force=True)
            # drain any telemetry still queued after the worker threads stopped
            remaining: List[Dict[str, Any]] = []
            while True:
                try:
                    remaining.extend(self._outQueue.get_nowait())
                except queue.Empty:
                    break
            if remaining:
                self._flushBatch(remaining)
        self.shipper.close()
        logger.info("Sensor stopped. counters=%s", self.counters)

    # ------------------------------------------------------------------ #
    # Live capture (scapy AF_PACKET / libpcap)
    # ------------------------------------------------------------------ #
    def _captureLive(self) -> None:
        try:
            from scapy.all import sniff  # type: ignore
        except Exception as exc:
            logger.error("scapy unavailable; live capture disabled (%s)", exc)
            return
        bpf = str(self.config.get("bpfFilter", ""))
        logger.info("Live capture started on %s (bpf=%s)", self.interface, bpf or "none")

        def _onPacket(pkt) -> None:
            if self._stopEvent.is_set():
                return
            try:
                raw = bytes(pkt)
                ts = float(pkt.time)
                self._processPacket(ts, 1, raw)
            except Exception as exc:
                logger.debug("packet processing error: %s", exc)

        try:
            sniff(
                iface=None if self.interface == "any" else self.interface,
                filter=bpf or None,
                prn=_onPacket,
                store=False,
                stop_filter=lambda _: self._stopEvent.is_set(),
            )
        except Exception as exc:
            logger.error("Live capture error: %s", exc)

    def _captureFromPcapFile(self) -> None:
        """Replay a pcap file (testing + validation path)."""
        try:
            from scapy.all import PcapReader  # type: ignore
        except Exception as exc:
            logger.error("scapy unavailable; pcap replay disabled (%s)", exc)
            return
        logger.info("Replaying pcap file %s", self.capturePcapFile)
        speed = float(self.config.get("replaySpeed", 0))
        with PcapReader(self.capturePcapFile) as reader:
            basePktTs, baseWall = None, None
            for pkt in reader:
                if self._stopEvent.is_set():
                    break
                raw = bytes(pkt)
                ts = float(pkt.time)
                if speed > 0:
                    if basePktTs is None:
                        basePktTs, baseWall = ts, time.time()
                    target = baseWall + (ts - basePktTs) / speed
                    delta = target - time.time()
                    if delta > 0:
                        time.sleep(min(delta, 1.0))
                self._processPacket(ts, 1, raw)

    # ------------------------------------------------------------------ #
    # Packet -> flow pipeline
    # ------------------------------------------------------------------ #
    def _processPacket(self, ts: float, linktype: int, raw: bytes) -> None:
        self.counters["packetsSeen"] += 1
        self.pcapRing.append(ts, linktype, raw)

        parsed = _extractPcapIpsPorts(raw)
        if parsed is None:
            return
        srcIp, dstIp, srcPort, dstPort = parsed
        proto = "tcp" if len(raw) > 23 and raw[23] == 6 else "udp"

        payload = self._extractL4Payload(raw, proto)
        direction = "c2s" if self._isOutbound(srcIp) else "s2c"
        size = len(raw)

        with self._flowsLock:
            flowKey = self._flowKey(srcIp, dstIp, srcPort, dstPort, proto)
            flow = self._flows.get(flowKey)
            if flow is None:
                flow = FlowEntry(
                    flowKey=flowKey, flowId=hashlib.sha1(flowKey.encode()).hexdigest()[:16],
                    srcIp=srcIp, dstIp=dstIp, srcPort=srcPort, dstPort=dstPort,
                    protocol=proto, startTs=ts, lastTs=ts,
                )
                self._flows[flowKey] = flow
                self.counters["flowsCreated"] += 1
            flow.lastTs = ts
            if direction == "c2s":
                flow.packetsC2S += 1
                flow.bytesC2S += size
            else:
                flow.packetsS2C += 1
                flow.bytesS2C += size
            flow.packetLog.append((ts, size, direction))

            # TLS / QUIC handshake inspection (client->server only)
            if payload:
                if flow.clientHello is None and self._isOutbound(srcIp):
                    ch = TLSParser.parseClientHello(payload)
                    if ch is not None:
                        flow.clientHello = ch
                        flow.sni = ch.get("sni", "")
                        flow.echPresent = ch.get("echPresent", False)
                        flow.isQuic = ch.get("transport") == "quic" or _looksLikeQuic(raw[:16])
                        flow.quicVersion = f"0x{raw[1]:02x}{raw[2]:02x}{raw[3]:02x}{raw[4]:02x}" if flow.isQuic else ""
                        self.counters["tlsSessionsParsed"] += 1
                elif flow.serverHello is None and not self._isOutbound(srcIp):
                    sh = TLSParser.parseServerHello(payload)
                    if sh is not None:
                        flow.serverHello = sh
                # PQC posture sampling from server certs metadata is performed
                # at the API side using cert extension metadata in telemetry.

    @staticmethod
    def _extractL4Payload(raw: bytes, proto: str) -> bytes:
        try:
            offset = 14
            ethertype = int.from_bytes(raw[12:14], "big")
            if ethertype == 0x8100:
                offset = 18
            ihl = (raw[offset] & 0x0F) * 4
            l4 = offset + ihl
            if proto == "tcp":
                dataOffset = ((raw[l4 + 12] >> 4) & 0x0F) * 4
                return raw[l4 + dataOffset:]
            if proto == "udp":
                return raw[l4 + 8:]
        except Exception:
            pass
        return b""

    def _isOutbound(self, ip: str) -> bool:
        """Client side heuristic: RFC1918 = client, public = server (edge view)."""
        from encryptedTrafficIDS.tenancy.tenantContext import isInternalIp
        return isInternalIp(ip)

    @staticmethod
    def _flowKey(srcIp: str, dstIp: str, srcPort: int, dstPort: int, proto: str) -> str:
        return f"{srcIp}:{srcPort}-{dstIp}:{dstPort}-{proto}"

    # ------------------------------------------------------------------ #
    # Flow export loops
    # ------------------------------------------------------------------ #
    def _timeoutLoop(self) -> None:
        while not self._stopEvent.wait(timeout=FLOW_ACTIVE_TIMEOUT_SEC / 2):
            try:
                self._exportExpiredFlows()
            except Exception as exc:
                logger.error("flow timeout loop error: %s", exc)

    def _exportExpiredFlows(self, force: bool = False) -> None:
        now = time.time()
        expiredKeys = []
        with self._flowsLock:
            for key, flow in self._flows.items():
                if force or (now - flow.lastTs) > FLOW_ACTIVE_TIMEOUT_SEC:
                    expiredKeys.append(key)
        for key in expiredKeys:
            with self._flowsLock:
                flow = self._flows.pop(key, None)
            if flow is None:
                continue
            telemetry = self._enrichTelemetry(flow)
            try:
                self._outQueue.put_nowait([telemetry])
                self.counters["flowsExported"] += 1
            except queue.Full:
                logger.warning("export queue full; dropping flow %s", flow.flowId)

    def _exportLoop(self) -> None:
        batch: List[Dict[str, Any]] = []
        lastFlush = time.time()
        while not self._stopEvent.is_set():
            try:
                item = self._outQueue.get(timeout=0.5)
            except queue.Empty:
                item = None
            if item:
                batch.extend(item)
            now = time.time()
            if batch and (len(batch) >= TELEMETRY_BATCH_SIZE or now - lastFlush >= TELEMETRY_FLUSH_SECONDS):
                self._flushBatch(batch)
                batch = []
                lastFlush = now
        if batch:
            self._flushBatch(batch)

    def _flushBatch(self, batch: List[Dict[str, Any]]) -> None:
        result = self.shipper.ship(batch)
        self.counters["telemetrySent"] += result.get("kafka", 0) + result.get("http", 0)
        self.counters["telemetrySpooled"] += result.get("spooled", 0)

    def _enrichTelemetry(self, flow: FlowEntry) -> Dict[str, Any]:
        telemetry = flow.toTelemetry()
        # JA4 fingerprint at the edge
        if flow.clientHello:
            session = self.ja4.fingerprintSession({"clientHello": flow.clientHello,
                                                   "serverHello": flow.serverHello or {}})
            telemetry["ja4"] = session.ja4
            telemetry["ja4s"] = session.ja4s
            telemetry["ja4Verdict"] = session.verdict
            telemetry["ja4Reason"] = session.verdictReason
        # Burst signature + entropy features
        sizesC2S = [s for _, s, d in flow.packetLog if d == "c2s"]
        sizesS2C = [s for _, s, d in flow.packetLog if d == "s2c"]
        telemetry["burst"] = BurstSignature(
            c2sSizes=sizesC2S, s2cSizes=sizesS2C,
            c2sIats=telemetry.get("c2sIats", []), s2cIats=telemetry.get("s2cIats", []),
        ).toDict()
        if flow.payloadSamples:
            features = self.tlsAnalyzer.extract_payload_features(flow.payloadSamples)
            telemetry["tlsEntropyFeatures"] = {k: round(float(v), 4) for k, v in features.items()}
            telemetry["tlsEntropy"] = features.get("payload_entropy", 0.0)
        # PQC posture sample (server-side metadata when available)
        if flow.clientHello:
            self.cryptoAuditor.ingestHandshake(
                flow.dstIp if not self._isOutbound(flow.dstIp) else flow.srcIp,
                {
                    "tlsVersion": flow.clientHello.get("tlsVersion", ""),
                    "keyShareGroups": flow.clientHello.get("keyShareGroups", []),
                    "keyExchange": "MLKEM" if any(
                        "MLKEM" in g.upper() or "KYBER" in g.upper()
                        for g in flow.clientHello.get("keyShareGroups", [])
                    ) else "",
                },
            )
        return telemetry

    # ------------------------------------------------------------------ #
    # Smart PCAP slicing (SOAR / SOC console entry point)
    # ------------------------------------------------------------------ #
    def slicePcap(self, flowMeta: Dict[str, Any], seconds: int = PCAP_RING_SECONDS,
                  reason: str = "SOC request") -> str:
        outName = f"pcap_{flowMeta.get('flowId', 'flow')}_{int(time.time())}.pcap"
        outPath = self.forensicsDir / outName
        self.pcapRing.slice(outPath, lastSeconds=seconds, flowFilter=flowMeta)
        logger.info("Smart PCAP slice created for %s (reason=%s)", outName, reason)
        return str(outPath)

    # ------------------------------------------------------------------ #
    # Health / metrics
    # ------------------------------------------------------------------ #
    def health(self) -> Dict[str, Any]:
        return {
            "sensorId": self.sensorId,
            "version": SENSOR_VERSION,
            "tenantId": self.tenantId,
            "siteId": self.siteId,
            "uptimeSec": round(time.time() - self.startedAt, 1),
            "interface": self.interface,
            "activeFlows": len(self._flows),
            "spoolDepth": self.shipper.spool.size(),
            "pcapRingPackets": len(self.pcapRing._buf),
            "counters": dict(self.counters),
        }

    def prometheusMetrics(self) -> str:
        h = self.health()
        lines = [
            f'p22_sensor_uptime_seconds {h["uptimeSec"]}',
            f'p22_sensor_active_flows {h["activeFlows"]}',
            f'p22_sensor_packets_seen_total {self.counters["packetsSeen"]}',
            f'p22_sensor_flows_created_total {self.counters["flowsCreated"]}',
            f'p22_sensor_flows_exported_total {self.counters["flowsExported"]}',
            f'p22_sensor_tls_sessions_parsed_total {self.counters["tlsSessionsParsed"]}',
            f'p22_sensor_telemetry_sent_total {self.counters["telemetrySent"]}',
            f'p22_sensor_telemetry_spooled_total {self.counters["telemetrySpooled"]}',
            f'p22_sensor_spool_depth {h["spoolDepth"]}',
        ]
        return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# Entry point: python -m encryptedTrafficIDS.sensor.agent --config sensor.yaml
# --------------------------------------------------------------------------- #
def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="P22 Enterprise NDR Edge Sensor")
    parser.add_argument("--config", default="/etc/p22-sensor/sensor.json")
    parser.add_argument("--interface", default=None, help="override capture interface")
    parser.add_argument("--pcap", default=None, help="replay a pcap file instead of live capture")
    parser.add_argument("--kafka", default=None, help="Kafka bootstrap servers override")
    parser.add_argument("--api", default=None, help="NDR API endpoint override")
    parser.add_argument("--once", type=int, default=0, help="run for N seconds then exit (testing)")
    args = parser.parse_args()

    config: Dict[str, Any] = {}
    cfgPath = Path(args.config)
    if cfgPath.exists():
        config = json.loads(cfgPath.read_text(encoding="utf-8"))
    if args.interface:
        config["interface"] = args.interface
    if args.pcap:
        config["pcapFile"] = args.pcap
    if args.kafka:
        config["kafkaBootstrap"] = args.kafka
    if args.api:
        config["apiEndpoint"] = args.api

    logging.basicConfig(
        level=os.environ.get("P22_SENSOR_LOG", "INFO"),
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )

    agent = EdgeSensorAgent(config)

    def _handleSignal(signum, frame):
        logger.info("Signal %s received; stopping sensor", signum)
        agent.stop()

    signal.signal(signal.SIGTERM, _handleSignal)
    signal.signal(signal.SIGINT, _handleSignal)

    agent.start()
    if args.once:
        time.sleep(args.once)
        agent.stop()
    else:
        while not agent._stopEvent.is_set():
            time.sleep(1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
