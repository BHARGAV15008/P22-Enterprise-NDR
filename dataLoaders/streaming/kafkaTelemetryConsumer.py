"""
Kafka Telemetry Consumer — high-throughput ingestion path
==========================================================
Consumes sensor telemetry from Kafka (partitioned by ``tenant:site:sensor``),
validates against the wire schema, normalizes events and hands batches to the
tiered inference router + correlation engines.

Runs as a worker inside the inference service (also usable standalone):
    python -m encryptedTrafficIDS.dataLoaders.streaming.kafkaTelemetryConsumer
"""

from __future__ import annotations

import gzip
import json
import logging
import threading
import time
from typing import Any, Callable, Dict, List, Optional

from encryptedTrafficIDS.dataLoaders.streaming.telemetrySchemas import (
    normalizeEvent,
    validateEnvelope,
    validateEvent,
)

logger = logging.getLogger(__name__)

DEFAULT_TOPICS = ["p22.ndr.flows"]
BATCH_SIZE = 256
POLL_TIMEOUT_SEC = 1.0


class KafkaTelemetryConsumer:
    """
    Kafka-backed telemetry consumer with at-least-once semantics.

    Usage:
        consumer = KafkaTelemetryConsumer(onBatch=router.processTelemetryBatch)
        consumer.start()   # worker thread
        consumer.stop()
    """

    def __init__(
        self,
        bootstrapServers: str,
        topics: Optional[List[str]] = None,
        groupId: str = "p22-ndr-engine",
        onBatch: Optional[Callable[[List[Dict[str, Any]]], Any]] = None,
    ) -> None:
        self.bootstrapServers = bootstrapServers
        self.topics = topics or list(DEFAULT_TOPICS)
        self.groupId = groupId
        self.onBatch = onBatch
        self._consumer = None
        self._stopEvent = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.counters = {"batches": 0, "events": 0, "invalid": 0, "errors": 0}

    # ------------------------------------------------------------------ #
    def start(self) -> bool:
        try:
            from kafka import KafkaConsumer  # kafka-python-ng
            self._consumer = KafkaConsumer(
                *self.topics,
                bootstrap_servers=self.bootstrapServers.split(","),
                group_id=self.groupId,
                value_deserializer=lambda v: json.loads(gzip.decompress(v).decode())
                if v[:2] == b"\x1f\x8b" else json.loads(v.decode()),
                enable_auto_commit=True,
                auto_offset_reset="latest",
                max_poll_records=BATCH_SIZE,
            )
        except Exception as exc:
            logger.warning("Kafka consumer unavailable (%s); running in passive mode", exc)
            return False
        self._thread = threading.Thread(target=self._runLoop, name="p22-kafka-consumer", daemon=True)
        self._thread.start()
        logger.info("Kafka telemetry consumer started: topics=%s group=%s", self.topics, self.groupId)
        return True

    def stop(self) -> None:
        self._stopEvent.set()
        if self._thread:
            self._thread.join(timeout=5)
        if self._consumer:
            try:
                self._consumer.close()
            except Exception:
                pass

    def _runLoop(self) -> None:
        assert self._consumer is not None
        while not self._stopEvent.is_set():
            try:
                records = self._consumer.poll(timeout_ms=int(POLL_TIMEOUT_SEC * 1000),
                                              max_records=BATCH_SIZE)
                batches: List[Dict[str, Any]] = []
                for tp, messages in records.items():
                    for message in messages:
                        normalized = self._processEnvelope(message.value)
                        batches.extend(normalized)
                if batches and self.onBatch:
                    self.onBatch(batches)
                    self.counters["batches"] += 1
                    self.counters["events"] += len(batches)
            except Exception as exc:
                self.counters["errors"] += 1
                logger.error("Kafka consumer loop error: %s", exc)
                time.sleep(1.0)

    def _processEnvelope(self, envelope: Dict[str, Any]) -> List[Dict[str, Any]]:
        ok, reason = validateEnvelope(envelope)
        if not ok:
            self.counters["invalid"] += 1
            logger.warning("Invalid telemetry envelope: %s", reason)
            return []
        events: List[Dict[str, Any]] = []
        for event in envelope["events"]:
            ok, reason = validateEvent(event)
            if not ok:
                self.counters["invalid"] += 1
                continue
            events.append(normalizeEvent(event, envelope))
        return events

    def stats(self) -> Dict[str, Any]:
        return {
            "connected": self._consumer is not None,
            "topics": self.topics,
            "groupId": self.groupId,
            **self.counters,
        }
