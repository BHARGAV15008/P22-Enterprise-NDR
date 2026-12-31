"""
Redis Streams / In-Process Telemetry Bus
=========================================
Two transports in one module:

1. :class:`RedisStreamTelemetryConsumer` — consumes the ``ndr:{tenant}:telemetry``
   Redis Stream (the small-site / edge-relay path where running a Kafka broker
   is unnecessary).
2. :class:`LocalTelemetryBus` — synchronous in-process bus used by the API
   server, the enterprise simulator and single-node deployments: sensors (or
   the simulator) publish normalized events directly, subscribers (router ->
   correlation -> SOAR -> WebSocket) receive them without any broker.

Both emit identical normalized flow records so the downstream pipeline is
transport-agnostic.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional

from encryptedTrafficIDS.dataLoaders.streaming.telemetrySchemas import (
    normalizeEvent,
    validateEnvelope,
    validateEvent,
)

logger = logging.getLogger(__name__)


class RedisStreamTelemetryConsumer:
    """Redis Streams telemetry consumer (XREADGROUP based)."""

    def __init__(
        self,
        redisUrl: str,
        tenantId: str = "default",
        streamSuffix: str = "telemetry",
        groupName: str = "p22-ndr-engine",
        consumerName: str = "worker-1",
        onBatch: Optional[Callable[[List[Dict[str, Any]]], Any]] = None,
    ) -> None:
        import redis as redisLib

        self._redis = redisLib.Redis.from_url(redisUrl, decode_responses=True)
        self.tenantId = tenantId
        self.stream = f"ndr:{{{tenantId}}}:{streamSuffix}"
        self.groupName = groupName
        self.consumerName = consumerName
        self.onBatch = onBatch
        self._stopEvent = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.counters = {"events": 0, "invalid": 0, "errors": 0}
        self._ensureGroup()

    def _ensureGroup(self) -> None:
        try:
            self._redis.xgroup_create(self.stream, self.groupName, id="0", mkstream=True)
        except Exception:
            pass  # group already exists

    def start(self) -> None:
        self._thread = threading.Thread(target=self._runLoop, name="p22-redis-consumer", daemon=True)
        self._thread.start()
        logger.info("Redis Stream consumer started: %s", self.stream)

    def stop(self) -> None:
        self._stopEvent.set()
        if self._thread:
            self._thread.join(timeout=5)

    def _runLoop(self) -> None:
        while not self._stopEvent.is_set():
            try:
                entries = self._redis.xreadgroup(
                    self.groupName, self.consumerName, {self.stream: ">"}, count=256, block=1000
                )
                events: List[Dict[str, Any]] = []
                for _, messages in entries:
                    for messageId, fields in messages:
                        envelope = fields if isinstance(fields, dict) else json.loads(fields.get("data", "{}"))
                        ok, _ = validateEnvelope(envelope)
                        if not ok:
                            self.counters["invalid"] += 1
                            continue
                        for event in envelope["events"]:
                            ok, _ = validateEvent(event)
                            if not ok:
                                self.counters["invalid"] += 1
                                continue
                            events.append(normalizeEvent(event, envelope))
                        self._redis.xack(self.stream, self.groupName, messageId)
                if events and self.onBatch:
                    self.onBatch(events)
                    self.counters["events"] += len(events)
            except Exception as exc:
                self.counters["errors"] += 1
                logger.error("Redis stream consumer error: %s", exc)
                time.sleep(1.0)


class LocalTelemetryBus:
    """
    In-process pub/sub bus (production single-node path + simulator).

    Subscribers receive *normalized* flow records. The API server wires:
        bus.subscribe(router.processNormalizedEvents)
    """

    def __init__(self) -> None:
        self._subscribers: Dict[str, List[Callable[[List[Dict[str, Any]]], Any]]] = defaultdict(list)
        self._lock = threading.Lock()
        self.recentEvents: List[Dict[str, Any]] = []
        self.maxRecent = 2000
        self.counters = {"published": 0, "delivered": 0, "subscriberErrors": 0}

    def subscribe(self, callback: Callable[[List[Dict[str, Any]]], Any],
                  channel: str = "flows") -> None:
        with self._lock:
            self._subscribers[channel].append(callback)

    def publishEnvelope(self, envelope: Dict[str, Any]) -> int:
        """Publish a raw sensor envelope; returns delivered normalized events."""
        ok, reason = validateEnvelope(envelope)
        if not ok:
            logger.warning("rejected envelope: %s", reason)
            return 0
        events = []
        for event in envelope["events"]:
            ok, reason = validateEvent(event)
            if not ok:
                continue
            events.append(normalizeEvent(event, envelope))
        return self.publishEvents(events)

    def publishEvents(self, events: List[Dict[str, Any]], channel: str = "flows") -> int:
        if not events:
            return 0
        with self._lock:
            self.recentEvents.extend(events)
            if len(self.recentEvents) > self.maxRecent:
                self.recentEvents = self.recentEvents[-self.maxRecent:]
        delivered = 0
        for callback in self._subscribers.get(channel, []):
            try:
                callback(events)
                delivered += 1
            except Exception as exc:
                self.counters["subscriberErrors"] += 1
                logger.error("subscriber error: %s", exc)
        self.counters["published"] += len(events)
        return delivered

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            recent = len(self.recentEvents)
        return {"recentEvents": recent, **self.counters}
