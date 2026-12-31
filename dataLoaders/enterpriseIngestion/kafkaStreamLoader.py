"""
Apache Kafka / Redpanda Distributed Flow Ingestion for P22 Enterprise NDR.

Allows lightweight network sensors to stream flow/packet metadata at
enterprise scale, with automatic in-memory queue fallback when Kafka
brokers or client libraries are unavailable in local/test environments.
"""

from __future__ import annotations

import json
import logging
import queue
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional

try:
    from confluent_kafka import Consumer as ConfluentConsumer
    from confluent_kafka import Producer as ConfluentProducer
except ImportError:  # pragma: no cover - optional dependency
    ConfluentConsumer = None
    ConfluentProducer = None

logger = logging.getLogger(__name__)


@dataclass
class KafkaStreamConfig:
    """Configuration for Kafka/Redpanda flow streaming."""

    bootstrap_servers: str = "redpanda:9092"
    topic_flows: str = "p22.ndr.flows"
    topic_alerts: str = "p22.ndr.alerts"
    consumer_group: str = "p22-ndr-engine"
    batch_size: int = 256
    poll_timeout_sec: float = 1.0
    fallback_in_memory: bool = True

    @classmethod
    def from_enterprise_config(cls, cfg: Dict[str, Any]) -> "KafkaStreamConfig":
        k = cfg.get("ingestion", {}).get("kafka", {})
        return cls(
            bootstrap_servers=str(k.get("bootstrapServers", "redpanda:9092")),
            topic_flows=str(k.get("topicFlows", "p22.ndr.flows")),
            topic_alerts=str(k.get("topicAlerts", "p22.ndr.alerts")),
            consumer_group=str(k.get("consumerGroup", "p22-ndr-engine")),
            batch_size=int(k.get("batchSize", 256)),
            poll_timeout_sec=float(k.get("pollTimeoutSec", 1.0)),
            fallback_in_memory=bool(k.get("fallbackInMemory", True)),
        )


class _InMemoryBroker:
    """Thread-safe in-memory topic bus used when Kafka is unavailable."""

    def __init__(self) -> None:
        self._topics: Dict[str, queue.Queue] = {}

    def publish(self, topic: str, payload: Dict[str, Any]) -> None:
        if topic not in self._topics:
            self._topics[topic] = queue.Queue(maxsize=10000)
        q = self._topics[topic]
        if q.full():
            try:
                q.get_nowait()
            except queue.Empty:
                pass
        q.put_nowait(payload)

    def consume_batch(self, topic: str, max_items: int, timeout: float = 0.05) -> List[Dict[str, Any]]:
        q = self._topics.setdefault(topic, queue.Queue(maxsize=10000))
        items: List[Dict[str, Any]] = []
        deadline = time.time() + timeout
        while len(items) < max_items:
            remaining = max(0.0, deadline - time.time())
            try:
                items.append(q.get(timeout=remaining if not items else 0.0))
            except queue.Empty:
                break
        return items


_SHARED_MEMORY_BROKER = _InMemoryBroker()


class KafkaFlowProducer:
    """Streams flow/packet metadata from edge sensors to Kafka/Redpanda."""

    def __init__(
        self,
        config: Optional[KafkaStreamConfig] = None,
        use_memory_fallback: Optional[bool] = None,
    ) -> None:
        self.config = config or KafkaStreamConfig()
        self._use_memory = (
            use_memory_fallback
            if use_memory_fallback is not None
            else (ConfluentProducer is None and self.config.fallback_in_memory)
        )
        self._producer = None
        if not self._use_memory and ConfluentProducer is not None:
            self._producer = ConfluentProducer({"bootstrap.servers": self.config.bootstrap_servers})
        self.published_count: int = 0

    def publish_flow(self, flow: Dict[str, Any], topic: Optional[str] = None, key: Optional[str] = None) -> None:
        target_topic = topic or self.config.topic_flows
        if self._producer is not None:
            self._producer.produce(
                target_topic,
                key=(key or str(flow.get("src_ip", ""))).encode("utf-8"),
                value=json.dumps(flow).encode("utf-8"),
            )
            self._producer.poll(0)
        elif self.config.fallback_in_memory:
            _SHARED_MEMORY_BROKER.publish(target_topic, flow)
        else:
            raise RuntimeError("Kafka producer unavailable and fallback_in_memory=False")
        self.published_count += 1

    def flush(self) -> None:
        if self._producer is not None:
            self._producer.flush(timeout=5.0)


class KafkaFlowConsumer:
    """Consumes batched flow metadata from Kafka/Redpanda for NDR analysis."""

    def __init__(
        self,
        config: Optional[KafkaStreamConfig] = None,
        use_memory_fallback: Optional[bool] = None,
    ) -> None:
        self.config = config or KafkaStreamConfig()
        self._use_memory = (
            use_memory_fallback
            if use_memory_fallback is not None
            else (ConfluentConsumer is None and self.config.fallback_in_memory)
        )
        self._consumer = None
        if not self._use_memory and ConfluentConsumer is not None:
            self._consumer = ConfluentConsumer(
                {
                    "bootstrap.servers": self.config.bootstrap_servers,
                    "group.id": self.config.consumer_group,
                    "auto.offset.reset": "latest",
                }
            )
            self._consumer.subscribe([self.config.topic_flows])
        self.consumed_count: int = 0

    def poll_batch(self, max_records: Optional[int] = None) -> List[Dict[str, Any]]:
        limit = max_records or self.config.batch_size
        if self._consumer is not None:
            msgs = self._consumer.consume(num_messages=limit, timeout=self.config.poll_timeout_sec)
            batch: List[Dict[str, Any]] = []
            for msg in msgs:
                if msg is not None and not msg.error():
                    batch.append(json.loads(msg.value().decode("utf-8")))
            self.consumed_count += len(batch)
            return batch

        if self.config.fallback_in_memory:
            batch = _SHARED_MEMORY_BROKER.consume_batch(
                self.config.topic_flows, max_items=limit, timeout=0.02
            )
            self.consumed_count += len(batch)
            return batch

        return []

    def close(self) -> None:
        if self._consumer is not None:
            self._consumer.close()


class EnterpriseIngestionService:
    """Service-layer facade coordinating distributed Kafka/Redpanda flow ingestion."""

    def __init__(self, config: Optional[KafkaStreamConfig] = None, use_memory_fallback: Optional[bool] = None) -> None:
        self.config = config or KafkaStreamConfig()
        self.producer = KafkaFlowProducer(self.config, use_memory_fallback=use_memory_fallback)
        self.consumer = KafkaFlowConsumer(self.config, use_memory_fallback=use_memory_fallback)

    def ingest_flows(self, flows: List[Dict[str, Any]]) -> int:
        for flow in flows:
            self.producer.publish_flow(flow)
        self.producer.flush()
        return len(flows)

    def stream_batches(self, handler: Callable[[List[Dict[str, Any]]], Any], max_batches: int = 1) -> int:
        processed = 0
        for _ in range(max_batches):
            batch = self.consumer.poll_batch()
            if not batch:
                break
            handler(batch)
            processed += len(batch)
        return processed
