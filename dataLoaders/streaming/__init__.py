"""Streaming ingestion package — sensor telemetry -> NDR core transports."""

from encryptedTrafficIDS.dataLoaders.streaming.telemetrySchemas import (
    SCHEMA_VERSION,
    normalizeEvent,
    validateEnvelope,
    validateEvent,
)
from encryptedTrafficIDS.dataLoaders.streaming.kafkaTelemetryConsumer import (
    KafkaTelemetryConsumer,
)
from encryptedTrafficIDS.dataLoaders.streaming.redisStreamConsumer import (
    LocalTelemetryBus,
    RedisStreamTelemetryConsumer,
)

__all__ = [
    "SCHEMA_VERSION",
    "normalizeEvent",
    "validateEnvelope",
    "validateEvent",
    "KafkaTelemetryConsumer",
    "LocalTelemetryBus",
    "RedisStreamTelemetryConsumer",
]
