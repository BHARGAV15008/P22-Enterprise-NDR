"""
Kafka Telemetry Worker — container entry point for the inference tier
=====================================================================
Bridges the KafkaTelemetryConsumer to the SocHub detection pipeline inside
the worker container (compose / K8s). One process = one consumer group member;
HPA scales this tier on CPU.

    python -m encryptedTrafficIDS.dataLoaders.streaming.kafkaTelemetryConsumerWorker \
        --kafka redpanda:9092 --topics p22.ndr.flows
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import threading
import time

from encryptedTrafficIDS.api.socHub import buildHub
from encryptedTrafficIDS.dataLoaders.streaming.kafkaTelemetryConsumer import KafkaTelemetryConsumer

logger = logging.getLogger("p22.worker")


def main() -> int:
    parser = argparse.ArgumentParser(description="P22 tiered-inference Kafka worker")
    parser.add_argument("--kafka", default=os.environ.get("P22_KAFKA_BOOTSTRAP", "redpanda:9092"))
    parser.add_argument("--topics", default="p22.ndr.flows")
    parser.add_argument("--group", default="p22-ndr-engine")
    parser.add_argument("--config", default=os.environ.get("P22_ENTERPRISE_NDR_CONFIG"))
    parser.add_argument("--idle-exit", type=int, default=0, help="exit after N idle seconds (testing)")
    args = parser.parse_args()

    logging.basicConfig(level=os.environ.get("P22_LOG_LEVEL", "INFO"),
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")

    hub = buildHub(configPath=args.config)
    logger.info("worker hub ready (license=%s)", bool(hub.license))

    lastEvent = time.time()
    stats = {"batches": 0}

    def onBatch(events):
        nonlocal lastEvent
        lastEvent = time.time()
        stats["batches"] += 1
        try:
            summary = hub.processTelemetryBatch(events)
            if summary.get("alerts"):
                logger.info("batch %d: %d flows -> %d alerts, %d incidents",
                            stats["batches"], summary["flows"],
                            summary["alerts"], summary["incidents"])
        except Exception as exc:
            logger.exception("pipeline error: %s", exc)

    consumer = KafkaTelemetryConsumer(
        bootstrapServers=args.kafka,
        topics=[t.strip() for t in args.topics.split(",")],
        groupId=args.group,
        onBatch=onBatch,
    )
    started = consumer.start()

    stopEvent = threading.Event()
    import signal
    signal.signal(signal.SIGTERM, lambda *_: stopEvent.set())
    signal.signal(signal.SIGINT, lambda *_: stopEvent.set())

    if not started:
        logger.warning(
            "Kafka not reachable — worker standing by (telemetry will arrive via HTTP ingest path)"
        )

    while not stopEvent.is_set():
        time.sleep(1.0)
        if args.idle_exit and (time.time() - lastEvent) > args.idle_exit:
            logger.info("idle timeout reached; exiting")
            break

    consumer.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
