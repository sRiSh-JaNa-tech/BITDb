"""Prometheus Metrics & Structured JSON Logging Middleware."""

from __future__ import annotations

import json
import logging
import time
import uuid
from typing import Callable

from fastapi import Request, Response
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from starlette.middleware.base import BaseHTTPMiddleware

logger = logging.getLogger("bitdb.server")


class BitDBMetrics:
    """Isolated Prometheus metric registry per server instance (clean for multi-instance tests)."""

    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests_total = Counter(
            "bitdb_http_requests_total",
            "Total HTTP requests served by BitDB",
            ["method", "path", "status"],
            registry=self.registry,
        )
        self.request_latency = Histogram(
            "bitdb_http_request_duration_seconds",
            "HTTP request duration in seconds",
            ["method", "path"],
            registry=self.registry,
        )
        self.query_latency = Histogram(
            "bitdb_vector_query_duration_seconds",
            "Vector search execution time in seconds",
            ["collection"],
            registry=self.registry,
        )
        self.upserted_vectors = Counter(
            "bitdb_upserted_vectors_total",
            "Total vectors upserted",
            ["collection"],
            registry=self.registry,
        )
        self.collection_vectors = Gauge(
            "bitdb_collection_active_vectors",
            "Active vectors per collection",
            ["collection"],
            registry=self.registry,
        )

    def render_prometheus(self) -> bytes:
        return generate_latest(self.registry)


class ObservabilityMiddleware(BaseHTTPMiddleware):
    """Attaches X-Request-ID, emits Prometheus metrics, and logs structured JSON events."""

    def __init__(self, app, metrics: BitDBMetrics) -> None:
        super().__init__(app)
        self.metrics = metrics

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:16]
        t0 = time.perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            response.headers["X-Request-ID"] = req_id
            return response
        finally:
            elapsed = time.perf_counter() - t0
            route = request.scope.get("route")
            path_label = getattr(route, "path", request.url.path)
            self.metrics.requests_total.labels(request.method, path_label, str(status_code)).inc()
            self.metrics.request_latency.labels(request.method, path_label).observe(elapsed)
            logger.info(
                json.dumps(
                    {
                        "event": "http_request",
                        "request_id": req_id,
                        "method": request.method,
                        "path": path_label,
                        "status": status_code,
                        "duration_ms": round(elapsed * 1000.0, 3),
                    }
                )
            )
