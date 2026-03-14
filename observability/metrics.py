"""
Observability: Prometheus metrics.
Exposes /metrics endpoint for Grafana scraping.
"""

from prometheus_client import Counter, Histogram, Gauge

# ── Counters ──────────────────────────────────────────────────────────────────

requests_total = Counter(
    "guardrail_requests_total",
    "Total validation requests received",
)

blocked_total = Counter(
    "guardrail_blocked_total",
    "Total requests blocked",
    labelnames=["tier", "rule"],
)

passed_total = Counter(
    "guardrail_passed_total",
    "Total requests that passed all checks",
)

errors_total = Counter(
    "guardrail_errors_total",
    "Total internal errors during validation",
)

# ── Histograms (latency) ───────────────────────────────────────────────────────

request_latency = Histogram(
    "guardrail_request_latency_ms",
    "End-to-end request latency in milliseconds",
    buckets=[1, 2, 5, 10, 15, 20, 30, 50, 100, 250],
)

tier1_latency = Histogram(
    "guardrail_tier1_latency_ms",
    "Tier 1 rule engine latency in milliseconds",
    buckets=[0.1, 0.25, 0.5, 1, 2, 5],
)

tier2_latency = Histogram(
    "guardrail_tier2_latency_ms",
    "Tier 2 ML classifier latency in milliseconds",
    buckets=[1, 2, 5, 8, 10, 15, 20, 30],
)

# ── Gauges ────────────────────────────────────────────────────────────────────

tier2_available = Gauge(
    "guardrail_tier2_available",
    "Whether the Tier 2 ML model is loaded and operational (1=yes, 0=no)",
)
