"""
Guardrail Service — Internal HTTP API
LLM input validation: prompt injection & jailbreak detection.

Endpoints:
    POST /validate      — validate a prompt
    GET  /health        — liveness check
    GET  /ready         — readiness check (model loaded?)
    GET  /metrics       — Prometheus metrics
"""

import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

import yaml
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
from pydantic import BaseModel, Field

from observability.metrics import (
    requests_total, blocked_total, passed_total, errors_total,
    request_latency, tier1_latency, tier2_latency, tier2_available,
)
from pipeline.tier1_rules import Tier1Engine
from pipeline.tier2_classifier import Tier2Classifier

# ── Logging ───────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
)
logger = logging.getLogger("guardrail.api")

# ── Config ────────────────────────────────────────────────────────────────────

CONFIG_PATH = Path("config/rules.yaml")


def load_config() -> dict:
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


# ── App state ─────────────────────────────────────────────────────────────────

class AppState:
    tier1: Tier1Engine
    tier2: Tier2Classifier
    config: dict


state = AppState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading config from %s", CONFIG_PATH)
    state.config = load_config()

    logger.info("Initializing Tier 1 rule engine...")
    state.tier1 = Tier1Engine(state.config)

    # Auto-download model if missing (Railway / cloud cold start)
    model_path = Path(state.config.get("tier2", {}).get("model_path", "models/deberta_onnx"))
    if not model_path.exists() or not any(model_path.iterdir()):
        logger.info("Model not found — downloading automatically...")
        try:
            from pipeline.tier2_classifier import download_and_export
            download_and_export(str(model_path))
            logger.info("Model download complete.")
        except Exception as e:
            logger.error("Model download failed: %s — Tier 2 will be unavailable", e)

    logger.info("Initializing Tier 2 ML classifier...")
    state.tier2 = Tier2Classifier(state.config)
    tier2_available.set(1 if state.tier2._available else 0)

    logger.info("Guardrail service ready.")
    yield
    logger.info("Guardrail service shutting down.")


app = FastAPI(
    title="Guardrail Service",
    description="LLM input validation — prompt injection & jailbreak detection",
    version="1.0.0",
    lifespan=lifespan,
)

@app.get("/dashboard", include_in_schema=False)
async def dashboard():
    return FileResponse("dashboard.html")

# ── Schema ────────────────────────────────────────────────────────────────────

class ValidateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, description="The user prompt to validate")
    context: dict | None = Field(default=None, description="Optional caller context for logging")


class ValidateResponse(BaseModel):
    allowed: bool
    blocked_by: str | None = None
    rule: str | None = None
    reason: str | None = None
    scores: dict = Field(default_factory=dict)
    latency_ms: float


# ── Routes ────────────────────────────────────────────────────────────────────

@app.post("/validate", response_model=ValidateResponse)
async def validate(request: ValidateRequest):
    start = time.perf_counter()
    requests_total.inc()

    try:
        # ── Tier 1: Rules ──────────────────────────────────────────────────
        t1 = state.tier1.validate(request.prompt)
        tier1_latency.observe(t1.latency_ms)

        if t1.blocked:
            blocked_total.labels(tier="tier1", rule=t1.matched_rule or "unknown").inc()
            total_ms = _elapsed_ms(start)
            request_latency.observe(total_ms)
            logger.info(
                "BLOCKED tier=1 rule=%s reason=%s latency_ms=%.2f",
                t1.matched_rule, t1.reason, total_ms,
            )
            return ValidateResponse(
                allowed=False,
                blocked_by="tier1",
                rule=t1.matched_rule,
                reason=t1.reason,
                scores={"tier1_blocked": True},
                latency_ms=total_ms,
            )

        # ── Tier 2: ML Classifier ──────────────────────────────────────────
        t2 = state.tier2.validate(request.prompt)
        tier2_latency.observe(t2.latency_ms)

        if t2.blocked:
            blocked_total.labels(tier="tier2", rule="ml_classifier").inc()
            total_ms = _elapsed_ms(start)
            request_latency.observe(total_ms)
            logger.info(
                "BLOCKED tier=2 score=%.3f latency_ms=%.2f",
                t2.score, total_ms,
            )
            return ValidateResponse(
                allowed=False,
                blocked_by="tier2",
                rule="ml_classifier",
                reason=t2.reason,
                scores={"injection_probability": t2.score},
                latency_ms=total_ms,
            )

        # ── Passed ─────────────────────────────────────────────────────────
        passed_total.inc()
        total_ms = _elapsed_ms(start)
        request_latency.observe(total_ms)

        return ValidateResponse(
            allowed=True,
            scores={"injection_probability": t2.score},
            latency_ms=total_ms,
        )

    except Exception as e:
        errors_total.inc()
        logger.exception("Internal error during validation: %s", e)
        # Fail open — don't block legitimate traffic on internal errors
        return ValidateResponse(
            allowed=True,
            reason="Internal error — defaulting to allow",
            latency_ms=_elapsed_ms(start),
        )


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/ready")
async def ready():
    return {
        "status": "ready",
        "tier1": "ok",
        "tier2": "ok" if state.tier2._available else "degraded (model not loaded)",
        "tier2_cache": state.tier2.cache_info() if state.tier2._available else {},
    }


@app.get("/dashboard", include_in_schema=False)
async def dashboard():
    from fastapi.responses import FileResponse
    return FileResponse("dashboard.html")

@app.get("/metrics")
async def metrics():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _elapsed_ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000
