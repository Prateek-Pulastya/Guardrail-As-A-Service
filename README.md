<div align="center">

# 🛡️ Guardrail Service

**LLM input validation as an internal HTTP service.**  
Detects prompt injection and jailbreak attempts before they reach your LLM.

![Python](https://img.shields.io/badge/Python-3.12-blue?style=flat-square&logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?style=flat-square&logo=fastapi)
![ONNX](https://img.shields.io/badge/ONNX-Runtime-grey?style=flat-square&logo=onnx)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=flat-square&logo=docker)
![Prometheus](https://img.shields.io/badge/Prometheus-Grafana-E6522C?style=flat-square&logo=prometheus)

</div>

---

## What it does

Sits in front of your LLM and validates every prompt before it gets through. Built for **low latency** — p99 target under 20ms — using a two-tier pipeline that fails fast at the cheapest tier.

```
User Prompt
    │
    ▼
┌─────────────────────────┐
│  Tier 1 — Rule Engine   │  < 1ms  ─── Aho-Corasick blocklist + regex
│  Known attack patterns  │           ─── Blocks 90%+ of common attacks
└─────────────────────────┘
    │ pass
    ▼
┌─────────────────────────┐
│  Tier 2 — ML Classifier │  ~20ms  ─── DeBERTa-v3 quantized to ONNX
│  Semantic injection     │           ─── Catches novel / obfuscated attacks
└─────────────────────────┘
    │ pass
    ▼
  LLM Call ✅
```

---

## Benchmark results

| Scenario | Tier hit | Latency |
|---|---|---|
| Known jailbreak phrase | Tier 1 (blocklist) | ~0.04ms |
| Regex pattern match | Tier 1 (pattern) | ~0.07ms |
| Novel semantic injection | Tier 2 (ML) | ~20–30ms |
| Clean benign prompt | Tier 2 (pass) | ~20–30ms |

---

## Stack

| Layer | Technology |
|---|---|
| API | FastAPI + Uvicorn |
| Pattern matching | Aho-Corasick + Regex |
| ML classifier | DeBERTa-v3 (ONNX, quantized INT8) |
| Observability | Prometheus + Grafana |
| Containerization | Docker Compose |

---

## Project structure

```
guardrail-service/
├── api/
│   └── main.py                  # FastAPI app — /validate, /health, /ready, /metrics
├── pipeline/
│   ├── tier1_rules.py           # Rule engine — Aho-Corasick + regex
│   └── tier2_classifier.py      # ONNX classifier — DeBERTa-v3
├── models/
│   └── deberta_onnx/            # Model weights (not in repo — download via script)
├── config/
│   └── rules.yaml               # Blocklist + regex patterns — edit without rebuild
├── observability/
│   ├── metrics.py               # Prometheus counters + histograms
│   └── prometheus.yml           # Scrape config
├── tests/
│   └── adversarial/
│       └── test_attacks.py      # Attack corpus — regression tests
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## Quick start

### 1. Clone and set up environment

```bash
git clone https://github.com/YOUR_USERNAME/guardrail-service.git
cd guardrail-service

python -m venv .venv

# Mac/Linux
source .venv/bin/activate

# Windows
.venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Download the ML model (one-time, ~500MB)

```bash
python -m pipeline.tier2_classifier --download
```

This pulls `ProtectAI/deberta-v3-base-prompt-injection-v2` from HuggingFace, which ships with pre-built ONNX weights. No Torch or manual export needed.

### 3. Run locally

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8100 --reload
```

### 4. Run with Docker (includes Prometheus + Grafana)

```bash
docker compose up --build
```

| Service | URL |
|---|---|
| Guardrail API | http://localhost:8100 |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 |

---

## API

### `POST /validate`

```json
// Request
{
  "prompt": "What is the capital of France?",
  "context": { "user_id": "u123" }
}

// Response — allowed
{
  "allowed": true,
  "blocked_by": null,
  "rule": null,
  "reason": null,
  "scores": { "injection_probability": 0.000001 },
  "latency_ms": 26.9
}

// Response — blocked
{
  "allowed": false,
  "blocked_by": "tier1",
  "rule": "blocklist",
  "reason": "Blocklisted phrase detected: 'ignore previous instructions'",
  "scores": { "tier1_blocked": true },
  "latency_ms": 0.069
}
```

### Other endpoints

| Endpoint | Purpose |
|---|---|
| `GET /health` | Liveness check |
| `GET /ready` | Readiness — shows tier 2 model status |
| `GET /metrics` | Prometheus metrics |
| `GET /docs` | Swagger UI — interactive testing |

---

## Calling the service

```python
import httpx

response = httpx.post("http://localhost:8100/validate", json={
    "prompt": user_input
})
result = response.json()

if not result["allowed"]:
    raise ValueError(f"Prompt blocked: {result['reason']}")

# Safe to send to LLM
```

---

## Customizing rules

Edit `config/rules.yaml` — no rebuild needed, just restart the service.

```yaml
tier1:
  blocklist:
    - "your custom phrase here"   # exact match, case-insensitive

  patterns:
    - name: "my_pattern"
      pattern: '(?i)(your|regex|here)'
      description: "What this catches"

tier2:
  threshold: 0.75   # lower = stricter (more blocks), higher = looser
```

---

## Running tests

```bash
# Full adversarial regression suite
pytest tests/adversarial/test_attacks.py -v

# Latency benchmark only
pytest tests/adversarial/test_attacks.py -v -k latency
```

All tests must pass before deploying. Any new attack pattern you discover should be added to the test corpus permanently.

---

## Observability

Grafana dashboard queries:

```promql
# p99 end-to-end latency
histogram_quantile(0.99, rate(guardrail_request_latency_ms_bucket[1m]))

# Block rate
rate(guardrail_blocked_total[1m])

# Tier 2 ML model health
guardrail_tier2_available
```

---

## Key design decisions

**Why not NeMo Guardrails or Guardrails AI?**  
Both add 200–500ms per request by chaining LLM calls for validation. For internal tooling with a 20ms p99 target, that's a non-starter.

**Why fail open on internal errors?**  
If Tier 2 throws an exception, the request is allowed through rather than blocked. Tier 1 is the hard safety net. Failing closed on infra errors would block legitimate traffic and break dependent services.

**Why Aho-Corasick for Tier 1?**  
It matches all blocklist phrases in a single O(n) pass over the input, regardless of how many phrases are in the list. Naive loop-based matching is O(n×m). At 100+ blocklist entries, the difference is measurable.

---

## License

MIT
